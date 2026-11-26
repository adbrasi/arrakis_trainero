"""FLUX 3 Image Klein LoRA trainer on DiffSynth-Studio.

Runs inside the DiffSynth engine venv (`accelerate launch flux3_diffsynth.py
--config run.json`), so it imports nothing from the trainero package. DiffSynth
supplies the model, the pipeline units and the flow-matching scheduler; the
loop is ours because the rest of Arrakis Trainero reads a trainer's output by
musubi's conventions: a "steps" tqdm bar with avr_loss, "epoch i/N" lines,
`<name>-000001.safetensors` checkpoints and `sample/<name>_e000001_00_*.png`.

Two stages share one process:
  1. every caption (and every sample prompt) is encoded once and written to the
     subset's cache dir; the text encoder is then freed, so it never shares the
     card with the DiT.
  2. LoRA training on the DiT. Items with a control image train the edit task
     (the control is the reference), items without train text-to-image.
     A mask beside an item weights the loss per latent token.

The helpers at the top are pure (no torch) so they are unit-tested from the
server venv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PATCH = 16  # VAE stride 8 x DiT patch 2: one latent token per 16x16 pixels


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def fit_size(width: int, height: int, budget_pixels: int, multiple: int = PATCH,
             upscale: bool = False) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """Scale (width, height) to the pixel budget, keeping the ratio, then the
    centred crop box that makes both sides a multiple of `multiple`.

    Returns (resized_size, crop_box). Never upscales unless asked: a small
    image trains at its own size, as musubi's bucket_no_upscale does.
    """
    scale = math.sqrt(budget_pixels / max(1, width * height))
    if not upscale:
        scale = min(1.0, scale)
    rw = max(multiple, round(width * scale))
    rh = max(multiple, round(height * scale))
    cw = max(multiple, rw // multiple * multiple)
    ch = max(multiple, rh // multiple * multiple)
    left, top = (rw - cw) // 2, (rh - ch) // 2
    return (rw, rh), (left, top, left + cw, top + ch)


def mask_token_weights(mask, width: int, height: int) -> list[float]:
    """A PIL mask (white = learn, black = ignore) already cropped to
    (width, height), averaged down to one weight per latent token, row-major —
    the order Flux3Unit_ImageIDs lays the image tokens out in."""
    from PIL import Image

    grid = mask.convert("L").resize((width // PATCH, height // PATCH), Image.BOX)
    return [v / 255.0 for v in grid.tobytes()]


def comfy_lora_names(names: list[str]) -> dict[str, str]:
    """peft parameter name -> ComfyUI generic LoRA key.

    `single_blocks.0.q_proj.lora_A.default.weight` becomes
    `diffusion_model.single_blocks.0.q_proj.lora_A.weight`. DiffSynth's Flux3DiT
    uses BFL's own module names, which are ComfyUI's too (comfy/ldm/flux3), and
    comfy/lora.py maps `diffusion_model.<module>` for every weight — and for the
    fused-qkv repacks it maps the separate q/k/v projections onto slices.
    """
    out = {}
    for name in names:
        if ".lora_A." not in name and ".lora_B." not in name:
            continue
        clean = name.replace(".default.", ".")
        out[name] = "diffusion_model." + clean
    return out


def lora_modules(names: list[str]) -> list[str]:
    """The module paths a LoRA state dict touches (one alpha key each)."""
    mods = set()
    for name in names:
        for part in (".lora_A.", ".lora_B."):
            if part in name:
                mods.add(name.split(part)[0])
    return sorted(mods)


def checkpoint_name(output_name: str, epoch: int | None) -> str:
    """musubi's naming: `<name>-000003.safetensors` per epoch, `<name>.safetensors` last."""
    if epoch is None:
        return f"{output_name}.safetensors"
    return f"{output_name}-{epoch:06d}.safetensors"


def sample_name(output_name: str, epoch: int, idx: int) -> str:
    """musubi's sample naming, which server.parse_sample_name reads."""
    return f"{output_name}_e{epoch:06d}_{idx:02d}_{time.strftime('%Y%m%d%H%M%S')}.png"


def caption_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _find_stem(directory: str | None, stem: str) -> Path | None:
    if not directory:
        return None
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        p = Path(directory) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def list_items(subsets: list[dict]) -> list[dict]:
    """Every training item of every subset, repeats not applied.

    A subset that names a control_dir must have a control for every image: a
    missing one would silently turn an edit pair into text-to-image.
    """
    items = []
    for si, sub in enumerate(subsets):
        root = Path(sub["dir"])
        for p in sorted(root.iterdir()):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            cap = p.with_suffix(".txt")
            if not cap.exists():
                raise SystemExit(f"sem caption: {cap}")
            control = _find_stem(sub.get("control_dir"), p.stem)
            if sub.get("control_dir") and control is None:
                raise SystemExit(f"sem imagem de controle para {p.name} em {sub['control_dir']}")
            items.append({
                "subset": si, "image": str(p), "caption": cap.read_text(encoding="utf-8").strip(),
                "control": str(control) if control else None,
                "mask": str(m) if (m := _find_stem(sub.get("mask_dir"), p.stem)) else None,
            })
    return items


def epoch_order(items: list[dict], subsets: list[dict], seed: int, epoch: int) -> list[int]:
    """Indices of one epoch: each item repeated by its subset's num_repeats, shuffled."""
    order = [i for i, it in enumerate(items)
             for _ in range(max(1, int(subsets[it["subset"]].get("num_repeats", 1))))]
    random.Random(seed * 1000 + epoch).shuffle(order)
    return order


# ---------------------------------------------------------------------------
# Training (torch from here on)
# ---------------------------------------------------------------------------


def _load_fitted(path: str, size, box, mode: str = "RGB"):
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert(mode)
        return im.resize(size, Image.LANCZOS).crop(box)


def encode_captions(cfg: dict, texts: list[str], cache_dir: Path, device) -> None:
    """Stage 1: write `<sha1>.pt` (prompt_tokens, prompt_ids) for every text
    not already cached, then free the text encoder."""
    import torch
    from diffsynth.core import ModelConfig
    from diffsynth.pipelines.flux3_image import Flux3ImagePipeline, Flux3Unit_PromptEmbedder

    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in dict.fromkeys(texts) if not (cache_dir / f"{caption_key(t)}.pt").exists()]
    if not todo:
        print(f"captions já codificadas ({len(set(texts))})", flush=True)
        return
    print(f"codificando {len(todo)} captions com o text encoder...", flush=True)
    model = cfg["model"]
    pipe = Flux3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device,
        model_configs=[ModelConfig(path=model["text_encoder_files"])],
        processor_config=ModelConfig(path=model["text_encoder"]),
    )
    embedder = Flux3Unit_PromptEmbedder()
    with torch.no_grad():
        for text in todo:
            out = embedder.process(pipe, text)
            torch.save({k: v.detach().to("cpu") for k, v in out.items()},
                       cache_dir / f"{caption_key(text)}.pt")
    del pipe, embedder
    torch.cuda.empty_cache()


def load_caption(cache_dir: Path, text: str, device) -> dict:
    import torch

    data = torch.load(cache_dir / f"{caption_key(text)}.pt", map_location=device)
    return {"prompt_tokens": data["prompt_tokens"], "prompt_ids": data["prompt_ids"]}


def run_units(pipe, shared: dict, posi: dict, nega: dict):
    """Every pipeline unit except the prompt embedder: the prompt is cached."""
    from diffsynth.pipelines.flux3_image import Flux3Unit_PromptEmbedder

    for unit in pipe.units:
        if isinstance(unit, Flux3Unit_PromptEmbedder):
            continue
        shared, posi, nega = pipe.unit_runner(unit, pipe, shared, posi, nega)
    return shared, posi, nega


def save_lora(pipe, path: Path, alpha: float) -> None:
    import torch
    from safetensors.torch import save_file

    params = {n: p for n, p in pipe.dit.named_parameters() if p.requires_grad}
    mapping = comfy_lora_names(list(params))
    state = {new: params[old].detach().to(torch.bfloat16).contiguous().cpu()
             for old, new in mapping.items()}
    for mod in lora_modules(list(params)):
        state[f"diffusion_model.{mod}.alpha"] = torch.tensor(float(alpha))
    tmp = path.with_name(path.name + ".tmp")
    save_file(state, str(tmp), metadata={"format": "pt", "arch": "flux3-klein"})
    os.replace(tmp, path)
    print(f"checkpoint salvo: {path.name}", flush=True)


def render_samples(pipe, cfg: dict, cache_dir: Path, epoch: int, device) -> None:
    import torch
    from einops import rearrange

    out_dir = Path(cfg["output_dir"]) / "sample"
    out_dir.mkdir(parents=True, exist_ok=True)
    negative = load_caption(cache_dir, cfg.get("negative_prompt", ""), device)
    pipe.dit.eval()
    try:
        for idx, s in enumerate(cfg["samples"]):
            started = time.time()
            ctrl = None
            width, height = s["width"], s["height"]
            if s.get("ctrl_img"):
                from PIL import Image
                with Image.open(s["ctrl_img"]) as im:
                    size, box = fit_size(im.size[0], im.size[1], width * height, upscale=True)
                ctrl = _load_fitted(s["ctrl_img"], size, box)
                width, height = ctrl.size
            pipe.scheduler.set_timesteps(int(s["steps"]))
            shared = {"cfg_scale": float(s["cfg"]), "input_image": None, "edit_image": ctrl,
                      "height": height, "width": width, "seed": int(s["seed"]),
                      "rand_device": "cpu"}
            posi = load_caption(cache_dir, s["prompt"], device)
            nega = dict(negative)
            with torch.no_grad():
                shared, posi, nega = run_units(pipe, shared, posi, nega)
                for timestep in pipe.scheduler.timesteps:
                    timestep = timestep.reshape(1).to(dtype=torch.float32, device=device)
                    noise_pred = pipe.cfg_guided_model_fn(
                        pipe.model_fn, shared["cfg_scale"], shared, posi, nega,
                        dit=pipe.dit, timestep=timestep, timesteps_ref=None)
                    shared["latents"] = pipe.scheduler.step(noise_pred, timestep, shared["latents"])
                latents = rearrange(shared["latents"], "(H W) C -> 1 C H W",
                                    H=height // PATCH, W=width // PATCH)
                image = pipe.vae_output_to_image(pipe.vae.decode(latents))
            image.save(out_dir / sample_name(cfg["output_name"], epoch, idx))
            print(f"sample {idx + 1}/{len(cfg['samples'])}: {time.time() - started:.1f}s/it", flush=True)
    finally:
        pipe.scheduler.set_timesteps(1000, training=True)
        pipe.dit.train()
    print(f"samples da época {epoch} salvos", flush=True)


def train(cfg: dict) -> None:
    import torch
    from accelerate import Accelerator
    from diffsynth.core import ModelConfig
    from diffsynth.diffusion import DiffusionTrainingModule
    from diffsynth.pipelines.flux3_image import Flux3ImagePipeline
    from PIL import Image
    from tqdm import tqdm

    accelerator = Accelerator(gradient_accumulation_steps=1)
    device = accelerator.device
    torch.manual_seed(int(cfg["seed"]))

    subsets = cfg["subsets"]
    items = list_items(subsets)
    if not items:
        raise SystemExit("nenhuma imagem nos datasets")
    cache_dir = Path(cfg["caption_cache"])
    texts = [it["caption"] for it in items] + [s["prompt"] for s in cfg["samples"]]
    texts.append(cfg.get("negative_prompt", ""))
    encode_captions(cfg, texts, cache_dir, device)

    model = cfg["model"]
    helper = DiffusionTrainingModule()
    vram = helper.parse_vram_config(fp8=bool(cfg.get("fp8_dit")), offload=False, device=device)
    pipe = Flux3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device,
        model_configs=[ModelConfig(path=model["dit"], **vram), ModelConfig(path=model["vae"])],
        processor_config=None,
    )
    pipe.scheduler.set_timesteps(1000, training=True)
    pipe.freeze_except([])
    pipe.dit = helper.add_lora_to_model(
        pipe.dit, target_modules=helper.parse_lora_target_modules(pipe.dit, ""),
        lora_rank=int(cfg["network_dim"]), lora_alpha=float(cfg["network_alpha"]),
        upcast_dtype=torch.bfloat16)
    pipe.dit.train()
    trainable = [p for p in pipe.dit.parameters() if p.requires_grad]
    print(f"LoRA rank {cfg['network_dim']}: {sum(p.numel() for p in trainable) / 1e6:.1f}M parâmetros",
          flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=float(cfg["learning_rate"]),
                                  betas=tuple(cfg.get("betas", (0.9, 0.95))),
                                  weight_decay=float(cfg.get("weight_decay", 0.01)))
    warmup = max(1, int(cfg.get("warmup_steps", 0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
    optimizer = accelerator.prepare(optimizer)

    epochs = int(cfg["epochs"])
    save_every = max(1, int(cfg.get("save_every_n_epochs", 1)))
    sample_every = max(1, int(cfg.get("sample_every_n_epochs", 1)))
    per_epoch = len(epoch_order(items, subsets, 0, 0))
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    gc_offload = bool(cfg.get("gradient_checkpointing_offload"))

    if cfg["samples"] and cfg.get("sample_at_first", True):
        render_samples(pipe, cfg, cache_dir, 0, device)

    bar = tqdm(total=per_epoch * epochs, desc="steps", file=sys.stdout, mininterval=1.0)
    for epoch in range(1, epochs + 1):
        print(f"epoch {epoch}/{epochs}", flush=True)
        running = []
        for index in epoch_order(items, subsets, int(cfg["seed"]), epoch):
            item = items[index]
            sub = subsets[item["subset"]]
            budget = int(sub["resolution"][0]) * int(sub["resolution"][1])
            with Image.open(item["image"]) as im:
                size, box = fit_size(im.size[0], im.size[1], budget)
            image = _load_fitted(item["image"], size, box)
            control = _load_fitted(item["control"], size, box) if item["control"] else None
            weights = None
            if item["mask"]:
                mask = _load_fitted(item["mask"], size, box, mode="L")
                weights = torch.tensor(mask_token_weights(mask, *image.size),
                                       device=device, dtype=torch.float32)

            shared = {"input_image": image, "edit_image": control,
                      "height": image.size[1], "width": image.size[0],
                      "cfg_scale": 1, "seed": None, "rand_device": device,
                      "use_gradient_checkpointing": True,
                      "use_gradient_checkpointing_offload": gc_offload}
            posi = load_caption(cache_dir, item["caption"], device)
            shared, posi, _ = run_units(pipe, shared, posi, {})
            inputs = {**shared, **posi}

            # FlowMatchSFTLoss, with the per-token weighting a mask needs
            sched = pipe.scheduler
            timestep_id = torch.randint(0, len(sched.timesteps), (1,))
            timestep = sched.timesteps[timestep_id].to(dtype=torch.bfloat16, device=device)
            noise = torch.randn_like(inputs["input_latents"])
            inputs["latents"] = sched.add_noise(inputs["input_latents"], noise, timestep)
            target = sched.training_target(inputs["input_latents"], noise, timestep)
            pred = pipe.model_fn(dit=pipe.dit, **inputs, timestep=timestep)
            per_token = ((pred.float() - target.float()) ** 2).reshape(-1, target.shape[-1]).mean(-1)
            if weights is not None and weights.numel() == per_token.numel():
                loss = (per_token * weights).sum() / weights.sum().clamp_min(1e-6)
            else:
                loss = per_token.mean()
            loss = loss * sched.training_weight(timestep)

            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            running.append(float(loss.detach()))
            bar.update(1)
            bar.set_postfix(avr_loss=f"{sum(running) / len(running):.4f}")

        if epoch < epochs and epoch % save_every == 0:
            save_lora(pipe, out_dir / checkpoint_name(cfg["output_name"], epoch),
                      float(cfg["network_alpha"]))
        if cfg["samples"] and (epoch % sample_every == 0 or epoch == epochs):
            render_samples(pipe, cfg, cache_dir, epoch, device)
    bar.close()
    save_lora(pipe, out_dir / checkpoint_name(cfg["output_name"], None), float(cfg["network_alpha"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train(cfg)


if __name__ == "__main__":
    main()
