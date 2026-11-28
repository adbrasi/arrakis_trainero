"""MiniMax-H3-Image LoRA trainer on DiffSynth-Studio.

Runs inside the DiffSynth engine venv (`accelerate launch minimax_h3_diffsynth.py
--config run.json`), so it imports nothing from the trainero package. DiffSynth
supplies the MiniMax-H3-Image pipeline, ComfyUI-pruned DiT loader, Qwen3-VL text
encoder, VAE and distilled 6-step flow-matching scheduler; the loop follows
Arrakis Trainero's conventions: a "steps" tqdm bar with avr_loss, "epoch i/N"
lines, `<name>-000001.safetensors` ComfyUI-format checkpoints and
`sample/<name>_e000001_00_*.png`.

Two stages share one process so the 32B Qwen3-VL text encoder and the 33B DiT
never share VRAM:
  1. Cache: load ONLY text_encoder + vae + processor, pre-compute and save to
     disk the full deterministic pipeline inputs (prompt_embeds, vision tokens,
     input_latents, reference_latents, packed rotary sequence) for every
     training item (0, 1, or 2+ reference images) and every validation sample.
     Free text_encoder before Stage 2.
  2. Train: load ONLY the DiT (+ optional pdd_heads if unpruned) on GPU and
     keep the small VAE on CPU until sampling. Optional DeCFG training adapter
     (`preset_lora`) is fused during training steps and temporarily unfused
     during epoch sampling so previews match real distilled 6-step inference.

The helpers at the top are pure (no torch) so they are unit-tested from the
server venv.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PATCH = 32  # MiniMax-H3-Image VAE stride 16 x DiT patch 2 = 32 px canvas multiple
DEFAULT_TARGET_MODULES = "attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2"


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def fit_size(width: int, height: int, budget_pixels: int, multiple: int = PATCH,
             upscale: bool = False) -> tuple[tuple[int, int], tuple[int, int, int, int]]:
    """Scale (width, height) to `budget_pixels`, keeping aspect ratio, then the
    centred crop box that makes both sides a multiple of `multiple` (32 for H3).

    Never upscales unless `upscale=True`.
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


def comfy_lora_names(names: list[str], adapter: str = "default") -> dict[str, str]:
    """peft parameter name -> ComfyUI generic LoRA key for MiniMax-H3-Image.

    `blocks.0.attn.qkv_proj.lora_A.default.weight` becomes
    `diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight`. Any other adapter
    (such as a frozen training adapter) is skipped.
    """
    a_tag = f".lora_A.{adapter}."
    b_tag = f".lora_B.{adapter}."
    out = {}
    for name in names:
        if a_tag not in name and b_tag not in name:
            continue
        clean = name.replace(f".{adapter}.", ".")
        out[name] = "diffusion_model." + clean
    return out


def lora_modules(names: list[str], adapter: str = "default") -> list[str]:
    """The module paths touched by `adapter`'s LoRA state dict (one alpha each)."""
    a_tag = f".lora_A.{adapter}."
    b_tag = f".lora_B.{adapter}."
    mods = set()
    for name in names:
        for tag in (a_tag, b_tag):
            if tag in name:
                mods.add(name.split(tag)[0])
    return sorted(mods)


def checkpoint_name(output_name: str, epoch: int | None) -> str:
    """musubi's naming: `<name>-000003.safetensors` per epoch, `<name>.safetensors` last."""
    if epoch is None:
        return f"{output_name}.safetensors"
    return f"{output_name}-{epoch:06d}.safetensors"


def sample_name(output_name: str, epoch: int, idx: int) -> str:
    """musubi's sample naming, which server.parse_sample_name reads."""
    return f"{output_name}_e{epoch:06d}_{idx:02d}_{time.strftime('%Y%m%d%H%M%S')}.png"


def _find_stem(directory: str | None, stem: str) -> Path | None:
    if not directory:
        return None
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        p = Path(directory) / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def subset_control_dirs(sub: dict) -> list[str]:
    """Ordered list of control directories for a subset (`<Picture 1>`, `<Picture 2>`, ...)."""
    if sub.get("control_dirs"):
        return [str(d) for d in sub["control_dirs"] if d]
    if sub.get("control_dir"):
        return [str(sub["control_dir"])]
    return []


def sample_controls(sample: dict) -> list[str]:
    """Ordered list of reference image paths for a validation sample."""
    if sample.get("ctrl_imgs"):
        return [str(p) for p in sample["ctrl_imgs"] if p]
    if sample.get("ctrl_img"):
        return [str(sample["ctrl_img"])]
    return []


def list_items(subsets: list[dict]) -> list[dict]:
    """Every training item across all subsets, with 0, 1, or 2+ controls in order.

    Every declared control directory must have a matching file for every image
    in that subset so an edit pair never silently degrades into text-to-image.
    """
    items = []
    for si, sub in enumerate(subsets):
        root = Path(sub["dir"])
        ctrl_dirs = subset_control_dirs(sub)
        for p in sorted(root.iterdir()):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTS):
                continue
            cap = p.with_suffix(".txt")
            if not cap.exists():
                raise SystemExit(f"sem caption: {cap}")
            controls: list[str] = []
            for cd in ctrl_dirs:
                ctrl = _find_stem(cd, p.stem)
                if ctrl is None:
                    raise SystemExit(f"sem imagem de controle para {p.name} em {cd}")
                controls.append(str(ctrl))
            items.append({
                "subset": si,
                "image": str(p),
                "caption": cap.read_text(encoding="utf-8").strip(),
                "controls": controls,
            })
    return items


def epoch_order(items: list[dict], subsets: list[dict], seed: int, epoch: int) -> list[int]:
    """Indices of one epoch: each item repeated by its subset's num_repeats, shuffled."""
    order = [i for i, it in enumerate(items)
             for _ in range(max(1, int(subsets[it["subset"]].get("num_repeats", 1))))]
    random.Random(seed * 1000 + epoch).shuffle(order)
    return order


def item_cache_key(item: dict, budget_pixels: int, seed: int) -> str:
    """Stable hash for one preprocessed training item."""
    parts = [
        "h3_v1",
        str(budget_pixels),
        str(seed),
        item["image"],
        item["caption"],
        *item["controls"],
    ]
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def sample_cache_key(sample: dict, min_gen_area: int) -> str:
    """Stable hash for one validation sample's cached conditioning."""
    parts = [
        "h3_sample_v1",
        str(sample["width"]),
        str(sample["height"]),
        str(sample["seed"]),
        str(min_gen_area),
        sample["prompt"],
        *sample_controls(sample),
    ]
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Training & caching (torch from here on)
# ---------------------------------------------------------------------------


def _load_rgb(path: str):
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def _load_fitted(path: str, size, box):
    from PIL import Image

    im = _load_rgb(path)
    return im.resize(size, Image.LANCZOS).crop(box)


def _text_encoder_config(model: dict):
    from diffsynth.core import ModelConfig

    te_files = model.get("text_encoder_files")
    if te_files:
        return ModelConfig(path=te_files if len(te_files) > 1 else te_files[0])
    return ModelConfig(path=model["text_encoder"])


def _to_cpu_compact(obj):
    import torch

    if isinstance(obj, torch.Tensor):
        t = obj.detach().to("cpu")
        if t.dtype == torch.float32:
            t = t.to(torch.bfloat16)
        return t
    if isinstance(obj, list):
        return [_to_cpu_compact(x) for x in obj]
    return obj


def _to_device(data: dict, device) -> dict:
    import torch

    out = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device)
        elif isinstance(v, list):
            out[k] = [x.to(device=device) if isinstance(x, torch.Tensor) else x for x in v]
        else:
            out[k] = v
    return out


def cache_dataset(cfg: dict, items: list[dict], subsets: list[dict],
                  cache_dir: Path, device) -> tuple[list[Path], list[Path]]:
    """Stage 1: pre-compute text+vision embeddings, reference latents and target
    latents for every training item and validation sample, then free the 32B
    text encoder so it never shares VRAM with the 33B DiT."""
    import torch
    from diffsynth.core import ModelConfig
    from diffsynth.pipelines.minimax_h3_image import (
        MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
        MINIMAX_H3_IMAGE_MIN_GENERATION_AREA,
        MiniMaxH3ImagePipeline,
    )
    from tqdm import tqdm

    cache_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    item_paths: list[Path] = []
    todo_items: list[tuple[int, dict, int, Path]] = []
    for idx, it in enumerate(items):
        sub = subsets[it["subset"]]
        budget = int(sub["resolution"][0]) * int(sub["resolution"][1])
        p = cache_dir / f"item_{item_cache_key(it, budget, seed + idx)}.pt"
        item_paths.append(p)
        if not p.exists():
            todo_items.append((idx, it, budget, p))

    sample_min_area = int(cfg.get("sample_min_generation_area", MINIMAX_H3_IMAGE_MIN_GENERATION_AREA))
    sample_paths: list[Path] = []
    todo_samples: list[tuple[int, dict, int, Path]] = []
    for sidx, s in enumerate(cfg.get("samples") or []):
        s_area = int(s.get("min_generation_area", sample_min_area))
        p = cache_dir / f"sample_{sample_cache_key(s, s_area)}.pt"
        sample_paths.append(p)
        if not p.exists():
            todo_samples.append((sidx, s, s_area, p))

    if not todo_items and not todo_samples:
        print(f"cache já pronto ({len(item_paths)} itens, {len(sample_paths)} samples)", flush=True)
        return item_paths, sample_paths

    print(f"Estágio 1 (cache): codificando {len(todo_items)} itens + {len(todo_samples)} samples "
          f"com Qwen3-VL + VAE...", flush=True)
    t0 = time.time()
    model = cfg["model"]
    processor_path = model.get("processor") or model["text_encoder"]
    pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=[_text_encoder_config(model), ModelConfig(path=model["vae"])],
        processor_config=ModelConfig(path=processor_path),
    )

    with torch.no_grad():
        for idx, it, budget, out_path in tqdm(todo_items, desc="cache", file=sys.stdout, mininterval=2.0):
            from PIL import Image

            raw = _load_rgb(it["image"])
            size, box = fit_size(raw.size[0], raw.size[1], budget)
            image = raw.resize(size, Image.LANCZOS).crop(box)
            ctrls = [_load_rgb(c) for c in it["controls"]] if it["controls"] else None

            inputs_posi = {"prompt": it["caption"]}
            inputs_nega = {}
            inputs_shared = {
                "cfg_scale": 1.0,
                "input_image": image,
                "edit_image": ctrls,
                "height": image.size[1],
                "width": image.size[0],
                "min_generation_area": 1024,
                "max_sequence_length": MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
                "seed": seed + idx,
                "rand_device": "cpu",
                "tiling": True,
                "tile_encode_batch_size": 4,
            }
            for unit in pipe.units:
                inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
                    unit, pipe, inputs_shared, inputs_posi, inputs_nega
                )

            payload = {
                "input_latents": _to_cpu_compact(inputs_shared["input_latents"]),
                "prompt_embeds": _to_cpu_compact(inputs_posi["prompt_embeds"]),
                "position_ids": inputs_posi["position_ids"].detach().to("cpu"),  # keep float64!
                "token_tags": inputs_posi["token_tags"].detach().to("cpu"),
                "image_indices": inputs_posi["image_indices"].detach().to("cpu"),
                "text_indices": inputs_posi["text_indices"].detach().to("cpu"),
                "reference_latents": _to_cpu_compact(inputs_shared.get("reference_latents")),
                "num_reference_rows": int(inputs_shared.get("num_reference_rows", 0)),
            }
            tmp = out_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            os.replace(tmp, out_path)

        for sidx, s, s_area, out_path in todo_samples:
            ctrls_paths = sample_controls(s)
            ctrls = [_load_rgb(c) for c in ctrls_paths] if ctrls_paths else None
            inputs_posi = {"prompt": s["prompt"]}
            inputs_nega = {}
            inputs_shared = {
                "cfg_scale": float(s.get("cfg", 1.0)),
                "input_image": None,
                "edit_image": ctrls,
                "height": int(s["height"]),
                "width": int(s["width"]),
                "min_generation_area": s_area,
                "max_sequence_length": MINIMAX_H3_IMAGE_MAX_SEQUENCE_LENGTH,
                "seed": int(s["seed"]),
                "rand_device": "cpu",
                "tiling": True,
                "tile_encode_batch_size": 4,
            }
            for unit in pipe.units:
                inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(
                    unit, pipe, inputs_shared, inputs_posi, inputs_nega
                )

            payload = {
                "prompt_embeds": _to_cpu_compact(inputs_posi["prompt_embeds"]),
                "position_ids": inputs_posi["position_ids"].detach().to("cpu"),
                "token_tags": inputs_posi["token_tags"].detach().to("cpu"),
                "image_indices": inputs_posi["image_indices"].detach().to("cpu"),
                "text_indices": inputs_posi["text_indices"].detach().to("cpu"),
                "reference_latents": _to_cpu_compact(inputs_shared.get("reference_latents")),
                "num_reference_rows": int(inputs_shared.get("num_reference_rows", 0)),
                "latent_height": int(inputs_shared["latent_height"]),
                "latent_width": int(inputs_shared["latent_width"]),
                "output_height": int(inputs_shared["output_height"]),
                "output_width": int(inputs_shared["output_width"]),
            }
            tmp = out_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            os.replace(tmp, out_path)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Estágio 1 concluído em {time.time() - t0:.1f}s", flush=True)
    return item_paths, sample_paths


def save_lora(pipe, path: Path, alpha: float) -> None:
    import torch
    from safetensors.torch import save_file

    params = {n: p for n, p in pipe.dit.named_parameters() if p.requires_grad}
    mapping = comfy_lora_names(list(params), adapter="default")
    state = {new: params[old].detach().to(torch.bfloat16).contiguous().cpu()
             for old, new in mapping.items()}
    for mod in lora_modules(list(params), adapter="default"):
        state[f"diffusion_model.{mod}.alpha"] = torch.tensor(float(alpha))
    tmp = path.with_name(path.name + ".tmp")
    save_file(state, str(tmp), metadata={"format": "pt", "arch": "minimax-h3-image"})
    os.replace(tmp, path)
    print(f"checkpoint salvo: {path.name}", flush=True)


def _toggle_preset_lora(pipe, preset_lora_sd: dict | None, alpha: float) -> None:
    """Fuse (+1.0) or unfuse (-1.0) a DeCFG training adapter onto `base_layer`
    weights without touching our trainable PEFT LoRA parameters."""
    if not preset_lora_sd:
        return
    import torch

    named_mods = dict(pipe.dit.named_modules())
    # Group lora_A / lora_B / alpha by module name
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in preset_lora_sd.items():
        clean = k
        for prefix in ("diffusion_model.", "pipe.dit.", "transformer.", "model."):
            if clean.startswith(prefix):
                clean = clean[len(prefix):]
                break
        for suffix, slot in ((".lora_A.weight", "A"), (".lora_B.weight", "B"),
                             (".lora_down.weight", "A"), (".lora_up.weight", "B"),
                             (".lora_A.default.weight", "A"), (".lora_B.default.weight", "B"),
                             (".alpha", "alpha")):
            if clean.endswith(suffix):
                mod_name = clean[:-len(suffix)]
                grouped.setdefault(mod_name, {})[slot] = v
                break

    patched = 0
    with torch.no_grad():
        for mod_name, parts in grouped.items():
            if "A" not in parts or "B" not in parts:
                continue
            mod = named_mods.get(mod_name)
            if mod is None:
                continue
            target = getattr(mod, "base_layer", mod)
            if not hasattr(target, "weight") or target.weight is None:
                continue
            w = target.weight
            if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                continue
            a = parts["A"].to(device=w.device, dtype=torch.float32)
            b = parts["B"].to(device=w.device, dtype=torch.float32)
            rank = a.shape[0]
            scale = (float(parts["alpha"].item()) / rank) if "alpha" in parts else 1.0
            delta = (b @ a) * (scale * alpha)
            w.data.add_(delta.to(w.dtype))
            patched += 1
    if patched:
        action = "fundido" if alpha > 0 else "removido para sampling"
        print(f"DeCFG training adapter {action} em {patched} camadas", flush=True)


def render_samples(pipe, vae, cfg: dict, sample_paths: list[Path],
                   epoch: int, device, preset_lora_sd: dict | None = None) -> None:
    import torch
    from PIL import Image

    out_dir = Path(cfg["output_dir"]) / "sample"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe.dit.eval()
    _toggle_preset_lora(pipe, preset_lora_sd, -1.0)
    vae.to(device)
    pipe.vae = vae
    try:
        for idx, (s, spath) in enumerate(zip(cfg["samples"], sample_paths)):
            started = time.time()
            cached = _to_device(torch.load(spath, map_location="cpu", weights_only=False), device)
            steps = int(s.get("steps", 6))
            distilled = bool(s.get("distilled", True))
            pipe.scheduler.set_timesteps(steps, distilled=distilled)

            generator = torch.Generator("cpu").manual_seed(int(s["seed"]))
            c = int(vae.latents_mean.shape[1])
            latents = torch.randn(
                (1, c, 1, cached["latent_height"], cached["latent_width"]),
                generator=generator, device="cpu", dtype=torch.float32,
            ).to(device)

            with torch.no_grad():
                for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
                    t_step = timestep.to(dtype=torch.float32, device=device)
                    noise_pred = pipe.model_fn(
                        dit=pipe.dit,
                        pdd_heads=pipe.pdd_heads,
                        latents=latents,
                        prompt_embeds=cached["prompt_embeds"],
                        position_ids=cached["position_ids"],
                        token_tags=cached["token_tags"],
                        image_indices=cached["image_indices"],
                        text_indices=cached["text_indices"],
                        reference_latents=cached["reference_latents"],
                        num_reference_rows=cached["num_reference_rows"],
                        timestep=t_step,
                    )
                    latents = pipe.step(pipe.scheduler, progress_id=progress_id,
                                        noise_pred=noise_pred, latents=latents)
                image = pipe.decode_latents(latents, tiling=True, tile_decode_batch_size=32)
                if image.size != (cached["output_width"], cached["output_height"]):
                    image = image.resize((cached["output_width"], cached["output_height"]), Image.LANCZOS)
            image.save(out_dir / sample_name(cfg["output_name"], epoch, idx))
            print(f"sample {idx + 1}/{len(cfg['samples'])}: {time.time() - started:.1f}s/it", flush=True)
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()
        _toggle_preset_lora(pipe, preset_lora_sd, +1.0)
        pipe.scheduler.set_timesteps(6, training=True, distilled=True)
        pipe.scheduler.linear_timesteps_weights.fill_(1.0)
        pipe.dit.train()
    print(f"samples da época {epoch} salvos", flush=True)


def train(cfg: dict) -> None:
    import torch
    from accelerate import Accelerator
    from diffsynth.core import ModelConfig
    from diffsynth.diffusion import DiffusionTrainingModule
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline
    from safetensors.torch import load_file
    from tqdm import tqdm

    accelerator = Accelerator(gradient_accumulation_steps=1)
    device = accelerator.device
    torch.manual_seed(int(cfg["seed"]))

    subsets = cfg["subsets"]
    items = list_items(subsets)
    if not items:
        raise SystemExit("nenhuma imagem nos datasets")

    cache_dir = Path(cfg["caption_cache"])
    item_paths, sample_paths = cache_dataset(cfg, items, subsets, cache_dir, device)

    print("Estágio 2 (treino): carregando DiT na GPU...", flush=True)
    model = cfg["model"]
    helper = DiffusionTrainingModule()
    vram = helper.parse_vram_config(fp8=bool(cfg.get("fp8_dit")), offload=False, device=device)
    dit_configs = [ModelConfig(path=model["dit"], **vram)]
    if model.get("pdd_heads"):
        dit_configs.append(ModelConfig(path=model["pdd_heads"]))
    pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=dit_configs,
        processor_config=None,
    )
    # Load VAE on CPU only (moved to GPU briefly during render_samples)
    vae_pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cpu",
        model_configs=[ModelConfig(path=model["vae"])],
        processor_config=None,
    )
    vae = vae_pipe.vae
    del vae_pipe

    pipe.scheduler.set_timesteps(6, training=True, distilled=True)
    pipe.scheduler.linear_timesteps_weights.fill_(1.0)
    pipe.freeze_except([])

    preset_lora_sd = None
    preset_path = model.get("preset_lora")
    if preset_path and Path(preset_path).exists():
        preset_lora_sd = load_file(str(preset_path))
        _toggle_preset_lora(pipe, preset_lora_sd, +1.0)

    target_str = cfg.get("lora_target_modules", DEFAULT_TARGET_MODULES)
    pipe.dit = helper.add_lora_to_model(
        pipe.dit,
        target_modules=helper.parse_lora_target_modules(pipe.dit, target_str),
        lora_rank=int(cfg["network_dim"]),
        lora_alpha=float(cfg["network_alpha"]),
        upcast_dtype=torch.bfloat16,
    )
    pipe.dit.train()
    trainable = [p for p in pipe.dit.parameters() if p.requires_grad]
    print(f"LoRA rank {cfg['network_dim']}: {sum(p.numel() for p in trainable) / 1e6:.1f}M parâmetros",
          flush=True)

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(cfg["learning_rate"]),
        betas=tuple(cfg.get("betas", (0.9, 0.95))),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )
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

    if cfg.get("samples") and cfg.get("sample_at_first", True):
        render_samples(pipe, vae, cfg, sample_paths, 0, device, preset_lora_sd=preset_lora_sd)

    bar = tqdm(total=per_epoch * epochs, desc="steps", file=sys.stdout, mininterval=1.0)
    for epoch in range(1, epochs + 1):
        print(f"epoch {epoch}/{epochs}", flush=True)
        running = []
        for index in epoch_order(items, subsets, int(cfg["seed"]), epoch):
            cached = _to_device(torch.load(item_paths[index], map_location="cpu", weights_only=False), device)
            input_latents = cached["input_latents"]

            sched = pipe.scheduler
            timestep_id = torch.randint(0, len(sched.timesteps), (1,))
            timestep = sched.timesteps[timestep_id].to(dtype=torch.bfloat16, device=device)
            noise = torch.randn_like(input_latents)
            noisy_latents = sched.add_noise(input_latents, noise, timestep)
            target = sched.training_target(input_latents, noise, timestep)

            pred = pipe.model_fn(
                dit=pipe.dit,
                pdd_heads=pipe.pdd_heads,
                latents=noisy_latents,
                prompt_embeds=cached["prompt_embeds"],
                position_ids=cached["position_ids"],
                token_tags=cached["token_tags"],
                image_indices=cached["image_indices"],
                text_indices=cached["text_indices"],
                reference_latents=cached["reference_latents"],
                num_reference_rows=cached["num_reference_rows"],
                timestep=timestep,
                use_gradient_checkpointing=True,
                use_gradient_checkpointing_offload=gc_offload,
            )
            loss = torch.nn.functional.mse_loss(pred.float(), target.float())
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
        if cfg.get("samples") and (epoch % sample_every == 0 or epoch == epochs):
            render_samples(pipe, vae, cfg, sample_paths, epoch, device, preset_lora_sd=preset_lora_sd)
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
