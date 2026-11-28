"""Model registry: every architecture Arrakis Trainero can train.

Pure data + tiny pure functions. Values come from the owner's proven trainers
(image_lora_arrakis, ltx23, research_anima_train) and the upstream musubi-tuner
docs. There is exactly ONE preset per model — the standard LoRA recipe. The
only user-facing knobs live in the collapsible advanced panel and are applied
as overrides on top of these dicts.

Engines:
  musubi     kohya-ss/musubi-tuner@main            (src/musubi_tuner/<arch>_*.py)
  musubi-ltx AkaneTendo25/musubi-tuner@ltx-2-dev   (scripts at repo root)
  sd-scripts kohya-ss/sd-scripts@main              (anima_train_network.py)
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

ENGINES = {
    "musubi": {
        "repo": "https://github.com/kohya-ss/musubi-tuner.git",
        "branch": "main",
        "dir": "musubi-tuner",
        "install": "package",  # pip install -e .
        "script_prefix": "src/musubi_tuner/",
    },
    "musubi-ltx": {
        "repo": "https://github.com/AkaneTendo25/musubi-tuner.git",
        "branch": "ltx-2-dev",
        "dir": "musubi-ltx",
        "install": "package",
        "script_prefix": "",  # scripts live at repo root in this fork
    },
    "sd-scripts": {
        "repo": "https://github.com/kohya-ss/sd-scripts.git",
        "branch": "main",
        "dir": "sd-scripts",
        "install": "requirements",  # pip install -r requirements.txt (installs '.')
        "script_prefix": "",
    },
    "diffsynth": {
        # Library only: the training loop is trainero/trainers/flux3_diffsynth.py
        "repo": "https://github.com/modelscope/DiffSynth-Studio.git",
        "branch": "main",
        "dir": "DiffSynth-Studio",
        "install": "package",
        "script_prefix": "",
    },
    "captioner": {
        "repo": "https://github.com/adbrasi/data_araknideo.git",
        "branch": "main",
        "dir": "data_araknideo",
        "install": "requirements",
        "script_prefix": "",
        # The only engine whose *content* changes between runs while its
        # dependencies do not: the caption prompts live here. Without this a
        # long-lived pod captions a whole dataset with a stale prompt and the
        # owner only finds out after the training.
        "pull": True,
    },
}

# ---------------------------------------------------------------------------
# Caption presets (data_araknideo prompt profiles)
# ---------------------------------------------------------------------------

CAPTION_PROFILES = {
    "image": [
        {"key": "anima-character", "label": "Personagem (Anima)", "var": "trigger_character"},
        {"key": "anima-style", "label": "Estilo (Anima)", "var": "trigger_style"},
        {"key": "anima-concept", "label": "Conceito (Anima)", "var": None},
        {"key": "anima-outfit", "label": "Outfit (Anima)", "var": "trigger_outfit"},
        {"key": "default", "label": "NSFW prosa (Flux/Qwen/Krea)", "var": None},
        # extra_vars: optional profile variables filled from the project (the
        # class lives in step 01 next to the trigger), never asked twice.
        {"key": "krea2-character", "label": "Personagem (Krea 2)", "var": "character_name",
         "extra_vars": ["character_class"]},
        {"key": "generic-character", "label": "Personagem genérico", "var": "character_name"},
        {"key": "generic-style", "label": "Estilo genérico", "var": "style_name"},
    ],
    "video": [
        {"key": "nsfw_caption_video", "label": "Animação em loop NSFW", "var": None},
        {"key": "grok_looping_animation_template", "label": "Loop LTX 2.3 (template novo)", "var": None},
        {"key": "live-wallpaper", "label": "Live wallpaper", "var": None},
        {"key": "live_wallpaper_game_cg", "label": "Live wallpaper game CG", "var": None},
    ],
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# downloads: (repo, file_in_repo, local_subpath). local paths relative to
#   MODELS_DIR/<model_key>/. A trailing "/" in file means snapshot of that dir.
# train: keys are the training-script argument names (written to train.toml
#   for engines that support --config_file, or passed as CLI otherwise).
# vram_tiers: first entry whose min_gb <= detected VRAM wins; extra args merge
#   into the train config (and flagged ones into the cache commands).

MODELS = {
    # ------------------------------------------------------------------ IMAGEM
    "krea2": {
        "label": "Krea 2",
        "base_model": "krea/Krea-2-Raw",
        "group": "imagem",
        "media": "image",
        "engine": "musubi",
        "arch": "krea2",
        "downloads": [
            ("krea/Krea-2-Raw", "raw.safetensors", "raw.safetensors"),
            # Qwen-Image-Edit_ComfyUI ships no vae/ at all — the VAE lives in the
            # base Qwen-Image repo (same file the qwen-image presets pull).
            ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
            ("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_4b_bf16.safetensors", "qwen3vl_4b_bf16.safetensors"),
        ],
        "model_args": {"dit": "raw.safetensors", "vae": "qwen_image_vae.safetensors", "text_encoder": "qwen3vl_4b_bf16.safetensors"},
        "cache_latents_args": {"vae": "qwen_image_vae.safetensors"},
        "cache_te_args": {"text_encoder": "qwen3vl_4b_bf16.safetensors", "batch_size": 4},
        "network_module": "networks.lora_krea2",
        "train": {
            "network_dim": 32, "network_alpha": 32,
            "learning_rate": 1e-4, "optimizer_type": "adamw8bit", "lr_scheduler": "cosine",
            "timestep_sampling": "krea2_shift", "weighting_scheme": "none",
        },
        # Sampling on the K2 RAW model is CFG-based, and musubi only turns CFG
        # on when the prompt line carries a negative prompt (--n); the scale is
        # --l, NOT --g (--g is embedded guidance, which K2 ignores). Without
        # these two the samples come out blurry BY DESIGN (docs/krea2.md).
        # 5.5 is the official default (K2 "guidance 4.5" + 1). Every other
        # arch here injects its own default negative, so only K2 needs this.
        "sample_args": {"l": 5.5, "n": "blurry, low quality, jpeg artifacts, watermark, text"},
        "resolution": [1024, 1024],
        "target_steps": 2000,
        # The plain LoRA mode resolves a recipe per kind (character / style /
        # mixed) instead of the target_steps above — see krea2_recipe().
        "recipes": True,
        # mixed_batch_size: only the mixed recipe batches (hundreds of images,
        # 5-6k steps); character and style follow the research at batch 1.
        "vram_tiers": [
            {"min_gb": 70, "train": {}, "mixed_batch_size": 4},
            # fp8 halves the 28 main blocks to ~12 GB (docs/krea2.md), leaving
            # a 32 GB card (RTX 5090) room for activations plus the ~8 GB text
            # encoder that visits at sample time — swapping blocks there only
            # costs step time. Swap starts at 24 GB cards, where fp8 alone sits
            # exactly at the limit during sampling.
            {"min_gb": 30, "train": {"fp8_base": True, "fp8_scaled": True}, "mixed_batch_size": 2},
            {"min_gb": 22, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 8}},
            {"min_gb": 0, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 20}},
        ],
    },
    "anima": {
        "label": "Anima",
        "base_model": "circlestone-labs/Anima",
        "group": "imagem",
        "media": "image",
        "engine": "sd-scripts",
        "arch": "anima",
        "downloads": [
            ("circlestone-labs/Anima", "split_files/diffusion_models/anima-preview3-base.safetensors", "anima-preview3-base.safetensors"),
            ("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
            ("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors", "qwen_3_06b_base.safetensors"),
        ],
        "model_args": {
            "pretrained_model_name_or_path": "anima-preview3-base.safetensors",
            "qwen3": "qwen_3_06b_base.safetensors",
            "vae": "qwen_image_vae.safetensors",
        },
        "train_script": "anima_train_network.py",
        "network_module": "networks.lora_anima",
        "train": {
            "network_dim": 32, "network_alpha": 16,
            "learning_rate": 2e-5, "optimizer_type": "AdamW8bit", "lr_scheduler": "cosine",
            "timestep_sampling": "sigmoid", "weighting_scheme": "uniform",
            "discrete_flow_shift": 3.0, "sigmoid_scale": 1.0,
            "vae_chunk_size": 64, "vae_disable_cache": True,
            "network_train_unet_only": True, "full_bf16": True,
            "cache_latents_to_disk": True, "cache_text_encoder_outputs_to_disk": True,
            "save_model_as": "safetensors", "save_precision": "bf16",
            # DO NOT add noise_offset: green-tint artifacts on Anima.
        },
        "resolution": [1024, 1024],
        "bucket_reso_steps": 64,
        "exposures_per_image": 660,
        # sd-scripts LoRA keys do not match what ComfyUI loads for Anima.
        "comfy_convert": {"script": "networks/convert_anima_lora_to_comfy.py"},
        "vram_tiers": [
            {"min_gb": 44, "train": {}, "batch_size": 16},
            {"min_gb": 30, "train": {}, "batch_size": 8},
            {"min_gb": 22, "train": {}, "batch_size": 4},
            {"min_gb": 0, "train": {"blocks_to_swap": 16}, "batch_size": 2},
        ],
    },
    "flux-klein": {
        "label": "Flux Klein",
        "base_model": "black-forest-labs/FLUX.2-klein-base-9B",
        "group": "imagem",
        "media": "image",
        "engine": "musubi",
        "arch": "flux_2",
        "downloads": [
            ("black-forest-labs/FLUX.2-klein-base-9B", "flux-2-klein-base-9b.safetensors", "flux-2-klein-base-9b.safetensors"),
            ("black-forest-labs/FLUX.2-dev", "ae.safetensors", "ae.safetensors"),
            ("black-forest-labs/FLUX.2-klein-9B", "text_encoder/", "text_encoder/"),
        ],
        "model_args": {
            "dit": "flux-2-klein-base-9b.safetensors",
            "vae": "ae.safetensors",
            "text_encoder": "text_encoder/model-00001-of-00004.safetensors",
        },
        "extra_args": {"model_version": "klein-base-9b"},
        "cache_latents_args": {"vae": "ae.safetensors", "model_version": "klein-base-9b"},
        "cache_te_args": {
            "text_encoder": "text_encoder/model-00001-of-00004.safetensors",
            "model_version": "klein-base-9b", "batch_size": 8, "fp8_text_encoder": True,
        },
        "network_module": "networks.lora_flux_2",
        "train": {
            "network_dim": 128, "network_alpha": 128,
            "learning_rate": 1e-4, "optimizer_type": "adamw8bit", "lr_scheduler": "cosine",
            "timestep_sampling": "flux2_shift", "weighting_scheme": "none",
        },
        "resolution": [1024, 1024],
        "supports_control": True,   # FLUX.2 reference image = control_directory
        "target_steps": 2000,
        "vram_tiers": [
            {"min_gb": 70, "train": {}},
            {"min_gb": 30, "train": {"fp8_base": True, "fp8_scaled": True}},
            {"min_gb": 22, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 8}},
            {"min_gb": 0, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 16}},
        ],
    },
    "flux3-klein": {
        # FLUX 3 Image Klein, the undistilled Base checkpoint (5.6B). No musubi
        # support exists, so it trains through DiffSynth-Studio with our own
        # loop (trainero/trainers/flux3_diffsynth.py). LoRAs load on Base and
        # on the 16-step distilled model alike (BFL: scale ~0.75 there).
        "label": "FLUX 3 Klein",
        "base_model": "black-forest-labs/flux-3-image-klein-base",
        "group": "imagem",
        "media": "image",
        "engine": "diffsynth",
        "trainer": "flux3_diffsynth.py",  # in trainero/trainers/
        "downloads": [
            ("black-forest-labs/flux-3-image-klein-base", "model.safetensors", "model.safetensors"),
            ("black-forest-labs/flux-3-image-klein-base", "vae/", "vae/"),
            ("black-forest-labs/flux-3-image-klein-base", "text_encoder/", "text_encoder/"),
        ],
        "model_args": {
            "dit": "model.safetensors",
            "vae": "vae/diffusion_pytorch_model.safetensors",
            # a directory: the two weight shards and the processor files
            "text_encoder": "text_encoder",
        },
        # BFL's LoRA guide (docs.bfl.ml/flux_3/flux3_image_klein.md): rank 32,
        # AdamW betas (0.9, 0.95), lr 1e-4, constant after warmup.
        "train": {
            "network_dim": 32, "network_alpha": 32,
            "learning_rate": 1e-4, "optimizer_type": "adamw", "lr_scheduler": "constant_with_warmup",
            "betas": [0.9, 0.95], "weight_decay": 0.01, "max_warmup_steps": 200,
        },
        # Base samples at CFG 3.5; BFL uses 50 steps, 28 is the time we spend
        # on a preview every epoch.
        "sample_args": {"cfg": 3.5, "steps": 28},
        "resolution": [1024, 1024],
        "supports_control": True,   # reference image = edit_image
        "target_steps": 3000,
        "net_types": ["lora"],
        # The text encoder never shares the card with the DiT: every caption is
        # encoded once before training and the encoder is freed. What is left
        # is the 11 GB bf16 DiT plus activations, which a 24 GB card holds at
        # 1 MP target + 1 MP reference. Below that, activations move to the CPU,
        # and only the smallest cards store the DiT in fp8.
        "vram_tiers": [
            {"min_gb": 20, "train": {}},
            {"min_gb": 14, "train": {"gradient_checkpointing_offload": True}},
            {"min_gb": 0, "train": {"gradient_checkpointing_offload": True, "fp8_dit": True}},
        ],
    },
    "minimax-h3-image": {
        # MiniMax-H3-Image (33.1B DiT, 6-step CFG-distilled, native multi-reference
        # editing via <Picture 1>, <Picture 2>...). Trained through DiffSynth-Studio
        # with our two-stage split loop (trainero/trainers/minimax_h3_diffsynth.py)
        # on Comfy-Org's AdaLN-pruned checkpoint so LoRAs load directly in ComfyUI.
        "label": "MiniMax H3-Image",
        "base_model": "Comfy-Org/MiniMax-H3-Image",
        "group": "imagem",
        "media": "image",
        "engine": "diffsynth",
        "trainer": "minimax_h3_diffsynth.py",  # in trainero/trainers/
        "downloads": [
            ("Comfy-Org/MiniMax-H3-Image", "diffusion_models/minimax_h3_image_pruned_bf16.safetensors",
             "minimax_h3_image_pruned_bf16.safetensors"),
            ("Comfy-Org/MiniMax-H3-Image", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
             "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
            ("MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors",
             "vae/diffusion_pytorch_model.safetensors"),
            ("MiniMaxAI/MiniMax-H3-Image", "processor/", "processor/"),
        ],
        "model_args": {
            "dit": "minimax_h3_image_pruned_bf16.safetensors",
            "vae": "vae/diffusion_pytorch_model.safetensors",
            "text_encoder": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "processor": "processor",
        },
        "train": {
            "network_dim": 32, "network_alpha": 32,
            "learning_rate": 1e-4, "optimizer_type": "adamw", "lr_scheduler": "constant_with_warmup",
            "betas": [0.9, 0.95], "weight_decay": 0.01, "max_warmup_steps": 200,
            "lora_target_modules": "attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2",
        },
        # Distilled 6-step checkpoint, no CFG
        "sample_args": {"cfg": 1.0, "steps": 6},
        "resolution": [1024, 1024],
        "supports_control": True,
        "multi_ref_style_rush": True,  # Dataset 3 uses 2 native refs (<Picture 1>, <Picture 2>)
        "target_steps": 3000,
        "net_types": ["lora"],
        "vram_tiers": [
            {"min_gb": 72, "train": {}},
            {"min_gb": 44, "train": {"gradient_checkpointing_offload": True}},
            {"min_gb": 0, "train": {"gradient_checkpointing_offload": True, "fp8_dit": True}},
        ],
    },
    "qwen-image": {
        "label": "Qwen Image",
        "base_model": "Comfy-Org/Qwen-Image_ComfyUI",
        "group": "imagem",
        "media": "image",
        "engine": "musubi",
        "arch": "qwen_image",
        "downloads": [
            ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/diffusion_models/qwen_image_bf16.safetensors", "qwen_image_bf16.safetensors"),
            ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
            ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b.safetensors", "qwen_2.5_vl_7b.safetensors"),
        ],
        "model_args": {"dit": "qwen_image_bf16.safetensors", "vae": "qwen_image_vae.safetensors", "text_encoder": "qwen_2.5_vl_7b.safetensors"},
        "cache_latents_args": {"vae": "qwen_image_vae.safetensors"},
        "cache_te_args": {"text_encoder": "qwen_2.5_vl_7b.safetensors", "batch_size": 8},
        "network_module": "networks.lora_qwen_image",
        "train": {
            "network_dim": 64, "network_alpha": 64,
            "learning_rate": 5e-5, "optimizer_type": "adamw8bit", "lr_scheduler": "cosine",
            "timestep_sampling": "shift", "weighting_scheme": "none", "discrete_flow_shift": 2.2,
        },
        "resolution": [1024, 1024],
        "target_steps": 2000,
        "vram_tiers": [
            {"min_gb": 70, "train": {}},
            {"min_gb": 38, "train": {"fp8_base": True, "fp8_scaled": True}},
            # 32 GB (RTX 5090) used to fall to the 22 GB tier and swap 16 blocks
            # while sitting at 18 GB of 32. The DiT is 40.9 GB in bf16, so ~20.5
            # at fp8; measured overhead outside the blocks is ~4.3 GB, which puts
            # training near 25 GB with nothing swapped. The margin that is left
            # is for the 7B text encoder that loads to encode the sample prompt,
            # so a few blocks still travel — 8, not 16. Raise or zero it from the
            # advanced panel if sampling is off.
            {"min_gb": 30, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 8}, "cache_te": {"fp8_vl": True}},
            {"min_gb": 22, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 16}, "cache_te": {"fp8_vl": True}},
            {"min_gb": 0, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 45}, "cache_te": {"fp8_vl": True}},
        ],
    },
    "qwen-image-edit": {
        "label": "Qwen Image Edit",
        "base_model": "Comfy-Org/Qwen-Image-Edit_ComfyUI",
        "group": "imagem",
        "media": "image",
        "engine": "musubi",
        "arch": "qwen_image",
        "downloads": [
            ("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors", "qwen_image_edit_2511_bf16.safetensors"),
            ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "qwen_image_vae.safetensors"),
            ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b.safetensors", "qwen_2.5_vl_7b.safetensors"),
        ],
        "model_args": {"dit": "qwen_image_edit_2511_bf16.safetensors", "vae": "qwen_image_vae.safetensors", "text_encoder": "qwen_2.5_vl_7b.safetensors"},
        "extra_args": {"model_version": "edit-2511"},
        "cache_latents_args": {"vae": "qwen_image_vae.safetensors", "model_version": "edit-2511"},
        "cache_te_args": {"text_encoder": "qwen_2.5_vl_7b.safetensors", "batch_size": 8, "model_version": "edit-2511"},
        "network_module": "networks.lora_qwen_image",
        "train": {
            "network_dim": 64, "network_alpha": 64,
            "learning_rate": 5e-5, "optimizer_type": "adamw8bit", "lr_scheduler": "cosine",
            "timestep_sampling": "shift", "weighting_scheme": "none", "discrete_flow_shift": 2.2,
        },
        "resolution": [1024, 1024],
        "needs_control": True,  # dataset must ship a control/ folder
        "supports_control": True,
        "control_resolution": [1024, 1024],
        "target_steps": 2000,
        "vram_tiers": [
            {"min_gb": 70, "train": {}},
            {"min_gb": 38, "train": {"fp8_base": True, "fp8_scaled": True}},
            # Same as qwen-image above: a 32 GB card was swapping 20 of 60 blocks
            # to stay at 18 GB of 32. See that comment for the arithmetic.
            {"min_gb": 30, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 8}, "cache_te": {"fp8_vl": True}},
            {"min_gb": 22, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 20}, "cache_te": {"fp8_vl": True}},
            {"min_gb": 0, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 45}, "cache_te": {"fp8_vl": True}},
        ],
    },
    "ideogram": {
        "label": "Ideogram",
        "base_model": "Comfy-Org/Ideogram-4",
        "group": "imagem",
        "media": "image",
        "engine": "musubi",
        "arch": "ideogram4",
        "downloads": [
            ("Comfy-Org/Ideogram-4", "diffusion_models/ideogram4_fp8_scaled.safetensors", "ideogram4_fp8_scaled.safetensors"),
            ("Comfy-Org/Ideogram-4", "text_encoders/qwen3vl_8b_fp8_scaled.safetensors", "qwen3vl_8b_fp8_scaled.safetensors"),
            ("Comfy-Org/Ideogram-4", "vae/flux2-vae.safetensors", "flux2-vae.safetensors"),
        ],
        "model_args": {
            "dit": "ideogram4_fp8_scaled.safetensors",
            # same as Wan: sampling reads args.vae / args.text_encoder
            "vae": "flux2-vae.safetensors",
            "text_encoder": "qwen3vl_8b_fp8_scaled.safetensors",
        },
        "cache_latents_args": {"vae": "flux2-vae.safetensors", "vae_dtype": "bfloat16"},
        "cache_te_args": {"text_encoder": "qwen3vl_8b_fp8_scaled.safetensors"},
        "network_module": "networks.lora_ideogram4",
        "train": {
            "network_dim": 32, "network_alpha": 32,
            "learning_rate": 1e-4, "optimizer_type": "adamw8bit", "lr_scheduler": "cosine",
            # timestep_sampling defaults to ideogram4_shift; weighting must stay none.
        },
        "resolution": [1024, 1024],
        "target_steps": 2000,
        "net_types": ["lora"],  # DiT base is FP8; LoHa/LoKr unverified here
        "vram_tiers": [
            {"min_gb": 44, "train": {}},
            {"min_gb": 22, "train": {"blocks_to_swap": 16}},
            {"min_gb": 0, "train": {"blocks_to_swap": 33}},
        ],
    },
    # ------------------------------------------------------------------- VÍDEO
    "ltx-23": {
        "label": "LTX 2.3",
        "base_model": "Lightricks/LTX-2.3",
        "group": "video",
        "media": "video",
        "engine": "musubi-ltx",
        "arch": "ltx2",
        "downloads": [
            ("Lightricks/LTX-2.3", "ltx-2.3-22b-dev.safetensors", "ltx-2.3-22b-dev.safetensors"),
            ("google/gemma-3-12b-it-qat-q4_0-unquantized", "/", "text_encoder/"),
        ],
        "model_args": {"ltx2_checkpoint": "ltx-2.3-22b-dev.safetensors", "gemma_root": "text_encoder"},
        "network_module": "networks.lora_ltx2",
        "train": {
            "network_dim": 256, "network_alpha": 256,
            "learning_rate": 1e-4, "optimizer_type": "adamw", "lr_scheduler": "cosine",
            "timestep_sampling": "shifted_logit_normal",
            "caption_dropout_rate": 0.05, "max_grad_norm": 1.0,
        },
        "ltx": {
            "version": "2.3", "mode": "v", "first_frame_p": "1.0",
            "resolution": "768x512x81", "fps": 25.0,
            "lora_target_preset": "t2v",
        },
        "resolution": [768, 512],
        "target_steps": 3000,
        "supports_slider_native": True,
        "vram_tiers": [
            {"min_gb": 140, "train": {}},
            {"min_gb": 70, "train": {"fp8_base": True, "fp8_scaled": True}},
            {"min_gb": 44, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 10}, "cache_te": {"gemma_load_in_8bit": True}},
            {"min_gb": 30, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 16}, "cache_te": {"gemma_load_in_8bit": True}},
            {"min_gb": 0, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 24}, "cache_te": {"gemma_load_in_8bit": True}},
        ],
    },
    "wan-22": {
        "label": "Wan 2.2",
        "base_model": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
        "group": "video",
        "media": "video",
        "engine": "musubi",
        "arch": "wan",
        "downloads": [
            ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp16.safetensors", "wan2.2_t2v_low_noise_14B_fp16.safetensors"),
            ("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors", "wan2.2_t2v_high_noise_14B_fp16.safetensors"),
            ("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/vae/wan_2.1_vae.safetensors", "wan_2.1_vae.safetensors"),
            ("Wan-AI/Wan2.1-I2V-14B-720P", "models_t5_umt5-xxl-enc-bf16.pth", "models_t5_umt5-xxl-enc-bf16.pth"),
        ],
        "model_args": {
            "dit": "wan2.2_t2v_low_noise_14B_fp16.safetensors",
            "dit_high_noise": "wan2.2_t2v_high_noise_14B_fp16.safetensors",
            # sampling loads the VAE and T5 from these same args (trainer_base
            # _prepare_sampling); without them --sample_prompts crashes the run
            "vae": "wan_2.1_vae.safetensors",
            "t5": "models_t5_umt5-xxl-enc-bf16.pth",
        },
        "extra_args": {"task": "t2v-A14B"},
        "cache_latents_args": {"vae": "wan_2.1_vae.safetensors"},
        "cache_te_args": {"t5": "models_t5_umt5-xxl-enc-bf16.pth", "batch_size": 8},
        "cache_te_key": "t5",
        "network_module": "networks.lora_wan",
        "train": {
            "network_dim": 32, "network_alpha": 32,
            "learning_rate": 2e-4, "optimizer_type": "adamw8bit", "lr_scheduler": "cosine",
            "timestep_sampling": "shift", "discrete_flow_shift": 3.0,
        },
        "video_dataset": {"target_frames": [1, 33, 65], "frame_extraction": "full", "max_frames": 81, "source_fps": None},
        "resolution": [832, 480],
        "target_steps": 3000,
        "vram_tiers": [
            {"min_gb": 70, "train": {"fp8_base": True, "fp8_scaled": True}},
            {"min_gb": 44, "train": {"fp8_base": True, "fp8_scaled": True, "offload_inactive_dit": True}, "cache_te": {"fp8_t5": True}},
            {"min_gb": 30, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 20}, "cache_te": {"fp8_t5": True}},
            {"min_gb": 0, "train": {"fp8_base": True, "fp8_scaled": True, "blocks_to_swap": 30}, "cache_te": {"fp8_t5": True}},
        ],
    },
}

MODEL_ORDER = ["krea2", "anima", "flux-klein", "flux3-klein", "minimax-h3-image",
               "qwen-image", "qwen-image-edit",
               "ideogram", "ltx-23", "wan-22"]

# Network-type availability. LoRA+ rides on standard LoRA only.
# DoRA is not implemented by any of the chosen backends (musubi has LoRA/LoHa/
# LoKr; sd-scripts' networks.lora_anima has no dora_wd) — documented in README.
NET_TYPES_MUSUBI = ["lora", "loha", "lokr"]
NET_TYPES_SDSCRIPTS = ["lora"]

NETWORK_MODULES = {
    "musubi": {"loha": "networks.loha", "lokr": "networks.lokr"},
    "musubi-ltx": {"loha": "networks.loha", "lokr": "networks.lokr"},
}

LORAPLUS_RATIO = 16  # owner's value in image_lora_arrakis


CONTROL_RESOLUTION = [1024, 1024]

# ---------------------------------------------------------------------------
# Sampling during training
# ---------------------------------------------------------------------------
# One prompt, the same for every image model. It is written to exercise, in a
# single frame, everything that reveals a LoRA going wrong: face and eye contact,
# hands holding an object, fabric, an animal, directional light with shadow, and
# a background with depth.

SAMPLE_PROMPT = (
    "A young woman sits alone at a tall window in a quiet apartment, one knee drawn "
    "up onto the cushioned sill, both hands wrapped around a chipped ceramic mug. "
    "Daylight falls across her in long bars, bright on her cheek and throat, and fine "
    "dust turns slowly in the air. A grey cat lies curled asleep against her hip, one "
    "paw over its face. Her hair spills loose over one shoulder, her sweater slipping "
    "wide at the collar, and she looks straight at the viewer with a soft, unhurried "
    "gaze, eyes meeting the camera, while the city beyond dissolves into hazy blue "
    "rooftops."
)
SAMPLE_STEPS = 28
SAMPLE_GUIDANCE = 4.0
SAMPLE_SEED = 42
SAMPLE_ASPECT = (16, 9)


def sample_resolution(resolution: list[int]) -> list[int]:
    """The frame a sample is rendered at: SAMPLE_ASPECT, same pixel budget.

    Only the sample. The training resolution is untouched — this sets --w/--h on
    the prompt line and nothing else. A square sample crops away most of what a
    style LoRA is actually judged on (full figure, room, background depth), so
    the frame the owner stares at every epoch is the wide one.

    Snapped to multiples of 16 because the VAE strides 8 and the DiT patches 2;
    that snapping is why the ratio lands near 16:9 rather than exactly on it.
    """
    import math

    w_ratio, h_ratio = SAMPLE_ASPECT
    pixels = max(1, int(resolution[0]) * int(resolution[1]))
    height = max(16, int(round(math.sqrt(pixels * h_ratio / w_ratio) / 16)) * 16)
    width = max(16, int(round(height * w_ratio / h_ratio / 16)) * 16)
    return [width, height]


def style_rush_models() -> list[str]:
    """Models that accept a control image, so they can learn style conversion."""
    return [k for k in MODEL_ORDER if MODELS[k].get("supports_control")]


def net_types_for(model_key: str) -> list[str]:
    model = MODELS[model_key]
    if "net_types" in model:
        return model["net_types"]
    if model["engine"] == "sd-scripts":
        return NET_TYPES_SDSCRIPTS
    return NET_TYPES_MUSUBI


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def suggest_schedule(model_key: str, n_items: int) -> dict:
    """Epochs-first schedule: pick num_repeats so an epoch is a meaningful
    unit, then epochs so the TOTAL work lands in the model's sweet spot,
    whatever the dataset size. save_every targets ~10 checkpoints."""
    model = MODELS[model_key]
    n = max(1, n_items)
    if "exposures_per_image" in model:  # Anima: 600-720 exposures per image
        num_repeats = clamp(round(250 / n), 1, 20)
        epochs = clamp(round(model["exposures_per_image"] / num_repeats), 4, 400)
    else:
        target = model.get("target_steps", 2000)
        num_repeats = clamp(round(250 / n), 1, 20)
        epochs = clamp(round(target / (n * num_repeats)), 4, 40)
    save_every = max(1, round(epochs / 10))
    return {"num_repeats": num_repeats, "epochs": epochs, "save_every_n_epochs": save_every}


def vram_tier(model_key: str, vram_gb: float) -> dict:
    for tier in MODELS[model_key]["vram_tiers"]:
        if vram_gb >= tier["min_gb"]:
            return tier
    return MODELS[model_key]["vram_tiers"][-1]


def public_presets() -> dict:
    """JSON-safe snapshot for the frontend."""
    out = {}
    for key in MODEL_ORDER:
        m = MODELS[key]
        out[key] = {
            "key": key,
            "label": m["label"],
            "group": m["group"],
            "media": m["media"],
            "engine": m["engine"],
            "net_types": net_types_for(key),
            "train": {k: v for k, v in m["train"].items()
                      if k in ("network_dim", "network_alpha", "learning_rate", "optimizer_type",
                               "lr_scheduler", "timestep_sampling")},
            "resolution": m.get("resolution"),
            "needs_control": m.get("needs_control", False),
            "supports_control": m.get("supports_control", False),
            "supports_slider_native": m.get("supports_slider_native", False),
            "recipes": m.get("recipes", False),
            "ltx": m.get("ltx"),
        }
    return out


# ---------------------------------------------------------------------------
# Krea 2 recipes (docs/PESQUISA_RECEITAS_KREA2.md)
# ---------------------------------------------------------------------------
# One button, no settings: the kind of LoRA plus the dataset size decide rank,
# total steps and how the epochs are cut. Still epochs, never max steps — the
# step target is only what repeats x epochs are chosen to land on.

LORA_KINDS = ("character", "style", "mixed")
KIND_LABELS = {"character": "personagem", "style": "estilo", "mixed": "misto"}

# (images, total steps), batch 1. 3 -> 1000, 8 -> 1440, 15 -> 2100 are the
# measured optimum on Krea 2 (imagelora); 1 and 30 extend it. Above ~2700 a
# small character set collapses into frontal headshots, hence the cap.
CHARACTER_STEP_ANCHORS = [(1, 1000), (3, 1000), (8, 1450), (15, 2100), (30, 2500)]
CHARACTER_STEP_CAP = 2600
# up to this many images (counted after expansion) a character trains at rank 16
CHARACTER_SMALL_SET = 5
STYLE_LARGE_SET = 300
MIXED_LARGE_SET = 600
# fraction of every mixed epoch spent on the style subset
MIXED_STYLE_SHARE = 0.45
MIXED_CHAR_INFLATE_MAX = 3
MIXED_MAX_EPOCHS = 40
# a character-sized dataset above this is assumed to be a style when the owner
# never picked a kind
AUTO_STYLE_MIN_ITEMS = 40
CHECKPOINTS = 8
CHECKPOINT_RANGE = (7, 10)
STYLE_PREFIX = "style_"


def character_target_steps(n_items: int) -> int:
    n = max(1, int(n_items))
    pts = CHARACTER_STEP_ANCHORS
    if n <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if n <= x1:
            return min(CHARACTER_STEP_CAP, round(y0 + (y1 - y0) * (n - x0) / (x1 - x0)))
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return min(CHARACTER_STEP_CAP, round(y1 + (y1 - y0) / (x1 - x0) * (n - x1)))


def style_target_steps(n_items: int) -> int:
    return clamp(1500 + 12 * max(1, int(n_items)), 2000, 4000)


def mixed_target_steps(n_items: int) -> int:
    return clamp(3500 + 5 * max(1, int(n_items)), 5000, 6000)


def suggest_kind(n_items: int, n_concepts: int = 0) -> str:
    """The kind used until the owner picks one: concept folders mean mixed,
    a big flat folder is a style, anything else is a character."""
    if n_concepts:
        return "mixed"
    return "style" if n_items > AUTO_STYLE_MIN_ITEMS else "character"


def _cut_epochs(steps_per_epoch: int, target: int, cap: int | None = None) -> tuple[int, int]:
    """(epochs, save_every) whose total lands nearest `target` with 7-10 saves.

    Fewer epochs win a tie: every epoch renders a sample, which costs time and
    buys nothing once the checkpoints are already spread evenly.
    """
    spe = max(1, steps_per_epoch)
    best = None
    for save_every in range(1, 41):
        for ckpts in range(CHECKPOINT_RANGE[0], CHECKPOINT_RANGE[1] + 1):
            epochs = save_every * ckpts
            total = epochs * spe
            if cap and total > cap:
                continue
            key = (round(abs(total - target) / target + 0.01 * abs(ckpts - CHECKPOINTS), 4), epochs)
            if best is None or key < best[0]:
                best = (key, epochs, save_every)
    if best is not None and best[0][0] < 0.25:
        return best[1], best[2]
    # one epoch is already a big slice of the target (huge dataset): as many
    # epochs as fit, saving each
    epochs = max(1, round(target / spe))
    if cap:
        epochs = max(1, min(epochs, cap // spe))
    return epochs, max(1, round(epochs / CHECKPOINTS))


def _single_subset_schedule(n: int, target: int, batch_size: int,
                            cap: int | None = None) -> dict:
    """repeats + epochs for one folder, searched jointly so the total lands on
    the target instead of wherever a rounded repeat count leaves it."""
    best = None
    for repeats in range(1, 201):
        spe = math.ceil(n * repeats / batch_size)
        if spe * CHECKPOINT_RANGE[0] > target * 1.25:
            break
        epochs, save_every = _cut_epochs(spe, target, cap)
        total = spe * epochs
        if cap and total > cap:
            continue
        ckpts = epochs // save_every
        key = (round(abs(total - target) / target + 0.01 * abs(ckpts - CHECKPOINTS), 4),
               epochs, repeats)
        if best is None or key < best[0]:
            best = (key, repeats, epochs, save_every, total)
    if best is None:  # even one repeat overshoots: one pass per epoch
        epochs, save_every = _cut_epochs(math.ceil(n / batch_size), target, cap)
        return {"num_repeats": 1, "epochs": epochs, "save_every_n_epochs": save_every,
                "est_steps": math.ceil(n / batch_size) * epochs}
    _, repeats, epochs, save_every, total = best
    return {"num_repeats": repeats, "epochs": epochs, "save_every_n_epochs": save_every,
            "est_steps": total}


def mixed_repeats(concepts: list[dict], style_share: float = MIXED_STYLE_SHARE) -> list[dict]:
    """num_repeats per concept folder.

    Every character gets the same exposure per epoch (as many samples as the
    largest character folder) and the style folders together take
    `style_share` of the epoch. When the style pool is so big that one pass of
    it already exceeds that share, the characters are raised to make room — but
    at most MIXED_CHAR_INFLATE_MAX times, because past that a 10-image
    character would be shown hundreds of times per image, far beyond what its
    own character recipe allows. The style then simply ends up above its share.
    """
    chars = [c for c in concepts if not c.get("style") and c["items"] > 0]
    styles = [c for c in concepts if c.get("style") and c["items"] > 0]
    style_items = sum(c["items"] for c in styles)
    out = []
    char_samples = 0
    if chars:
        per_char = max(c["items"] for c in chars)
        if styles:
            room = style_items * (1 - style_share) / (style_share * len(chars))
            per_char = max(per_char, min(room, per_char * MIXED_CHAR_INFLATE_MAX))
        for c in chars:
            r = max(1, round(per_char / c["items"]))
            char_samples += r * c["items"]
            out.append({**c, "num_repeats": r})
    if styles:
        if chars:
            wanted = char_samples * style_share / (1 - style_share)
            r = max(1, round(wanted / style_items))
        else:
            r = 1
        out += [{**c, "num_repeats": r} for c in styles]
    return out


def krea2_recipe(kind: str, n_items: int, concepts: list[dict] | None = None,
                 batch_size: int = 1) -> dict:
    """Resolved Krea 2 recipe: rank, schedule and the numbers the UI shows.

    `concepts` (mixed only): [{"name", "items", "style": bool}, ...], one per
    dataset subfolder. `n_items` is the whole dataset, generated images included.
    """
    if kind not in LORA_KINDS:
        raise ValueError(f"tipo de LoRA desconhecido: {kind!r}")
    n = max(1, int(n_items))
    recipe: dict = {"kind": kind, "items": n}
    if kind == "character":
        dim = 16 if n <= CHARACTER_SMALL_SET else 32
        target = character_target_steps(n)
        batch_size = 1
        recipe.update(_single_subset_schedule(n, target, batch_size, cap=CHARACTER_STEP_CAP))
    elif kind == "style":
        dim = 64 if n > STYLE_LARGE_SET else 32
        target = style_target_steps(n)
        batch_size = 1
        recipe.update(_single_subset_schedule(n, target, batch_size))
    else:
        if not concepts:
            raise ValueError("o modo misto precisa de subpastas (uma por personagem/estilo)")
        subsets = mixed_repeats(concepts)
        n = sum(c["items"] for c in subsets)
        recipe["items"] = n
        dim = 64 if n > MIXED_LARGE_SET else 32
        target = mixed_target_steps(n)
        samples = sum(c["items"] * c["num_repeats"] for c in subsets)
        spe = math.ceil(samples / max(1, batch_size))
        if spe * MIXED_MAX_EPOCHS < target:
            # a small mixed set would run hundreds of tiny epochs: scale every
            # folder by the same integer, which keeps the balance exact
            k = max(1, round(target / (spe * CHECKPOINTS * 2)))
            subsets = [{**c, "num_repeats": c["num_repeats"] * k} for c in subsets]
            samples *= k
            spe = math.ceil(samples / max(1, batch_size))
        epochs, save_every = _cut_epochs(spe, target)
        style_samples = sum(c["items"] * c["num_repeats"] for c in subsets if c.get("style"))
        recipe.update({
            "num_repeats": 1, "epochs": epochs, "save_every_n_epochs": save_every,
            "est_steps": spe * epochs, "subsets": subsets,
            "style_share": round(style_samples / samples, 3) if samples else 0.0,
            "characters": sum(1 for c in subsets if not c.get("style")),
        })
    recipe.update({
        "network_dim": dim, "network_alpha": dim, "target_steps": target,
        "batch_size": max(1, batch_size),
        "checkpoints": recipe["epochs"] // recipe["save_every_n_epochs"],
    })
    recipe["line"] = recipe_line(recipe)
    return recipe


def recipe_line(recipe: dict) -> str:
    bits = [f"Receita: {KIND_LABELS[recipe['kind']]}", f"{recipe['items']} imgs"]
    if recipe["kind"] == "mixed":
        bits.append(f"{recipe['characters']} personagens + estilo "
                    f"{round(100 * recipe['style_share'])}%")
    bits.append(f"dim {recipe['network_dim']}")
    steps = f"~{recipe['est_steps']} steps"
    if recipe.get("batch_size", 1) > 1:
        steps += f" (batch {recipe['batch_size']})"
    bits += [steps, f"{recipe['checkpoints']} checkpoints"]
    return " · ".join(bits)


def recipe_schedule(recipe: dict) -> dict:
    return {k: recipe[k] for k in ("num_repeats", "epochs", "save_every_n_epochs")}
