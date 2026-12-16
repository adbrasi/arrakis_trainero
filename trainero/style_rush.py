"""Style Rush: build the synthetic paired datasets from the owner's images.

The owner ships one dataset of images in the target style, captioned with the
trigger word; that is dataset 1 and it is trained as it is. This module builds
two more, both (control -> target) pairs whose target is always the owner's
own picture, so every pair teaches "some other style -> the owner's style":

  conversion    dataset_convert/  An Atlas Cloud edit model redraws each
                original in a far-away style (3D, another anime, papercraft,
                pixel art, photo...). The redrawn image is the control and the
                original the target, so the LoRA learns to turn ANY style into
                the trigger style while keeping content, colour and light.
  side-by-side  dataset_sbs/  [original A | converted B] -> [original A |
                original B]: the left half shows the style, the right half is
                what to convert. Built locally from the conversion pairs, no
                API cost. A mask covers the left half, which is identical in
                control and target and has nothing to teach.

Conversion costs API money per image. It stops when it has `target`
*successes*, not when it has tried that many times: a refusal costs an
attempt, never a pair. A dataset smaller than the target reuses its images,
always under a style that image has not had yet.

Framing is the part that decides whether the pairs teach style or distortion.
The edit models only render certain shapes; style_rush crops the original to
the exact shape the chosen model will render BEFORE sending it, and stores
that crop as the target. Input, output and target then share one frame, and
the output is only ever scaled uniformly, never stretched along one axis.
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import atlas, captioner
from .config import IMAGE_EXTS, REPO_DIR
from .jobs import Cancelled, JobFailed

# The conversion half never stops below this many pairs, even for a small
# dataset: fewer pairs than this teach the task poorly.
MIN_CONVERT_TARGET = 100
# Enough queue to absorb refusals, and a hard end for a dataset where every
# image is refused — otherwise the loop runs until the account is empty.
ATTEMPT_MULTIPLIER = 3
# Calls are slow and independent. The budget reservation in
# build_convert_dataset is what makes raising this safe.
CONVERT_WORKERS = int(os.environ.get("CONVERT_WORKERS", "8"))


def _trigger_with_style(trigger: str) -> str:
    trigger = trigger.strip()
    suffix = "" if trigger.lower().endswith("style") else " style"
    return f"{trigger}{suffix}"


def convert_caption(trigger: str) -> str:
    """The one instruction every conversion and side-by-side item is captioned
    with. Triggers are often already "<name> style"; that one is not doubled."""
    return f"convert the style of this image to the {_trigger_with_style(trigger)}"


def convert_caption_ref(trigger: str, ref: str = "<Picture 1>") -> str:
    """Conversion instruction for models that address reference images by tag
    (e.g. MiniMax-H3-Image `<Picture 1>`)."""
    return f"Convert the style of {ref} to the {_trigger_with_style(trigger)}."


def ref_style_caption(trigger: str, style_ref: str = "<Picture 1>",
                      content_ref: str = "<Picture 2>") -> str:
    """Two-reference Style Rush instruction (MiniMax-H3-Image dataset 3):
    `<Picture 1>` is an untouched example already in the target style, and
    `<Picture 2>` is the out-of-style image whose scene is converted."""
    styled = _trigger_with_style(trigger)
    return (f"Using {style_ref} as the style reference for the {styled}, "
            f"convert the style of {content_ref} to the {styled}.")


_DIRECTIONAL_CONVERT_TEMPLATES = (
    "Redraw {ref} completely in {styled}, preserving the exact composition, poses, "
    "objects, and framing while replacing all original rendering, geometry, shading, "
    "and textures with {styled}.",
    "Convert the style of {ref} to the {styled}, keeping the same layout, subjects, "
    "and camera angle while transforming all surfaces, proportions, and lighting into {styled}.",
    "Transform {ref} into {styled}. Keep every character, object, pose, and spatial "
    "arrangement from {ref}, and completely replace the original medium, line work, "
    "and surface rendering with {styled}.",
    "Restyle {ref} into {styled}, maintaining the original framing, subject placement, "
    "and expressions while redrawing the entire scene from scratch in {styled}.",
)


def _strip_leading_trigger(caption: str, trigger: str) -> str:
    s = caption.strip()
    for prefix in (_trigger_with_style(trigger), trigger.strip()):
        if prefix and s.lower().startswith(prefix.lower()):
            s = s[len(prefix):].lstrip(" ,.:;-")
            break
    return s.strip()


def convert_caption_directional(trigger: str, index: int = 0,
                                ref: str = "<Picture 1>") -> str:
    """Rich medium-length directional restyle prompt (4 natural variants) that
    explicitly names what to preserve and what to replace — works far better on
    MiniMax-H3-Image than a bare 9-word static phrase."""
    styled = _trigger_with_style(trigger)
    tmpl = _DIRECTIONAL_CONVERT_TEMPLATES[index % len(_DIRECTIONAL_CONVERT_TEMPLATES)]
    return tmpl.format(ref=ref, styled=styled)


def convert_caption_native_3part(trigger: str, scene_caption: str,
                                 ref: str = "<Picture 1>") -> str:
    """Zero-cost native MiniMax-H3-Image 3-part edit prompt (<Picture 1> +
    <Subject 1> + preservation clause + visual delta) built by reusing the
    scene description already captioned for Dataset 1 (`target`)."""
    styled = _trigger_with_style(trigger)
    body = _strip_leading_trigger(scene_caption, trigger)
    if not body:
        return convert_caption_directional(trigger, 0, ref=ref)
    body = body.rstrip(".")
    return (
        f"The scene in {ref} is <Subject 1>. The target image completely redraws "
        f"<Subject 1> in {styled}. <Subject 1> is partially preserved: its "
        f"composition, poses, object placement, and framing remain unchanged, while "
        f"its original rendering style, geometry, shading, and textures are completely "
        f"replaced with {styled}: {body}."
    )


def convert_caption_hybrid(trigger: str, index: int = 0,
                           scene_caption: str | None = None,
                           ref: str = "<Picture 1>") -> str:
    """Style Rush v3 Official convert captioner (50% directional / 50% native
    MiniMax-H3-Image 3-part). Even indices use the native 3-part structure when
    a Dataset 1 scene caption is available; odd indices use the directional
    templates so both short user prompts and expanded PE prompts work."""
    if scene_caption and scene_caption.strip() and (index % 2 == 0):
        return convert_caption_native_3part(trigger, scene_caption, ref=ref)
    return convert_caption_directional(trigger, index // 2, ref=ref)


PROMPTS_FILE = REPO_DIR / "data" / "style_prompts.txt"

# Keywords identifying the radical blocky / 3D-geometry / game-engine pool
# (Minecraft, Roblox, voxel, toy bricks, low poly, Blender viewport, retro 3D).
# `attempt_at` stratifies against this pool so at least 50% of every run
# undergoes a radical structural/depth/silhouette rebuild rather than a light
# surface redraw.
BLOCKY_STYLE_KEYWORDS = (
    "minecraft", "roblox", "voxel", "low poly", "low-poly", "blender",
    "brick", "playmobil", "duplo", "playstation 1", "nintendo 64",
    "vrml", "dreamcast", "budget cgi", "origami 3d", "cad industrial",
    "block world", "blocky",
)

# The instruction that wraps every style descriptor. It lives here, once,
# because it is the same constraint for all of them and dozens of copies in the
# prompts file would drift apart on the first edit.
#
# Two halves, and both matter. The first licenses a REAL structural style
# change — 3D depth, geometry, silhouette, anatomy, proportions — because a
# "style transfer" that only re-inks the lines teaches the LoRA nothing about
# how the owner's style builds a body or space. The second pins everything that
# is not style: the target of the pair is the untouched original, so a control
# with another background, another palette or a different light teaches the
# LoRA to change those too.
CONVERT_PROMPT_TEMPLATE = (
    "Redraw this image in a radically different art style: {style}.\n\n"
    "Change the art style for real, not like a filter. Completely rebuild the "
    "3D depth, form, silhouette, geometry and construction the way an artist "
    "or game engine of that style would build it: anatomy and body proportions, "
    "head-to-body ratio, face and eye construction, shape language, volume, "
    "line work, shading technique, materials and surface texture all follow "
    "the new style radically — never just re-ink or trace the original shapes. "
    "The characters must still be clearly the same characters.\n\n"
    "Keep everything else exactly as it is:\n"
    "- The same scene: the same characters, clothing, hair, accessories, objects "
    "and background elements, and any text printed on the picture (subtitles, "
    "credits, logos, signs) in the same place. Add nothing, remove nothing.\n"
    "- The same composition: same framing and camera angle, every element in "
    "the same place and at about the same size, the picture filling the whole "
    "canvas edge to edge. Do not crop, zoom, pad or extend it.\n"
    "- The same pose, action, expression and gaze direction for every character.\n"
    "- The same colours: every element keeps its own hue, darkness and "
    "saturation (a dark red stays dark red, a muted colour stays muted), and the "
    "picture keeps its overall palette and any colour tint or filter.\n"
    "- The same lighting, area by area: what lies in shadow stays in shadow and "
    "just as dark, a backlit or silhouetted figure stays that way, bright areas "
    "stay bright; same light direction, contrast, time of day, highlights and "
    "glows.\n"
    "- The same focus: what is blurred or out of focus stays blurred, what is "
    "sharp stays sharp.\n\n"
    "Draw no border or frame of your own."
)

# Fixed so a cancelled run resumes onto the same plan instead of paying the
# API again for a different selection.
PLAN_SEED = 1707

# Bumped whenever a change makes pairs built before it wrong to train on (the
# prompt, the framing). A conversion folder from another recipe is moved aside
# on the next run instead of being trained or topped up.
RECIPE = 4

# How far the returned image's ratio may drift from the frame that was asked
# for before the attempt counts as failed: rounding to the model's size grid
# stays well inside it, a model that ignored the frame does not.
RATIO_TOLERANCE = 0.02

MANIFEST_NAME = ".style_rush.json"
RETRIABLE_ATTEMPTS = 3  # per image, for 429/5xx — moderation is not retried here

# -- side-by-side --------------------------------------------------------------
SBS_SHARE = 0.5        # of the owner's image count
SBS_MAX = 50
# Two frames that wide side by side leave each half too small to learn from.
SBS_MAX_RATIO = 4.0
# The composite's height cap; trainers rescale to their pixel budget anyway.
SBS_MAX_HEIGHT = 1536
# Pixel budget of the side-by-side subset: about 1.5x the 1 MP of the others,
# so each half keeps ~0.8 MP instead of being squeezed to 0.5 MP.
SBS_RESOLUTION = [1248, 1248]


def default_convert_target(n_images: int) -> int:
    """Every image converted at least once, and never fewer than MIN pairs."""
    return max(MIN_CONVERT_TARGET, n_images)


def sbs_count(n_images: int) -> int:
    """Half the owner's images, at most SBS_MAX: 200 -> 50, 100 -> 50, 50 -> 25."""
    return min(SBS_MAX, int(n_images * SBS_SHARE))


def load_style_prompts(path: Path | None = None) -> list[str]:
    """The style prompts, one per line. Blank lines and '#' comments ignored.

    No minimum count and no truncation: the attempt queue cycles the list, so
    any number of prompts serves any target.
    """
    src = path or PROMPTS_FILE
    try:
        lines = src.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FileNotFoundError(f"style prompts file missing: {src}") from exc
    prompts = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    if not prompts:
        raise ValueError(f"{src} não tem nenhum prompt de estilo")
    return prompts


def plan_attempts(images: list[Path], prompts: list[str], target: int,
                  avoid: set[str] | None = None) -> list[dict]:
    """An ordered queue of (prompt, source) attempts, longer than the target.

    This returns the first `target * ATTEMPT_MULTIPLIER` entries, which is what
    a caller wants to inspect. The runner does NOT stop when this list ends: an
    entry whose source turns out to be refused is skipped for free and still
    eats a position, so a fixed-length queue gives up with credit to spare. The
    runner walks `attempt_at` instead and stops on the three conditions that
    are actually true: the target is met, the paid-attempt ceiling is reached,
    or every usable image has been refused.

    `avoid` holds file names a content filter has already objected to — the
    caption model refused them, or the image model did on an earlier run.
    Feeding those back in buys another refusal at full price.
    """
    if not images:
        raise ValueError("dataset base vazio — nada para converter")
    avoid = avoid or set()
    usable = [p for p in images if p.name not in avoid]
    if not usable:
        raise ValueError(
            f"todas as {len(images)} imagens do dataset já foram recusadas por "
            f"filtro de conteúdo — não há o que mandar para o modelo de conversão")

    order = attempt_order(usable)
    return [attempt_at(i, prompts, order)
            for i in range(target * ATTEMPT_MULTIPLIER)]


def attempt_order(usable: list[Path]) -> list[str]:
    """The deterministic image order every attempt index is resolved against."""
    order = sorted(str(p) for p in usable)
    random.Random(PLAN_SEED).shuffle(order)
    return order


# Style Rush v3 Official 5-category stratification (25/20/20/20/15):
# Covers every real-world source domain the owner converts from:
#   photo         (25%) — live-action, DSLR, 35mm, studio, street, documentary
#   other_anime   (20%) — other anime styles, manhwa/webtoon, 3D gacha anime, manga
#   3d_cgi        (20%) — UE5 PBR, Blender Cycles/viewports, AAA RPG, Pixar 3D, low-poly
#   cartoon_voxel (20%) — Western 2D cartoons, comic books, clay/toys, Minecraft/Roblox/voxel
#   traditional   (15%) — oil, watercolor, acrylic, ukiyo-e, linocut, stained glass, mosaic
STYLE_CATEGORY_WEIGHTS = {
    "photo": 0.25,
    "other_anime": 0.20,
    "3d_cgi": 0.20,
    "cartoon_voxel": 0.20,
    "traditional": 0.15,
}

# 20-slot deterministic stratification cycle -> exact 25/20/20/20/15 distribution
STYLE_CATEGORY_CYCLE = (
    "photo", "other_anime", "3d_cgi", "cartoon_voxel", "traditional",
    "photo", "other_anime", "3d_cgi", "cartoon_voxel", "photo",
    "other_anime", "3d_cgi", "cartoon_voxel", "traditional", "photo",
    "other_anime", "3d_cgi", "cartoon_voxel", "traditional", "photo",
)

_CATEGORY_KEYWORDS = {
    "photo": (
        "photorealistic", "photograph", "live-action", "dslr", "35mm",
        "documentary", "cosplay", "smartphone", "photojournalism",
        "period drama film", "independent cinema", "stage theater", "mirrorless", "photo:",
    ),
    "other_anime": (
        "anime", "manhwa", "webtoon", "manga", "ova cel", "shonen", "seinen",
        "shojo", "light-novel", "donghua", "jrpg", "visual-novel",
        "digital fantasy concept art", "digital gouache fantasy",
        "fighting-game character art", "storybook watercolor anime",
    ),
    "3d_cgi": (
        "unreal engine", "blender", "hollywood vfx", "aaa rpg", "animated feature film cgi",
        "zbrush", "low poly", "low-poly", "playstation 1", "nintendo 64",
        "budget cgi", "vrml", "dreamcast", "cad industrial", "resin statue",
        "wargaming diorama", "origami 3d",
    ),
    "cartoon_voxel": (
        "minecraft", "roblox", "voxel", "brick", "cartoon", "comic book",
        "ligne claire", "claymation", "funko", "plush", "pixel art", "playmobil",
        "duplo", "flash vector", "cutout", "doodle", "crayon", "ms paint",
        "caricature", "comix", "amigurumi", "needle-felted", "action figure",
        "wooden peg", "ceramic figurine", "papercraft",
    ),
    "traditional": (
        "oil painting", "ukiyo-e", "woodblock", "watercolor", "watercolour",
        "acrylic painting", "gouache editorial", "linocut", "chalk pastel",
        "colored-pencil", "coloured-pencil", "ink-and-wash", "stained glass",
        "mosaic", "cross-stitch", "cubist", "illuminated manuscript",
    ),
}


def classify_style_category(prompt: str) -> str:
    """Classify a conversion style descriptor into one of the 5 Style Rush v3 domains."""
    low = prompt.lower()
    # Order matters: check photo / other_anime / 3d_cgi / traditional / cartoon_voxel
    for cat in ("3d_cgi", "other_anime", "traditional", "photo", "cartoon_voxel"):
        if any(kw in low for kw in _CATEGORY_KEYWORDS[cat]):
            return cat
    return "cartoon_voxel"


def split_style_categories(prompts: list[str]) -> dict[str, list[str]]:
    """Group prompts into the 5 Style Rush v3 categories (non-empty buckets only)."""
    buckets: dict[str, list[str]] = {c: [] for c in STYLE_CATEGORY_WEIGHTS}
    for p in prompts:
        buckets[classify_style_category(p)].append(p)
    return {c: items for c, items in buckets.items() if items}


def is_blocky_prompt(prompt: str) -> bool:
    """True when the style descriptor belongs to the radical blocky / voxel /
    Roblox / low-poly / Blender-viewport / retro-3D geometry pool."""
    low = prompt.lower()
    return any(kw in low for kw in BLOCKY_STYLE_KEYWORDS)


def split_prompt_pools(prompts: list[str]) -> tuple[list[str], list[str]]:
    """Split prompts into (blocky_3d_pool, other_radical_pool)."""
    blocky = [p for p in prompts if is_blocky_prompt(p)]
    other = [p for p in prompts if not is_blocky_prompt(p)]
    return blocky, other


def _style_order(source: str, prompts: list[str]) -> list[str]:
    """This image's own deterministic shuffle of the styles.

    Seeded by the file name, so round r of the same image always lands on the
    r-th entry of the same permutation: an image reused across rounds gets a
    new style every time until the list runs out, and two images do not march
    through the styles in lockstep.
    """
    order = list(prompts)
    random.Random(f"{PLAN_SEED}:{Path(source).name}").shuffle(order)
    return order


def attempt_at(i: int, prompts: list[str], order: list[str]) -> dict:
    """The i-th attempt. Pure, unbounded, and the single definition of the
    pairing — the queue and the runner must not drift apart.

    The images are walked in rounds: attempts 0..n-1 take every image once,
    the next n take every image again, and so on. When the prompt list spans
    multiple Style Rush v3 categories (photo, other_anime, 3d_cgi, cartoon_voxel,
    traditional), positions follow the 20-slot 25/20/20/20/15 stratification
    cycle so every conversion dataset covers live-action photography, other
    animes, 3D/Blender renders, cartoons/voxels and traditional media evenly,
    while reused images still get a distinct style on every round.
    """
    pos = i % len(order)
    round_idx = i // len(order)
    source = order[pos]
    cats = split_style_categories(prompts)
    if len(cats) >= 3:
        wanted = STYLE_CATEGORY_CYCLE[(pos + round_idx * 7) % len(STYLE_CATEGORY_CYCLE)]
        if wanted not in cats:
            avail = sorted(cats)
            wanted = avail[(pos + round_idx) % len(avail)]
        pool = cats[wanted]
        style = _style_order(source, pool)[round_idx % len(pool)]
    else:
        style = _style_order(source, prompts)[round_idx % len(prompts)]
    return {"attempt": f"slot_{i:03d}",
            "style": style,
            "category": classify_style_category(style),
            "prompt": CONVERT_PROMPT_TEMPLATE.format(style=style),
            "source": source}


def base_images(base_dir: Path) -> list[Path]:
    """Images at the top level of the base dataset (control/ is not one of ours)."""
    if not base_dir.exists():
        return []
    return sorted(p for p in base_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def content_flagged(base_dir: Path, convert_dir: Path) -> set[str]:
    """File names a content filter has already objected to, from both sources.

    The caption phase records what the strict model refused; the conversion
    manifest records what the image model refused on an earlier run. Both are
    the same fact about the image, and both cost money to rediscover.
    """
    manifest = _load_manifest(convert_dir)
    flagged = captioner.flagged_names(base_dir)
    flagged |= set(manifest.get("refused_images", []))
    for entry in manifest.get("slots", {}).values():
        if entry.get("status") == "refused" and entry.get("source"):
            flagged.add(Path(entry["source"]).name)
    return flagged


def _slot_index(name: str) -> int:
    """The integer behind a `slot_007` name, or -1 when it is not one."""
    try:
        return int(name.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def _load_manifest(convert_dir: Path) -> dict:
    """The manifest, always with a usable "slots" mapping.

    A file that parses into anything without "slots" — `{}`, or a manifest
    from an older shape — must not kill the phase with a KeyError. Every
    caller assumes the key, so it is guaranteed here rather than at each use.
    """
    try:
        manifest = json.loads((convert_dir / MANIFEST_NAME).read_text())
    except (OSError, json.JSONDecodeError):
        manifest = {}
    if not isinstance(manifest, dict):
        manifest = {}
    if not isinstance(manifest.get("slots"), dict):
        manifest["slots"] = {}
    return manifest


def _save_manifest(convert_dir: Path, manifest: dict) -> None:
    (convert_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False))


def retire_other_recipe(convert_dir: Path, job) -> None:
    """Move a conversion folder built by another recipe out of the way.

    Its pairs were made with a prompt or a framing this version no longer
    trusts, and the trainers walk the whole directory, so leaving them in
    place would train them. Topping them up would mix the two recipes. They
    were paid for, so they are moved aside, never deleted.
    """
    if not convert_dir.exists():
        return
    manifest = _load_manifest(convert_dir)
    has_pairs = any(convert_dir.glob("slot_*.png"))
    if manifest.get("recipe") == RECIPE or not (has_pairs or manifest["slots"]):
        return
    dest = convert_dir.with_name(f"{convert_dir.name}.recipe{manifest.get('recipe', 1)}"
                                 f"-{time.strftime('%Y%m%d-%H%M%S')}")
    convert_dir.rename(dest)
    job.log(f"Os pares de conversão existentes são de uma receita anterior (prompt ou "
            f"enquadramento antigos) — movidos para {dest.name} e refeitos.")


def _generate_with_retries(generate, prompt: str, image, fields: dict):
    """Retry the same image on transient errors; let RefusedError through so the
    caller can move to a different image instead."""
    last: Exception | None = None
    for attempt in range(RETRIABLE_ATTEMPTS):
        try:
            return generate(prompt, image, fields)
        except atlas.RetriableError as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise last


def crop_to_ratio(image, ratio: float):
    """Centre-crop a PIL image to `ratio` (width / height). Uniform: nothing is
    resized, so nothing in the picture changes shape."""
    width, height = image.size
    if abs(width / height - ratio) < 1e-3:
        return image
    if width / height > ratio:  # too wide — trim the sides
        new_w, new_h = round(height * ratio), height
    else:                       # too tall — trim top and bottom
        new_w, new_h = width, round(width / ratio)
    left, top = (width - new_w) // 2, (height - new_h) // 2
    return image.crop((left, top, left + new_w, top + new_h))


def fit_output(data: bytes, size: tuple[int, int]):
    """The returned image at exactly the target's size.

    The target was cropped to the frame the model renders, so the two ratios
    agree up to the model's size grid and this is a uniform scale. A ratio
    further off than RATIO_TOLERANCE means the model ignored the frame: making
    it fit would mean stretching or cropping content the target still shows,
    which is the distortion this whole path exists to avoid — so it fails.
    """
    from PIL import Image

    with Image.open(io.BytesIO(data)) as out:
        out = out.convert("RGB")
        got, want = out.size[0] / out.size[1], size[0] / size[1]
        if abs(got / want - 1) > RATIO_TOLERANCE:
            raise atlas.ImageGenError(
                f"o modelo devolveu {out.size[0]}x{out.size[1]} (proporção {got:.3f}) "
                f"para um quadro de {want:.3f} — par descartado para não distorcer")
        if out.size != tuple(size):
            out = out.resize(size, Image.LANCZOS)
        return out


def match_colours(image, reference):
    """`image` with the colour distribution of `reference` (same size): the
    Monge-Kantorovich linear transfer of mean and RGB covariance.

    The model never keeps colours exactly — a dark red drifts lighter, a
    muted picture comes back saturated. One global linear map pulls the
    palette back while leaving the new style's line, shading and texture
    alone; what it cannot fix is a local change, which the prompt guards.
    """
    import numpy as np
    from PIL import Image

    a = np.asarray(image.convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
    b = np.asarray(reference.convert("RGB"), dtype=np.float64).reshape(-1, 3) / 255.0
    eps = 1e-6 * np.eye(3)
    ca, cb = np.cov(a, rowvar=False) + eps, np.cov(b, rowvar=False) + eps

    def sqrtm(m, inverse=False):
        w, v = np.linalg.eigh(m)
        w = np.clip(w, 1e-12, None) ** (-0.5 if inverse else 0.5)
        return (v * w) @ v.T

    ca_half = sqrtm(ca)
    ca_inv_half = sqrtm(ca, inverse=True)
    t = ca_inv_half @ sqrtm(ca_half @ cb @ ca_half) @ ca_inv_half
    out = (a - a.mean(0)) @ t + b.mean(0)
    out = np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out.reshape(image.size[1], image.size[0], 3), "RGB")


def build_convert_dataset(base_dir: Path, convert_dir: Path, trigger: str, job,
                          model: str = atlas.DEFAULT_CONVERT_MODEL,
                          generate=atlas.generate, workers: int = CONVERT_WORKERS,
                          target: int | None = None,
                          caption_fn=convert_caption) -> dict:
    """Produce `target` (control, target, caption) triples under convert_dir.

    control/<slot>.png  the restyled image, at exactly the target's size
    <slot>.png          the original, cropped to the frame the model renders
    <slot>.txt          the same caption for every pair

    The pair is named after the attempt that produced it, so the numbering has
    gaps wherever an attempt was refused. Nothing downstream cares: the
    trainers walk the directory.

    Pairs already recorded as ok in the manifest count toward the target, so a
    cancelled run resumes without paying for them again.
    """
    from PIL import Image

    images = base_images(base_dir)
    if not images:
        raise JobFailed("dataset base vazio — importe as imagens antes de treinar")
    spec = atlas.model_spec(model)
    if target is None:
        target = default_convert_target(len(images))

    retire_other_recipe(convert_dir, job)
    avoid = content_flagged(base_dir, convert_dir)
    if avoid:
        job.log(f"{len(avoid)} imagens fora da conversão por recusa de filtro de "
                f"conteúdo (o modelo recusaria de novo, cobrando a tentativa).")
    try:
        prompts = load_style_prompts()
        # validates the dataset; the runner walks attempt_at past its end
        plan_attempts(images, prompts, target, avoid=avoid)
    except (ValueError, FileNotFoundError) as exc:
        raise JobFailed(str(exc))
    order = attempt_order([p for p in images if p.name not in avoid])

    control_dir = convert_dir / "control"
    control_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(convert_dir)
    manifest["recipe"] = RECIPE
    caption = caption_fn(trigger)

    lock = threading.Lock()
    # Cap concurrent match_colours/PNG saves so high network worker counts do
    # not allocate dozens of float64 1080p arrays at once inside 8 GB VMs.
    post_sem = threading.Semaphore(4)
    totals = {"pairs": 0, "refused": 0, "failed": 0, "cost": 0.0}
    # Real API calls. Distinct from the queue length: an entry whose source is
    # already refused is skipped for free.
    attempted = 0
    ceiling = target * ATTEMPT_MULTIPLIER

    def done(name: str) -> bool:
        entry = manifest["slots"].get(name)
        t_path, c_path = convert_dir / f"{name}.png", control_dir / f"{name}.png"
        return bool(entry and entry.get("status") == "ok"
                    and t_path.exists() and t_path.stat().st_size > 0
                    and c_path.exists() and c_path.stat().st_size > 0)

    # Counted from the manifest: the runner walks past the end of the preview
    # queue whenever refusals make it, so pairs live at slot indices it never
    # reaches.
    totals["pairs"] = sum(1 for name in manifest["slots"] if done(name))
    start = max((_slot_index(name) for name in manifest["slots"]), default=-1) + 1
    # what is still to buy. Guarded by `lock` from here on.
    budget = target - totals["pairs"]

    # the caption carries the trigger word, so a run with a changed trigger has
    # to rewrite it even for pairs it will not regenerate
    for existing in convert_dir.glob("slot_*.png"):
        existing.with_suffix(".txt").write_text(caption, encoding="utf-8")

    if budget > 0:
        job.log(f"Gerando {budget} imagens de conversão com {spec['label']} "
                f"({workers} em paralelo) — ~${spec['price'] * budget:.2f}")
    else:
        job.log(f"Dataset de conversão já completo ({totals['pairs']} pares).")

    # Refusals live per image, not per attempt: with a target above the
    # dataset size the same picture is the source many times over, so without
    # this every worker pays to rediscover the same no.
    refused_now: set[str] = set(manifest.get("refused_images", []))

    def record(name: str, entry: dict, **deltas) -> None:
        """Persist one attempt's outcome. Written on every attempt: a cancelled
        run or a dead pod would otherwise lose the record of images paid."""
        with lock:
            for k, v in deltas.items():
                totals[k] += v
            manifest["slots"][name] = entry
            _save_manifest(convert_dir, manifest)

    order_names = {Path(s).name for s in order}

    def note_refused(source: str) -> None:
        with lock:
            refused_now.add(Path(source).name)
            manifest["refused_images"] = sorted(refused_now)
            _save_manifest(convert_dir, manifest)

    def claim() -> bool:
        """Take one slot of budget before spending money on it, so the N
        workers in flight when the last pair lands do not each buy one more."""
        nonlocal budget
        with lock:
            if budget <= 0:
                return False
            budget -= 1
            return True

    def release() -> None:
        """Give the budget back — this attempt produced no pair."""
        nonlocal budget
        with lock:
            budget += 1

    def spend() -> bool:
        """Count one real API call, or refuse it because the ceiling is reached.
        The ceiling is on money spent, not on queue positions."""
        nonlocal attempted
        with lock:
            if attempted >= ceiling:
                return False
            attempted += 1
            return True

    # ThreadPoolExecutor.map keeps dispatching after a task raises, so without
    # this a dead account is asked hundreds more times.
    account_dead: list[Exception] = []

    def call(prompt, image, fields):
        return generate(model, prompt, image, fields)

    def work(attempt: dict) -> None:
        if account_dead:
            return
        job.check_cancel()
        name, source = attempt["attempt"], attempt["source"]
        with lock:
            if Path(source).name in refused_now:
                return
        if not claim():
            return                      # the target is already met
        if not spend():
            release()                   # the paid-attempt ceiling is the real end
            return
        try:
            with Image.open(source) as im:
                im = im.convert("RGB")
            ratio, fields = atlas.output_frame(model, *im.size)
            pair_target = crop_to_ratio(im, ratio)
            png, cost = _generate_with_retries(call, attempt["prompt"], pair_target, fields)
        except atlas.AccountError as exc:
            release()
            with lock:            # not this attempt's problem — it ends the phase
                account_dead.append(exc)
            return
        except atlas.RefusedError as exc:
            release()
            note_refused(source)
            record(name, {"status": "refused", "style": attempt["style"],
                          "source": source, "error": str(exc)}, refused=1)
            return
        except Cancelled:
            release()
            raise
        except Exception as exc:
            # failed before the call was billed: one unreadable file (an .avif
            # this Pillow cannot open) costs its own attempt, never the phase
            release()
            record(name, {"status": "failed", "style": attempt["style"], "source": source,
                          "error": f"{type(exc).__name__}: {exc}"}, failed=1)
            job.log(f"⚠ {name}: {type(exc).__name__}: {exc}")
            return

        # billed from here on, so the cost is counted whatever happens next
        try:
            with post_sem:
                control = match_colours(fit_output(png, pair_target.size), pair_target)
                control.save(control_dir / f"{name}.png", format="PNG")
                pair_target.save(convert_dir / f"{name}.png", format="PNG")
                (convert_dir / f"{name}.txt").write_text(caption, encoding="utf-8")
        except Cancelled:
            release()
            raise
        except Exception as exc:
            release()               # paid, but there is no pair to show for it
            record(name, {"status": "failed", "style": attempt["style"], "source": source,
                          "paid": True, "cost": cost,
                          "error": f"{type(exc).__name__}: {exc}"},
                   failed=1, cost=cost)
            job.log(f"⚠ {name}: imagem paga mas não usada "
                    f"({type(exc).__name__}: {exc}) — ${cost:.4f} perdidos")
            return

        record(name, {"status": "ok", "style": attempt["style"], "source": source,
                      "model": model, "cost": cost}, pairs=1, cost=cost)

    def exhausted() -> str:
        """Empty while there is still work worth dispatching, else why not."""
        with lock:
            if budget <= 0:
                return "meta atingida"
            if attempted >= ceiling:
                return f"o teto de {ceiling} tentativas pagas foi atingido"
            # Only refusals of images still IN this run's order count: the set
            # loaded from the manifest is historical and content_flagged
            # already removed those images from `order`.
            if len(refused_now & order_names) >= len(order_names):
                return "todas as imagens utilizáveis foram recusadas"
        return ""

    if budget > 0:
        wave_size = max(1, workers) * 4
        index = start
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            while not exhausted() and not account_dead:
                wave = [attempt_at(i, prompts, order)
                        for i in range(index, index + wave_size)]
                index += wave_size
                list(pool.map(work, [a for a in wave if not done(a["attempt"])]))
        if account_dead:
            _save_manifest(convert_dir, manifest)
            raise JobFailed(
                f"{account_dead[0]} — {totals['pairs']} de {target} pares prontos. "
                f"Resolva e rode de novo: o que já foi pago não é refeito.")

    if totals["pairs"] == 0:
        raise JobFailed(
            "o dataset de conversão ficou vazio — todas as imagens foram recusadas ou "
            "falharam. Sem ele o LoRA não aprende a converter estilo.")

    if totals["pairs"] < target:
        usable = len(images) - len(refused_now)
        job.log(f"⚠ meta de {target} pares não atingida: {totals['pairs']} prontos depois de "
                f"{attempted} chamadas à API — {exhausted() or 'sem mais tentativas'}. "
                f"{len(refused_now)} das {len(images)} imagens foram recusadas por "
                f"moderação, restam {usable} utilizáveis.")

    job.log(f"✔ Dataset de conversão: {totals['pairs']} pares, "
            f"{totals['refused']} recusas, custo ~${totals['cost']:.2f}")
    return totals


# ---------------------------------------------------------------------------
# Side-by-side dataset
# ---------------------------------------------------------------------------


def converted_pairs(convert_dir: Path) -> list[dict]:
    """One finished conversion pair per source image, in slot order.

    Read from the manifest rather than the directory, because only the
    manifest says which original a pair came from — and the side-by-side
    halves must be two DIFFERENT pictures.
    """
    manifest = _load_manifest(convert_dir)
    seen: set[str] = set()
    out = []
    for name in sorted(manifest["slots"], key=_slot_index):
        entry = manifest["slots"][name]
        source = entry.get("source")
        if entry.get("status") != "ok" or not source or source in seen:
            continue
        target, control = convert_dir / f"{name}.png", convert_dir / "control" / f"{name}.png"
        if target.exists() and control.exists():
            seen.add(source)
            out.append({"slot": name, "target": target, "control": control})
    return out


def plan_sbs(pairs: list[dict], ratios: dict[str, float], count: int) -> list[tuple[dict, dict]]:
    """`count` (left, right) assignments, each pair of pictures used both ways.

    Partners are picked from a deterministic shuffle so neighbours in the
    dataset (often consecutive frames of one scene) do not always meet. A
    partner that would make the composite wider than SBS_MAX_RATIO is skipped.
    """
    pool = list(pairs)
    random.Random(PLAN_SEED).shuffle(pool)
    plan: list[tuple[dict, dict]] = []
    while len(pool) >= 2 and len(plan) < count:
        left = pool.pop(0)
        partner = next((p for p in pool
                        if ratios[left["slot"]] + ratios[p["slot"]] <= SBS_MAX_RATIO), None)
        if partner is None:
            continue
        pool.remove(partner)
        plan.append((left, partner))
        if len(plan) < count:
            plan.append((partner, left))
    return plan


def compose_sbs(left_target, right_target, right_control):
    """(target, control, mask) for one side-by-side item.

    Both halves are scaled uniformly to one shared height, so neither is
    squashed; the left half is the same original in target and control, and
    the mask (white = learn) leaves it out of the loss.
    """
    from PIL import Image

    height = min(left_target.size[1], right_target.size[1], SBS_MAX_HEIGHT)

    def scaled(image):
        width = max(1, round(image.size[0] * height / image.size[1]))
        return image if image.size == (width, height) else image.resize((width, height), Image.LANCZOS)

    left, right_t = scaled(left_target), scaled(right_target)
    right_c = right_control.resize(right_t.size, Image.LANCZOS)
    size = (left.size[0] + right_t.size[0], height)
    target, control = Image.new("RGB", size), Image.new("RGB", size)
    mask = Image.new("L", size, 0)
    target.paste(left, (0, 0))
    target.paste(right_t, (left.size[0], 0))
    control.paste(left, (0, 0))
    control.paste(right_c, (left.size[0], 0))
    mask.paste(255, (left.size[0], 0, size[0], height))
    return target, control, mask


def build_sbs_dataset(convert_dir: Path, sbs_dir: Path, n_images: int, trigger: str,
                      job) -> dict:
    """Write the side-by-side items under sbs_dir.

    <name>.png          [original A | original B]   the target
    control/<name>.png  [original A | converted B]  what the model is given
    mask/<name>.png     black over A, white over B  where the loss looks
    <name>.txt          convert_caption, the same instruction as the conversion pairs

    Local and deterministic, so it is rebuilt from scratch every run: that
    keeps it in step with the conversion pairs it is cut from.
    """
    from PIL import Image

    count = sbs_count(n_images)
    if sbs_dir.exists():
        shutil.rmtree(sbs_dir)
    pairs = converted_pairs(convert_dir)
    if count == 0 or len(pairs) < 2:
        job.log("Dataset lado a lado pulado: precisa de pelo menos duas imagens "
                "convertidas diferentes.")
        return {"pairs": 0}

    ratios = {}
    for p in pairs:
        with Image.open(p["target"]) as im:
            ratios[p["slot"]] = im.size[0] / im.size[1]
    plan = plan_sbs(pairs, ratios, count)

    for sub in ("control", "mask"):
        (sbs_dir / sub).mkdir(parents=True, exist_ok=True)
    caption = convert_caption(trigger)
    for i, (left, right) in enumerate(plan):
        job.check_cancel()
        with Image.open(left["target"]) as a, Image.open(right["target"]) as b, \
                Image.open(right["control"]) as bc:
            target, control, mask = compose_sbs(a.convert("RGB"), b.convert("RGB"),
                                                bc.convert("RGB"))
        name = f"sbs_{i:03d}"
        target.save(sbs_dir / f"{name}.png")
        control.save(sbs_dir / "control" / f"{name}.png")
        mask.save(sbs_dir / "mask" / f"{name}.png")
        (sbs_dir / f"{name}.txt").write_text(caption, encoding="utf-8")

    if len(plan) < count:
        job.log(f"⚠ lado a lado: {len(plan)} de {count} itens — não há pares de imagens "
                f"convertidas suficientes (ou estreitos o bastante) para mais.")
    job.log(f"✔ Dataset lado a lado: {len(plan)} itens")
    return {"pairs": len(plan)}


# ---------------------------------------------------------------------------
# Multi-reference style-transfer dataset (Dataset 3 for MiniMax-H3-Image etc.)
# ---------------------------------------------------------------------------

REF_STYLE_MAX = 80


def ref_style_count(n_images: int, max_items: int = REF_STYLE_MAX) -> int:
    """Half the owner's images, up to `max_items` (default 80)."""
    return min(max_items, int(n_images * SBS_SHARE))


def plan_ref_style(pairs: list[dict], count: int) -> list[tuple[dict, dict]]:
    """`count` (style_ref, content_pair) assignments of two DIFFERENT images.

    Unlike side-by-side concatenation, multi-reference models take each image
    in its own slot (`<Picture 1>`, `<Picture 2>`), so there is no aspect-ratio
    ceiling. Each matched pair is used both ways `(A, B)` and `(B, A)`.
    """
    pool = list(pairs)
    random.Random(PLAN_SEED).shuffle(pool)
    plan: list[tuple[dict, dict]] = []
    while len(pool) >= 2 and len(plan) < count:
        a = pool.pop(0)
        b = pool.pop(0)
        plan.append((a, b))
        if len(plan) < count:
            plan.append((b, a))
    return plan


def build_ref_style_dataset(convert_dir: Path, ref_dir: Path, n_images: int,
                            trigger: str, job, *,
                            count: int | None = None,
                            caption_fn=ref_style_caption) -> dict:
    """Write the 2-reference style-transfer items under `ref_dir`.

    <name>.png           original B    target (full resolution, unmasked)
    control1/<name>.png  original A    `<Picture 1>`: style reference in target style
    control2/<name>.png  converted B   `<Picture 2>`: out-of-style image to convert
    <name>.txt           `ref_style_caption(trigger)`

    Local and deterministic, rebuilt from `convert_dir` at zero API cost.
    """
    want = ref_style_count(n_images) if count is None else int(count)
    if ref_dir.exists():
        shutil.rmtree(ref_dir)
    pairs = converted_pairs(convert_dir)
    if want == 0 or len(pairs) < 2:
        job.log("Dataset de referência dupla pulado: precisa de pelo menos duas "
                "imagens convertidas diferentes.")
        return {"pairs": 0}

    plan = plan_ref_style(pairs, want)
    for sub in ("control1", "control2"):
        (ref_dir / sub).mkdir(parents=True, exist_ok=True)
    caption = caption_fn(trigger)
    for i, (style_ref, content) in enumerate(plan):
        job.check_cancel()
        name = f"ref_{i:03d}"
        shutil.copy2(content["target"], ref_dir / f"{name}.png")
        shutil.copy2(style_ref["target"], ref_dir / "control1" / f"{name}.png")
        shutil.copy2(content["control"], ref_dir / "control2" / f"{name}.png")
        (ref_dir / f"{name}.txt").write_text(caption, encoding="utf-8")

    if len(plan) < want:
        job.log(f"⚠ referência dupla: {len(plan)} de {want} itens — não há pares "
                f"convertidos suficientes para mais.")
    job.log(f"✔ Dataset de referência dupla (2 refs): {len(plan)} itens")
    return {"pairs": len(plan)}


# ---------------------------------------------------------------------------
# Style Rush v3 Official: 35% T2I / 35% convert / 15% ref_gen / 15% ref_gen_styled
# (~10 epochs at 1.0 MP on Fizgig) — balanced 5-category styles, chroma-key,
# multi-aspect-ratio paired crops, and hybrid native 3-part H3-Image captions
# ---------------------------------------------------------------------------

STYLE_RUSH_WEIGHTS = {
    "target": 0.35,
    "convert": 0.35,
    "ref_gen": 0.15,
    "ref_gen_styled": 0.15,
}
STYLE_RUSH_EPOCHS = 10
STYLE_RUSH_TRAIN_MP = 1.0
STYLE_RUSH_DEFAULT_TRAINER = "fizgig"

# Multi-aspect-ratio schedule applied across all 4 datasets (60% original,
# 20% 1:1 square, 12% 3:4 portrait, 8% 9:16 vertical) so models trained on
# 16:9 anime stills generalize cleanly to square and portrait frames.
DEFAULT_ASPECT_SCHEDULE: tuple[tuple[str, float | None, float], ...] = (
    ("original", None, 0.60),
    ("1:1", 1.0, 0.20),
    ("3:4", 3.0 / 4.0, 0.12),
    ("9:16", 9.0 / 16.0, 0.08),
)

# Varied extraction recipes for Dataset 3 (`ref_gen`):
#   character_sheet  (30%) — 1 ref: isolated character(s) on clean white background
#   char_and_env     (30%) — 2 refs: <Picture 1> character(s) + <Picture 2> empty environment
#   environment_only (20%) — 1 ref: clean empty environment/background without characters
#   prop_or_element  (20%) — 1 or 2 refs: isolated key object/prop (+ character if present)
REF_GEN_RECIPES = (
    "character_sheet",
    "character_sheet",
    "character_sheet",
    "char_and_env",
    "char_and_env",
    "char_and_env",
    "environment_only",
    "environment_only",
    "prop_or_element",
    "prop_or_element",
)

VLM_PRIMARY_MODEL = "anthropic/claude-haiku-5.5"
VLM_FALLBACK_MODEL = "meta/muse-spark-1.3-contributor"

# Chroma-key restyle augmentation for Dataset 2 (`convert`):
# 75% solid magenta (#FF00FF), 25% solid chroma green (#00FF00).
CHROMA_MAGENTA_SHARE = 0.75

_CHROMA_BG_PROMPT_TEMPLATE = (
    "Replace the ENTIRE background of this image with a completely uniform, flat, solid "
    "{colour_name} ({colour_hex}) chroma-key backdrop edge to edge — zero shadows, zero floor, "
    "zero gradients, zero props or scenery left in the background.\n\n"
    "Keep the foreground character(s) / main subject(s) 100% IDENTICAL to the original image: "
    "exact same art style, exact same line work, shading, colours, pose, expression, clothing, "
    "hair, framing, size and position in the canvas. Crisp, clean edges against the flat "
    "{colour_name} background."
)

_CHROMA_RESTYLE_PROMPT_TEMPLATE = (
    "Redraw ONLY the foreground character(s) / main subject(s) in a radically different art style: {style}.\n\n"
    "Change the subject's art style for real, not like a filter — rebuild anatomy, proportions, "
    "3D depth, silhouette, line work, shading and materials in the new style, while keeping the "
    "exact same character identity, pose, expression, clothing, framing, position and colours.\n\n"
    "CRITICAL BACKGROUND RULE: Keep the ENTIRE background as the EXACT same flat, uniform, solid "
    "{colour_name} ({colour_hex}) chroma-key backdrop edge to edge. Do NOT add a floor, ground, "
    "sky, shadows, scenery or lighting gradients to the background."
)

_REF_GEN_VLM_PROMPT = """You are preparing a reverse-reference training sample for an image generation model that uses `<Picture 1>`, `<Picture 2>` reference tags.

Look closely at the attached image. Requested recipe: `{recipe}`.
Target trigger phrase: `{trigger}`.

Recipe meanings:
- `character_sheet`: extract 1 reference (`<Picture 1>`) showing the main character(s) from the image isolated on a clean plain white studio background in a neutral front/three-quarter character-sheet pose, preserving exact face, hair, clothing and accessories in the same art style.
- `char_and_env`: extract 2 references: `<Picture 1>` = the main character(s) isolated on a clean plain white background (character sheet); `<Picture 2>` = the exact environment/setting from the image with ALL characters completely removed (empty background).
- `environment_only`: extract 1 reference (`<Picture 1>`) showing ONLY the environment/setting/architecture from the image with ALL characters completely removed.
- `prop_or_element`: extract 1 reference (`<Picture 1>`) showing one distinctive object, prop, vehicle, creature or architectural focal element from the image isolated on a clean plain white background (or 2 refs if pairing a distinctive prop `<Picture 1>` with the main character `<Picture 2>`).

Adaptation rule:
- If the image has NO characters (pure landscape/interior) and the requested recipe asks for a character, switch to `environment_only` or `prop_or_element` instead of inventing a character.
- If the image is a tight portrait with almost no visible background and the requested recipe asks for `environment_only`, switch to `character_sheet`.

Return ONLY valid JSON (no markdown fences, no commentary) with this exact schema:
{{
  "recipe": "character_sheet | char_and_env | environment_only | prop_or_element",
  "refs": [
    {{
      "role": "character | environment | prop",
      "extract_prompt": "Clear single-paragraph edit instruction telling an image editor how to extract ONLY this element from the attached image onto a clean white background (or remove all characters for environment), keeping exact design, clothing, colours and details."
    }}
  ],
  "scene_caption": "{trigger}, <detailed scene description written as a generation prompt that composes this exact target image using <Picture 1> (and <Picture 2> if 2 refs). Describe WHO/WHAT is in the scene, pose, action, framing, clothing, objects and setting. NEVER describe art style, rendering technique, line art, shading, colour palette or lighting mood — those belong exclusively to the trigger. Only mention a colour when it identifies a specific object (e.g. 'yellow hat').>"
}}

Strict rules:
- `refs` must have 1 or 2 items (never 0, never >2).
- `scene_caption` MUST start with `{trigger}, ` and MUST reference `<Picture 1>` (and `<Picture 2>` if there are 2 refs).
"""


def plan_ref_gen_recipes(images: list[Path], count: int) -> list[tuple[Path, str]]:
    """Deterministically select `count` unique images and assign varied `ref_gen` recipes."""
    pool = sorted(images, key=lambda p: p.name)
    random.Random(PLAN_SEED + 1).shuffle(pool)
    selected = pool[:min(count, len(pool))]
    return [(img, REF_GEN_RECIPES[i % len(REF_GEN_RECIPES)]) for i, img in enumerate(selected)]


def _to_rgb_on_white(im):
    """Flatten RGBA/LA/palette images with transparency onto a solid white canvas
    before converting to RGB so transparent backgrounds never turn black."""
    from PIL import Image

    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return im.convert("RGB")


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _validate_ref_gen_plan(plan: dict, trigger: str) -> dict:
    refs = plan.get("refs")
    if not isinstance(refs, list) or not (1 <= len(refs) <= 2):
        raise ValueError(f"refs inválido (esperado 1 ou 2): {refs!r}")
    clean_refs = []
    for r in refs:
        role = str(r.get("role") or "element").strip().lower()
        ep = str(r.get("extract_prompt") or "").strip()
        if not ep:
            raise ValueError("extract_prompt vazio")
        clean_refs.append({"role": role, "extract_prompt": ep})
    cap = str(plan.get("scene_caption") or "").strip()
    if not cap:
        raise ValueError("scene_caption vazia")
    if not cap.lower().startswith(trigger.lower()):
        cap = f"{trigger}, {cap}"
    for idx in range(1, len(clean_refs) + 1):
        tag = f"<Picture {idx}>"
        if tag not in cap:
            raise ValueError(f"scene_caption não referencia {tag}: {cap[:120]!r}")
    recipe = str(plan.get("recipe") or "character_sheet").strip().lower()
    return {"recipe": recipe, "refs": clean_refs, "scene_caption": cap}


def call_openrouter_ref_gen_vlm(image_path: Path, recipe: str, trigger: str, *,
                                primary_model: str = VLM_PRIMARY_MODEL,
                                fallback_model: str = VLM_FALLBACK_MODEL,
                                timeout: float = 120.0) -> dict:
    """Ask an OpenRouter VLM (throughput-sorted, minimal reasoning, no max_tokens)
    to plan the reverse-reference extraction and `<Picture i>` scene caption."""
    import base64
    import urllib.request
    from PIL import Image

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY não definida para planejar ref_gen")

    with Image.open(image_path) as im:
        im = im.convert("RGB")
        if max(im.size) > 1024:
            im.thumbnail((1024, 1024), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    prompt_text = _REF_GEN_VLM_PROMPT.format(recipe=recipe, trigger=trigger)

    last_err: Exception | None = None
    for model_id in (primary_model, fallback_model):
        if not model_id:
            continue
        payload = {
            "model": model_id,
            "provider": {"sort": "throughput"},
            "reasoning": {"effort": "minimal"},
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }],
        }
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "arrakis-trainero/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            raw_plan = json.loads(_strip_json_fences(content))
            validated = _validate_ref_gen_plan(raw_plan, trigger)
            validated["vlm_model"] = model_id
            return validated
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(f"VLM ref_gen falhou para {image_path.name}: {last_err}")


def build_ref_gen_dataset(source_dir: Path, out_dir: Path, trigger: str, job, *,
                          target_items: int = 100,
                          budget_usd: float = 1.50,
                          model: str = atlas.DEFAULT_CONVERT_MODEL,
                          fallback_model: str | None = atlas.FALLBACK_CONVERT_MODEL,
                          workers: int = CONVERT_WORKERS,
                          vlm_fn=None,
                          generate_fn=None) -> dict:
    """Dataset 3 (`ref_gen`): reverse reference-generation pipeline.

    From each original target image, extracts 1 or 2 references (character sheet,
    character + empty environment, environment only, or isolated prop) in the
    target style, and writes a scene caption referencing `<Picture 1>` / `<Picture 2>`.
    Resumable and strictly capped by `budget_usd`.
    """
    from PIL import Image

    vlm = vlm_fn or call_openrouter_ref_gen_vlm
    out_dir.mkdir(parents=True, exist_ok=True)
    plans_dir = out_dir / "_plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "control1").mkdir(parents=True, exist_ok=True)
    (out_dir / "control2").mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in source_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    assignments = plan_ref_gen_recipes(images, target_items)
    if not assignments:
        raise ValueError(f"nenhuma imagem encontrada em {source_dir}")

    price_est = atlas.model_spec(model)["price"]
    lock = threading.Lock()
    state = {"spent": 0.0, "budget_hit": False, "failed": 0, "fallbacks": 0}
    manifest_items: list[dict] = []

    def process_one(idx: int, img_path: Path, recipe: str):
        job.check_cancel()
        name = f"rg_{idx:03d}_{img_path.stem}"
        plan_file = plans_dir / f"{name}.json"

        # 1. Load or create VLM extraction plan (resumable)
        if plan_file.exists() and plan_file.stat().st_size > 0:
            plan = json.loads(plan_file.read_text(encoding="utf-8"))
        else:
            try:
                plan = vlm(img_path, recipe, trigger)
            except Exception as exc:
                with lock:
                    state["failed"] += 1
                job.log(f"⚠ ref_gen VLM {img_path.name}: {exc}")
                return
            plan_file.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")

        refs = plan["refs"]
        ctrl_paths: list[str] = []
        target_out = out_dir / f"{name}.png"
        txt_out = out_dir / f"{name}.txt"

        # 2. Generate each extracted reference (with budget lock + resume)
        for r_idx, ref_spec in enumerate(refs, 1):
            c_path = out_dir / f"control{r_idx}" / f"{name}.png"
            if c_path.exists() and c_path.stat().st_size > 0:
                ctrl_paths.append(f"control{r_idx}/{name}.png")
                continue
            with lock:
                if state["spent"] + price_est > budget_usd:
                    state["budget_hit"] = True
                    return
                state["spent"] += price_est  # reserve

            try:
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    raw, actual_cost, used_model = atlas.generate_with_fallback(
                        model, ref_spec["extract_prompt"], im_rgb,
                        fallback_model=fallback_model, generate_fn=generate_fn,
                    )
                with Image.open(io.BytesIO(raw)) as out_im:
                    _to_rgb_on_white(out_im).save(c_path)
                with lock:
                    state["spent"] += (actual_cost - price_est)
                    if used_model != model:
                        state["fallbacks"] += 1
                ctrl_paths.append(f"control{r_idx}/{name}.png")
            except atlas.AccountError:
                with lock:
                    state["spent"] -= price_est
                raise
            except Exception as exc:
                with lock:
                    state["spent"] -= price_est
                    state["failed"] += 1
                job.log(f"⚠ ref_gen img {name} ctrl{r_idx}: {exc}")
                return

        if len(ctrl_paths) != len(refs):
            return
        if not (target_out.exists() and target_out.stat().st_size > 0):
            with Image.open(img_path) as im:
                im.convert("RGB").save(target_out)
        txt_out.write_text(plan["scene_caption"], encoding="utf-8")

        with lock:
            manifest_items.append({
                "name": name,
                "source": img_path.name,
                "recipe": plan["recipe"],
                "target": f"{name}.png",
                "caption": plan["scene_caption"],
                "controls": ctrl_paths,
                "roles": [r["role"] for r in refs],
            })

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(process_one, i, p, rec) for i, (p, rec) in enumerate(assignments)]
        for fut in futs:
            fut.result()

    manifest_items.sort(key=lambda x: x["name"])
    (out_dir / "manifest.json").write_text(
        json.dumps({"trigger": trigger, "items": manifest_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    job.log(f"✔ Dataset 3 (ref_gen): {len(manifest_items)} itens | gasto ~${state['spent']:.2f} "
            f"| fallbacks={state['fallbacks']} | falhas={state['failed']}")
    return {
        "items": len(manifest_items),
        "spent_usd": round(state["spent"], 4),
        "budget_hit": state["budget_hit"],
        "fallbacks": state["fallbacks"],
        "failed": state["failed"],
    }


def build_ref_gen_styled_dataset(ref_gen_dir: Path, out_dir: Path, trigger: str, job, *,
                                 budget_usd: float = 1.50,
                                 model: str = atlas.DEFAULT_CONVERT_MODEL,
                                 fallback_model: str | None = atlas.FALLBACK_CONVERT_MODEL,
                                 prompts: list[str] | None = None,
                                 workers: int = CONVERT_WORKERS,
                                 generate_fn=None) -> dict:
    """Dataset 4 (`ref_gen_styled`): takes Dataset 3's extracted references and
    restyles each reference into a radically different art style (3D, voxel,
    photo, clay, cartoon...) while keeping the original target and `<Picture i>`
    caption — teaching the LoRA to produce the trigger style regardless of the
    input references' art style.
    """
    from PIL import Image

    manifest_path = ref_gen_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json não encontrado em {ref_gen_dir}")
    src_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    src_items = src_manifest.get("items") or []
    if not src_items:
        return {"items": 0, "spent_usd": 0.0, "budget_hit": False, "fallbacks": 0, "failed": 0}

    style_prompts = prompts or load_style_prompts()
    cat_pools = split_style_categories(style_prompts)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "control1").mkdir(parents=True, exist_ok=True)
    (out_dir / "control2").mkdir(parents=True, exist_ok=True)

    price_est = atlas.model_spec(model)["price"]
    lock = threading.Lock()
    post_sem = threading.Semaphore(4)
    state = {"spent": 0.0, "budget_hit": False, "failed": 0, "fallbacks": 0}
    out_items: list[dict] = []

    def pick_style(item_idx: int, ref_idx: int) -> str:
        # Style Rush v3 balanced 5-category stratification (25/20/20/20/15)
        k = item_idx * 2 + ref_idx
        if len(cat_pools) >= 3:
            wanted = STYLE_CATEGORY_CYCLE[k % len(STYLE_CATEGORY_CYCLE)]
            pool = cat_pools.get(wanted) or style_prompts
            return pool[(k // len(STYLE_CATEGORY_CYCLE) + item_idx) % len(pool)]
        return style_prompts[k % len(style_prompts)]

    def process_one(idx: int, item: dict):
        job.check_cancel()
        name = item["name"]
        src_ctrls = item["controls"]
        styled_ctrls: list[str] = []
        applied_styles: list[str] = []

        for r_idx, rel_ctrl in enumerate(src_ctrls, 1):
            src_c = ref_gen_dir / rel_ctrl
            dst_c = out_dir / rel_ctrl
            style_desc = pick_style(idx, r_idx - 1)
            applied_styles.append(style_desc)

            if dst_c.exists() and dst_c.stat().st_size > 0:
                styled_ctrls.append(rel_ctrl)
                continue
            with lock:
                if state["spent"] + price_est > budget_usd:
                    state["budget_hit"] = True
                    return
                state["spent"] += price_est

            prompt = CONVERT_PROMPT_TEMPLATE.format(style=style_desc)
            try:
                with Image.open(src_c) as ref_im:
                    ref_rgb = ref_im.convert("RGB")
                    raw, actual_cost, used_model = atlas.generate_with_fallback(
                        model, prompt, ref_rgb,
                        fallback_model=fallback_model, generate_fn=generate_fn,
                    )
                    with Image.open(io.BytesIO(raw)) as gen_im:
                        gen_rgb = _to_rgb_on_white(gen_im)
                        if gen_rgb.size != ref_rgb.size:
                            gen_rgb = gen_rgb.resize(ref_rgb.size, Image.LANCZOS)
                        with post_sem:
                            matched = match_colours(gen_rgb, ref_rgb)
                        matched.save(dst_c)
                with lock:
                    state["spent"] += (actual_cost - price_est)
                    if used_model != model:
                        state["fallbacks"] += 1
                styled_ctrls.append(rel_ctrl)
            except atlas.AccountError:
                with lock:
                    state["spent"] -= price_est
                raise
            except Exception as exc:
                with lock:
                    state["spent"] -= price_est
                    state["failed"] += 1
                job.log(f"⚠ ref_gen_styled {name} ctrl{r_idx}: {exc}")
                return

        if len(styled_ctrls) != len(src_ctrls):
            return
        dst_target = out_dir / item["target"]
        if not (dst_target.exists() and dst_target.stat().st_size > 0):
            shutil.copy2(ref_gen_dir / item["target"], dst_target)
        (out_dir / f"{name}.txt").write_text(item["caption"], encoding="utf-8")

        with lock:
            out_items.append({
                **item,
                "controls": styled_ctrls,
                "ref_styles": applied_styles,
            })

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(process_one, i, it) for i, it in enumerate(src_items)]
        for fut in futs:
            fut.result()

    out_items.sort(key=lambda x: x["name"])
    (out_dir / "manifest.json").write_text(
        json.dumps({"trigger": trigger, "items": out_items}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    job.log(f"✔ Dataset 4 (ref_gen_styled): {len(out_items)} itens | gasto ~${state['spent']:.2f} "
            f"| fallbacks={state['fallbacks']} | falhas={state['failed']}")
    return {
        "items": len(out_items),
        "spent_usd": round(state["spent"], 4),
        "budget_hit": state["budget_hit"],
        "fallbacks": state["fallbacks"],
        "failed": state["failed"],
    }


def build_chroma_convert_pairs(source_dir: Path, convert_dir: Path, trigger: str, job, *,
                               count: int = 16,
                               magenta_share: float = CHROMA_MAGENTA_SHARE,
                               budget_usd: float = 0.40,
                               model: str = atlas.DEFAULT_CONVERT_MODEL,
                               fallback_model: str | None = atlas.FALLBACK_CONVERT_MODEL,
                               prompts: list[str] | None = None,
                               caption_fn=convert_caption_ref,
                               workers: int = CONVERT_WORKERS,
                               generate_fn=None) -> dict:
    """Append `count` chroma-key conversion pairs (75% magenta #FF00FF, 25% green #00FF00)
    into `convert_dir` so the LoRA learns to preserve flat chroma-key backgrounds during
    restyle without hallucinating floors or scenery.

    Two edit calls per pair:
      1. Official target image -> replace background with flat solid magenta/green -> new target
      2. New chroma target -> restyle foreground into a radical different style keeping the
         exact same flat magenta/green background -> control
    """
    from PIL import Image

    images = sorted(p for p in source_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images or count <= 0:
        return {"pairs": 0, "magenta": 0, "green": 0, "spent_usd": 0.0, "fallbacks": 0, "failed": 0}

    rng = random.Random(PLAN_SEED + 77)
    pool = list(images)
    rng.shuffle(pool)
    chosen = pool[:min(count, len(pool))]

    n_magenta = round(len(chosen) * magenta_share)
    colours = [("bright magenta", "#FF00FF")] * n_magenta + [
        ("bright chroma-key green", "#00FF00")
    ] * (len(chosen) - n_magenta)

    style_prompts = prompts or load_style_prompts()
    cat_pools = split_style_categories(style_prompts)
    convert_dir.mkdir(parents=True, exist_ok=True)
    (convert_dir / "control").mkdir(parents=True, exist_ok=True)
    caption = caption_fn(trigger)
    price_est = atlas.model_spec(model)["price"]

    lock = threading.Lock()
    state = {"spent": 0.0, "budget_hit": False, "fallbacks": 0, "failed": 0,
             "pairs": 0, "magenta": 0, "green": 0}

    def pick_style(i: int) -> str:
        if len(cat_pools) >= 3:
            wanted = STYLE_CATEGORY_CYCLE[i % len(STYLE_CATEGORY_CYCLE)]
            pool = cat_pools.get(wanted) or style_prompts
            return pool[(i // len(STYLE_CATEGORY_CYCLE) + i) % len(pool)]
        return style_prompts[i % len(style_prompts)]

    def process_one(idx: int, img_path: Path, colour_name: str, colour_hex: str):
        job.check_cancel()
        name = f"chroma_{idx:03d}"
        tgt_out = convert_dir / f"{name}.png"
        ctrl_out = convert_dir / "control" / f"{name}.png"
        txt_out = convert_dir / f"{name}.txt"

        # Step 1: swap background of official art to solid magenta / green -> target
        if not (tgt_out.exists() and tgt_out.stat().st_size > 0):
            with lock:
                if state["spent"] + price_est > budget_usd:
                    state["budget_hit"] = True
                    return
                state["spent"] += price_est
            bg_prompt = _CHROMA_BG_PROMPT_TEMPLATE.format(
                colour_name=colour_name, colour_hex=colour_hex,
            )
            try:
                with Image.open(img_path) as im:
                    im_rgb = im.convert("RGB")
                    raw, cost, used = atlas.generate_with_fallback(
                        model, bg_prompt, im_rgb,
                        fallback_model=fallback_model, generate_fn=generate_fn,
                    )
                    with Image.open(io.BytesIO(raw)) as out_im:
                        out_rgb = _to_rgb_on_white(out_im)
                        if out_rgb.size != im_rgb.size:
                            out_rgb = out_rgb.resize(im_rgb.size, Image.LANCZOS)
                        out_rgb.save(tgt_out)
                with lock:
                    state["spent"] += (cost - price_est)
                    if used != model:
                        state["fallbacks"] += 1
            except atlas.AccountError:
                with lock:
                    state["spent"] -= price_est
                raise
            except Exception as exc:
                with lock:
                    state["spent"] -= price_est
                    state["failed"] += 1
                job.log(f"⚠ chroma bg {name}: {exc}")
                return

        # Step 2: restyle foreground keeping flat chroma background -> control
        if not (ctrl_out.exists() and ctrl_out.stat().st_size > 0):
            with lock:
                if state["spent"] + price_est > budget_usd:
                    state["budget_hit"] = True
                    return
                state["spent"] += price_est
            style_desc = pick_style(idx)
            restyle_prompt = _CHROMA_RESTYLE_PROMPT_TEMPLATE.format(
                style=style_desc, colour_name=colour_name, colour_hex=colour_hex,
            )
            try:
                with Image.open(tgt_out) as tgt_im:
                    tgt_rgb = tgt_im.convert("RGB")
                    raw, cost, used = atlas.generate_with_fallback(
                        model, restyle_prompt, tgt_rgb,
                        fallback_model=fallback_model, generate_fn=generate_fn,
                    )
                    with Image.open(io.BytesIO(raw)) as gen_im:
                        gen_rgb = _to_rgb_on_white(gen_im)
                        if gen_rgb.size != tgt_rgb.size:
                            gen_rgb = gen_rgb.resize(tgt_rgb.size, Image.LANCZOS)
                        gen_rgb.save(ctrl_out)
                with lock:
                    state["spent"] += (cost - price_est)
                    if used != model:
                        state["fallbacks"] += 1
            except atlas.AccountError:
                with lock:
                    state["spent"] -= price_est
                raise
            except Exception as exc:
                with lock:
                    state["spent"] -= price_est
                    state["failed"] += 1
                job.log(f"⚠ chroma restyle {name}: {exc}")
                return

        txt_out.write_text(caption, encoding="utf-8")
        with lock:
            state["pairs"] += 1
            if colour_hex == "#FF00FF":
                state["magenta"] += 1
            else:
                state["green"] += 1

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
        futs = [ex.submit(process_one, i, p, cname, chex)
                for i, (p, (cname, chex)) in enumerate(zip(chosen, colours))]
        for fut in futs:
            fut.result()

    job.log(f"✔ Chroma-key convert: {state['pairs']} pares "
            f"(magenta={state['magenta']}, verde={state['green']}) | gasto ~${state['spent']:.2f}")
    return {
        "pairs": state["pairs"],
        "magenta": state["magenta"],
        "green": state["green"],
        "spent_usd": round(state["spent"], 4),
        "budget_hit": state["budget_hit"],
        "fallbacks": state["fallbacks"],
        "failed": state["failed"],
    }


# ---------------------------------------------------------------------------
# Style Rush v3 Official: Multi-Aspect-Ratio Paired Cropping & Cost Estimator
# ---------------------------------------------------------------------------

def pick_aspect_ratio(name: str,
                      schedule: tuple[tuple[str, float | None, float], ...] = DEFAULT_ASPECT_SCHEDULE
                      ) -> tuple[str, float | None]:
    """Deterministically assign a target aspect ratio (`(label, ratio_or_None)`)
    from `schedule` using the item name so runs are reproducible."""
    r = random.Random(f"{PLAN_SEED}:aspect:{name}").random()
    acc = 0.0
    for label, ratio, share in schedule:
        acc += share
        if r < acc:
            return label, ratio
    return schedule[-1][0], schedule[-1][1]


def smart_crop_box(image, target_ratio: float) -> tuple[int, int, int, int]:
    """Compute a `(x0, y0, x1, y1)` crop box with aspect ratio `target_ratio`
    centered on the highest visual energy (edge/gradient) region so characters
    and focal subjects stay inside the frame without needing any VLM call."""
    import numpy as np

    w, h = image.size
    cur = w / max(1, h)
    if abs(cur - target_ratio) / max(cur, target_ratio) < 0.02:
        return (0, 0, w, h)

    if cur > target_ratio:
        crop_h = h
        crop_w = max(32, min(w, int(round(h * target_ratio))))
    else:
        crop_w = w
        crop_h = max(32, min(h, int(round(w / target_ratio))))

    # Downsampled luminance gradient energy map for fast subject-aware centering
    thumb_w = min(160, max(32, w // 8))
    thumb_h = min(160, max(32, h // 8))
    gray = np.asarray(image.convert("L").resize((thumb_w, thumb_h)), dtype=np.float32)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    energy = gx + gy
    # Slight mild center preference so edge borders/logos never hijack the crop
    yy, xx = np.mgrid[0:thumb_h, 0:thumb_w]
    cx_bias = 1.0 - 0.35 * (((xx / max(1, thumb_w - 1)) - 0.5) * 2.0) ** 2
    cy_bias = 1.0 - 0.35 * (((yy / max(1, thumb_h - 1)) - 0.5) * 2.0) ** 2
    weights = energy * cx_bias * cy_bias + 1e-4

    if crop_w < w:
        col_w = weights.sum(axis=0)
        cx_norm = float((col_w * np.arange(thumb_w)).sum() / col_w.sum()) / max(1, thumb_w - 1)
        x0 = int(round(cx_norm * w - crop_w / 2.0))
        x0 = max(0, min(w - crop_w, x0))
        return (x0, 0, x0 + crop_w, crop_h)
    else:
        row_w = weights.sum(axis=1)
        # Slightly prefer upper-middle (head/face region) on vertical -> horizontal crops
        cy_norm = float((row_w * np.arange(thumb_h)).sum() / row_w.sum()) / max(1, thumb_h - 1)
        y0 = int(round(cy_norm * h - crop_h / 2.0))
        y0 = max(0, min(h - crop_h, y0))
        return (0, y0, crop_w, y0 + crop_h)


def crop_pair_to_ratio(target_im, control_ims: list, target_ratio: float):
    """Apply the EXACT same subject-aware crop box computed on `target_im` to
    both `target_im` and every spatially-aligned control image in `control_ims`."""
    box = smart_crop_box(target_im, target_ratio)
    cropped_target = target_im.crop(box)
    cropped_ctrls = []
    for cim in control_ims:
        if cim.size == target_im.size:
            cropped_ctrls.append(cim.crop(box))
        else:
            sx = cim.width / target_im.width
            sy = cim.height / target_im.height
            cbox = (
                int(round(box[0] * sx)), int(round(box[1] * sy)),
                int(round(box[2] * sx)), int(round(box[3] * sy)),
            )
            cropped_ctrls.append(cim.crop(cbox))
    return cropped_target, cropped_ctrls


def apply_multi_aspect_crops(
    dataset_dir: Path,
    *,
    control_dir: Path | None = None,
    schedule: tuple[tuple[str, float | None, float], ...] = DEFAULT_ASPECT_SCHEDULE,
    crop_controls: bool = True,
) -> dict:
    """In-place deterministic multi-aspect-ratio cropping for any Style Rush
    dataset folder (`target`, `convert`, `ref_gen`, `ref_gen_styled`).

    - For `convert`: pass `control_dir = dataset_dir / "control"` with
      `crop_controls=True` so control and target stay 100% pixel-aligned.
    - For `target`: leave `control_dir=None`.
    - For `ref_gen` / `ref_gen_styled`: leave `crop_controls=False` (or
      `control_dir=None`) so the target canvas varies across 16:9 / 1:1 / 3:4 /
      9:16 while extracted reference sheets keep their natural proportions.
    """
    from PIL import Image

    counts: dict[str, int] = {label: 0 for label, _, _ in schedule}
    imgs = sorted(p for p in dataset_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    for img_path in imgs:
        label, ratio = pick_aspect_ratio(img_path.stem, schedule)
        counts[label] = counts.get(label, 0) + 1
        if ratio is None:
            continue
        with Image.open(img_path) as raw_tgt:
            tgt_rgb = _to_rgb_on_white(raw_tgt)
        ctrl_paths = []
        ctrl_ims = []
        if crop_controls and control_dir and control_dir.exists():
            cand = control_dir / img_path.name
            if not cand.exists():
                for ext in IMAGE_EXTS:
                    alt = control_dir / f"{img_path.stem}{ext}"
                    if alt.exists():
                        cand = alt
                        break
            if cand.exists():
                ctrl_paths.append(cand)
                with Image.open(cand) as raw_c:
                    ctrl_ims.append(_to_rgb_on_white(raw_c))
        cropped_tgt, cropped_ctrls = crop_pair_to_ratio(tgt_rgb, ctrl_ims, ratio)
        cropped_tgt.save(img_path)
        for cp, cim in zip(ctrl_paths, cropped_ctrls):
            cim.save(cp)
    return {"total": len(imgs), "by_aspect": counts}


def apply_hybrid_convert_captions(convert_dir: Path, target_dir: Path, trigger: str,
                                  *, ref: str = "<Picture 1>") -> dict:
    """Rewrite `convert_dir/*.txt` using Style Rush v3 hybrid captions (50%
    directional medium / 50% native MiniMax-H3-Image 3-part reusing Dataset 1
    target captions from `.style_rush.json` / `.photo_boost.json` sources).
    Zero API cost."""
    source_map: dict[str, Path] = {}
    for meta_name in (MANIFEST_NAME, ".photo_boost.json"):
        mp = convert_dir / meta_name
        if not mp.exists():
            continue
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries = data.get("slots", data) if isinstance(data, dict) else {}
        if isinstance(entries, dict):
            for k, v in entries.items():
                if isinstance(v, dict) and v.get("source"):
                    source_map[k] = Path(v["source"])

    imgs = sorted(p for p in convert_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    n_3part, n_dir = 0, 0
    for idx, img_path in enumerate(imgs):
        stem = img_path.stem
        scene_cap = None
        src_p = source_map.get(stem)
        if src_p is not None:
            for cand_txt in (src_p.with_suffix(".txt"), target_dir / f"{src_p.stem}.txt"):
                if cand_txt.exists():
                    scene_cap = cand_txt.read_text(encoding="utf-8").strip()
                    break
        cap = convert_caption_hybrid(trigger, idx, scene_caption=scene_cap, ref=ref)
        if "<Subject 1>" in cap:
            n_3part += 1
        else:
            n_dir += 1
        (convert_dir / f"{stem}.txt").write_text(cap + "\n", encoding="utf-8")
    return {"total": len(imgs), "native_3part": n_3part, "directional": n_dir}


def estimate_style_rush_cost(
    n_images: int,
    *,
    include_chroma: bool = True,
    convert_model: str = atlas.DEFAULT_CONVERT_MODEL,
    margin: float = 0.15,
) -> dict:
    """Official Style Rush v3 dataset-build cost estimate (Atlas Cloud image
    calls only; LLM caption/planning is near-zero or free with Anthropic BYOK).

    Sizing ratios scale cleanly with the owner's dataset size `n_images`:
      - D1 `target`:         `n_images` (0 image API calls)
      - D2 `convert`:        ~75% of `n_images` (min 80, max 200) + ~10% chroma
                             pairs (2 Flare calls per chroma pair)
      - D3 `ref_gen`:        ~50% of `n_images` (min 50, max 130; avg 1.25 refs/item)
      - D4 `ref_gen_styled`: mirrors D3 (~1.25 refs/item)
    """
    n = max(1, int(n_images))
    price = float(atlas.model_spec(convert_model)["price"])
    d2_std = min(200, max(80, int(round(n * 0.725))))
    d2_chroma = min(20, max(10, int(round(n * 0.075)))) if include_chroma else 0
    d3_items = min(130, max(50, int(round(n * 0.50))))
    d3_refs = int(round(d3_items * 1.25))
    d4_refs = d3_refs
    total_calls = d2_std + (d2_chroma * 2) + d3_refs + d4_refs
    est_usd = round(total_calls * price, 2)
    cap_usd = round(est_usd * (1.0 + margin), 2)
    return {
        "n_images": n,
        "convert_model": convert_model,
        "price_per_call_usd": price,
        "d1_target": n,
        "d2_convert_standard": d2_std,
        "d2_convert_chroma": d2_chroma,
        "d2_convert_total": d2_std + d2_chroma,
        "d3_ref_gen_items": d3_items,
        "d4_ref_gen_styled_items": d3_items,
        "total_image_api_calls": total_calls,
        "estimated_usd": est_usd,
        "recommended_budget_cap_usd": cap_usd,
        "multi_aspect_crops_usd": 0.0,
        "hybrid_captions_usd": 0.0,
    }
