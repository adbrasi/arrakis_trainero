"""Atlas Cloud image-edit client for the Style Rush conversion dataset.

One reference image + one instruction in, one restyled image out. Atlas
serves every model behind one async endpoint (submit, then poll the
prediction), but each model names its fields its own way and controls the
output frame its own way, so the differences live in CONVERT_MODELS and
nowhere else.

The frame is the part that matters for training. The restyled image becomes
the control of a pair whose target is the owner's image, so the two must show
the same picture at the same aspect ratio: a model that renders 4:3 from a
1.25 source either stretches the content or invents an edge, and the LoRA
then learns to squash or extend whatever it converts. `output_frame` says,
for a source size, the exact ratio the model will render; style_rush crops
the source to that ratio BEFORE sending it, so input, output and target all
share one frame and nothing is ever resized along one axis only.

HTTP is urllib on purpose: the server venv stays free of network dependencies.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.request

from .imagegen import AccountError, ImageGenError, RefusedError, RetriableError

API_BASE = "https://api.atlascloud.ai/api/v1/model"
API_KEY_ENV = "ATLASCLOUD_API_KEY"

# What the reference is downscaled to before upload. Every model here renders
# its cheapest tier at ~1 MP, so a bigger reference only inflates the upload
# (and, on the token-billed models, the bill).
REFERENCE_PIXELS = 1024 * 1024

# Ratio lists, as the schemas spell them (labels are sent verbatim).
_NANO_RATIOS = ["1:1", "3:2", "2:3", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9",
                "21:9", "4:1", "1:4"]
_GROK_RATIOS = ["1:1", "3:4", "4:3", "9:16", "16:9", "2:3", "3:2", "9:19.5",
                "19.5:9", "9:20", "20:9", "1:2", "2:1"]
_SEEDREAM_1K = ["1024*1024", "1152*864", "864*1152", "1424*800", "800*1424",
                "1248*832", "832*1248", "1568*672", "672*1568"]

# Every model the conversion can run on. `frame` is how the model is told the
# output shape:
#   free    any WIDTH<sep>HEIGHT, both multiples of `multiple`, sent as `size`
#   ratios  a fixed list of ratio labels, sent as `aspect_ratio`
#   sizes   a fixed list of WIDTH*HEIGHT presets, sent as `size`
# `price` is the catalog price per 1K image with one reference (USD), used for
# the estimate shown before the run; token-billed models settle a little off it.
CONVERT_MODELS: dict[str, dict] = {
    "openai/gpt-image-2.6-flare/edit": {
        "label": "GPT Image 2.6 Flare", "price": 0.008,
        "images_field": "images",
        "frame": {"kind": "free", "sep": "x", "multiple": 16,
                  "min_edge": 256, "max_edge": 3840},
        "extra": {"quality": "low", "moderation": "low", "output_format": "png"},
    },
    "google/nano-banana-2-lite/edit-developer": {
        "label": "Nano Banana 2 Lite (Developer)", "price": 0.014,
        "images_field": "images",
        "frame": {"kind": "ratios", "ratios": _NANO_RATIOS},
        "extra": {"resolution": "1k"},
    },
    "xai/grok-imagine-image-2.0-developer/edit": {
        "label": "Grok Imagine 2.0 (Developer)", "price": 0.014,
        "images_field": "image_urls",
        "frame": {"kind": "ratios", "ratios": _GROK_RATIOS},
        "extra": {"resolution": "1k", "quality": "low"},
    },
    "bytedance/seedream-v5.5/edit": {
        "label": "Seedream 5.5", "price": 0.024,  # 0.016 + 0.008 per input image
        "images_field": "reference_images",
        "frame": {"kind": "sizes", "sizes": _SEEDREAM_1K},
        "extra": {"output_format": "png"},
    },
    "google/nano-banana-2.1-developer/edit": {
        "label": "Nano Banana 2.1 (Developer)", "price": 0.018,
        "images_field": "reference_images",
        "frame": {"kind": "ratios", "ratios": _NANO_RATIOS},
        "extra": {"resolution": "1k"},
    },
    "google/nano-banana-3/edit": {
        "label": "Nano Banana 3", "price": 0.034,
        "images_field": "reference_images",
        "frame": {"kind": "ratios", "ratios": _NANO_RATIOS},
        "extra": {"resolution": "1k"},
    },
    "minimax/h3-image-developer/edit": {
        "label": "MiniMax H3-Image (Developer)", "price": 0.023,
        "images_field": "reference_images",
        # area floor is 655,360 px, so ~1 MP is inside it
        "frame": {"kind": "free", "sep": "*", "multiple": 32,
                  "min_edge": 480, "max_edge": 7712},
        "extra": {"output_format": "png"},
    },
}
# The owner's pick: cheapest per image at quality low ($0.008 vs $0.034 for
# Nano Banana 3), and its free-size frame renders the source ratio itself.
DEFAULT_CONVERT_MODEL = "openai/gpt-image-2.6-flare/edit"
FALLBACK_CONVERT_MODEL = "google/nano-banana-3/edit"

# Atlas fails a moderated prediction with this business code (docs/errors).
_MODERATION_CODE = 1039
_REFUSAL_MARKERS = ("safety", "moderation", "content_policy", "content policy",
                    "flagged", "sensitive", "nsfw", "prohibited")

POLL_INTERVAL = 2.0
# Atlas sits behind Cloudflare, which answers urllib's default "Python-urllib"
# agent with a 403 (error code 1010) before the request reaches the API.
USER_AGENT = "arrakis-trainero/1.0"


def model_spec(model_id: str) -> dict:
    try:
        return CONVERT_MODELS[model_id]
    except KeyError:
        raise ImageGenError(f"modelo de conversão desconhecido: {model_id}") from None


def _parse_ratio(label: str) -> float:
    sep = ":" if ":" in label else "*"
    w, h = (float(x) for x in label.split(sep))
    return w / h


def output_frame(model_id: str, width: int, height: int) -> tuple[float, dict]:
    """The aspect ratio the model will render for a source of this size, and
    the request fields that ask for it.

    Free-size models get the source's own ratio, snapped to their multiple at
    ~1 MP. Fixed-list models get the nearest entry, compared in log space so
    4:3 and 3:4 are equally far from 1:1.
    """
    frame = model_spec(model_id)["frame"]
    source = width / height
    if frame["kind"] == "free":
        m = frame["multiple"]
        # clamp to what the model accepts before snapping (1:3 .. 3:1 here)
        ratio = min(max(source, 1 / 3), 3)
        h = math.sqrt(REFERENCE_PIXELS / ratio)
        w_px = max(frame["min_edge"], min(frame["max_edge"], round(h * ratio / m) * m))
        h_px = max(frame["min_edge"], min(frame["max_edge"], round(h / m) * m))
        return w_px / h_px, {"size": f"{w_px}{frame['sep']}{h_px}"}
    if frame["kind"] == "ratios":
        label = min(frame["ratios"],
                    key=lambda r: abs(math.log(_parse_ratio(r)) - math.log(source)))
        return _parse_ratio(label), {"aspect_ratio": label}
    label = min(frame["sizes"],
                key=lambda s: abs(math.log(_parse_ratio(s)) - math.log(source)))
    return _parse_ratio(label), {"size": label}


def reference_data_url(image) -> str:
    """A PIL image as a PNG data URI, downscaled to ~REFERENCE_PIXELS."""
    from PIL import Image

    im = image
    if im.mode not in ("RGB", "RGBA", "L"):
        im = im.convert("RGB")
    pixels = im.size[0] * im.size[1]
    if pixels > REFERENCE_PIXELS:
        scale = math.sqrt(REFERENCE_PIXELS / pixels)
        im = im.resize((max(1, round(im.size[0] * scale)), max(1, round(im.size[1] * scale))),
                       Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_payload(model_id: str, prompt: str, data_url: str, frame_fields: dict) -> dict:
    spec = model_spec(model_id)
    payload = {"model": model_id, "prompt": prompt, spec["images_field"]: [data_url]}
    payload.update(spec.get("extra", {}))
    payload.update(frame_fields)
    return payload


def classify_http_error(status: int, text: str) -> ImageGenError:
    low = text.lower()
    if status in (400, 403, 422, 451) and any(m in low for m in _REFUSAL_MARKERS):
        return RefusedError(f"moderação recusou a imagem (HTTP {status})")
    # 401/402 answer every subsequent slot the same way and instantly, so
    # letting them look like per-slot failures burns through the whole plan in
    # seconds and leaves a half-built dataset that nothing downstream notices.
    if status in (401, 402):
        return AccountError("Atlas Cloud sem crédito ou com chave inválida "
                            f"(HTTP {status}): {text[:200]}")
    if status == 429 or status >= 500:
        return RetriableError(f"HTTP {status}: {text[:300]}")
    return ImageGenError(f"HTTP {status}: {text[:300]}")


def classify_failed_prediction(data: dict) -> ImageGenError:
    error = str(data.get("error") or "")
    code = data.get("error_code")
    if code == _MODERATION_CODE or any(m in error.lower() for m in _REFUSAL_MARKERS):
        return RefusedError(f"moderação recusou a imagem: {error[:200]}")
    return ImageGenError(f"a geração falhou (código {code}): {error[:300]}")


def api_key() -> str:
    key = os.environ.get(API_KEY_ENV)
    if not key:
        raise ImageGenError(f"defina {API_KEY_ENV} para gerar o dataset de conversão")
    return key


def _request(url: str, payload: dict | None, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json",
                 "User-Agent": USER_AGENT},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise classify_http_error(exc.code, exc.read().decode("utf-8", "replace")) from exc
    except urllib.error.URLError as exc:
        raise RetriableError(f"rede: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RetriableError("timeout na chamada da Atlas Cloud") from exc
    # business errors can also arrive inside a 200 envelope
    code = body.get("code")
    if isinstance(code, int) and code != 200:
        raise classify_http_error(code, json.dumps(body))
    return body.get("data") or {}


def _download(url: str, timeout: float) -> bytes:
    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RetriableError(f"download da imagem gerada falhou: {exc}") from exc


def generate(model_id: str, prompt: str, image, frame_fields: dict,
             timeout: float = 600.0) -> tuple[bytes, float]:
    """Restyle one PIL image. Returns the output image bytes and the estimated
    USD cost (the catalog price: Atlas does not report the settled amount)."""
    payload = build_payload(model_id, prompt, reference_data_url(image), frame_fields)
    data = _request(f"{API_BASE}/generateImage", payload, timeout=120)
    prediction = data.get("id")
    if not prediction:
        raise ImageGenError(f"resposta sem id de previsão: {json.dumps(data)[:300]}")

    deadline = time.monotonic() + timeout
    while True:
        status = str(data.get("status") or "").lower()
        if status in ("completed", "succeeded"):
            outputs = data.get("outputs") or []
            if not outputs:
                raise ImageGenError(f"previsão {prediction} terminou sem imagem")
            return _download(outputs[0], timeout=120), model_spec(model_id)["price"]
        if status == "failed":
            raise classify_failed_prediction(data)
        if time.monotonic() > deadline:
            # retrying would pay again for an image that may still arrive
            raise ImageGenError(f"previsão {prediction} não terminou em {timeout:.0f}s")
        time.sleep(POLL_INTERVAL)
        data = _request(f"{API_BASE}/prediction/{prediction}", None, timeout=60)


def generate_with_fallback(model_id: str, prompt: str, image, *,
                           fallback_model: str | None = FALLBACK_CONVERT_MODEL,
                           timeout: float = 600.0,
                           generate_fn=None) -> tuple[bytes, float, str]:
    """Run `generate` on `model_id` and automatically fall back to `fallback_model`
    when the primary model refuses or fails (never on AccountError).
    Returns `(image_bytes, cost_usd, used_model_id)`."""
    gen = generate_fn or generate
    _, fields = output_frame(model_id, *image.size)
    try:
        raw, cost = gen(model_id, prompt, image, fields, timeout=timeout)
        return raw, cost, model_id
    except AccountError:
        raise
    except (RefusedError, ImageGenError):
        if not fallback_model or fallback_model == model_id:
            raise
        _, fb_fields = output_frame(fallback_model, *image.size)
        raw, cost = gen(fallback_model, prompt, image, fb_fields, timeout=timeout)
        return raw, cost, fallback_model
