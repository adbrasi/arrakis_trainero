#!/usr/bin/env python3
"""Arrakis Trainero — web server (stdlib only, arrakis_start pattern).

Single-port HTTP: static UI + JSON API, polling instead of websockets
(cloud pods proxy exactly one port). Run: python server.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from trainero import dataset as ds
from trainero import jobs
from trainero import atlas
from trainero import style_rush as sr
from trainero import project as pj
from trainero.jobs import JobFailed
from trainero import expand as ex
from trainero.captioner import (clear_captions, concept_caption_plan,
                                generate_captions)
from trainero.config import (IMAGE_EXTS, VIDEO_EXTS, WEB_PORT, ensure_dirs,
                             gpu_info, hf_token, load_state, save_state,
                             update_state)
from trainero.engines import is_installed
from trainero.presets import (CAPTION_PROFILES, KIND_LABELS, LORA_KINDS, MODEL_ORDER,
                              MODELS, public_presets,
                              recipe_schedule, style_rush_models, suggest_schedule)
from trainero.training import (dataset_recipe, project_dir, resolve_kind, run_training,
                               slugify)

WEB_DIR = Path(__file__).resolve().parent / "web"

# A job reads the dataset from the first phase to the last; anything that writes
# to it meanwhile changes the run under its feet. jobs.start() is the mutex for
# job-vs-job, and these two cover the writes that are plain HTTP requests:
# uploads/clears wait for the job slot, and a train or a clear waits for the
# uploads (a clear racing an in-flight upload would delete files mid-write).
_uploads = 0
_uploads_lock = threading.Lock()


class _UploadInFlight:
    def __enter__(self):
        global _uploads
        with _uploads_lock:
            _uploads += 1

    def __exit__(self, *_exc):
        global _uploads
        with _uploads_lock:
            _uploads -= 1
        return False


def uploads_in_flight() -> int:
    with _uploads_lock:
        return _uploads

# musubi writes samples as <output_name>_e{epoch:06d}_{idx:02d}_{ts}[_{seed}].png
# and falls back to a bare step counter when the run is step-based.
_SAMPLE_RE = re.compile(r"_(e?)(\d{6})_(\d{2})_")


def parse_sample_name(name: str) -> tuple[int, int]:
    """(epoch, index) from a sample filename; (-1, -1) when it does not match."""
    # the LAST match, not the first: a project named "makima_202601_01_v2" puts a
    # digit run in the slug that would otherwise be read as the epoch
    matches = list(_SAMPLE_RE.finditer(name))
    if not matches:
        return (-1, -1)
    m = matches[-1]
    epoch = int(m.group(2)) if m.group(1) == "e" else -1
    return (epoch, int(m.group(3)))


def list_samples(sample_dir: Path) -> list[dict]:
    """Samples newest first — the UI shows the freshest epoch at the top."""
    try:
        files = [p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    except OSError:
        return []
    # epoch leads: it is the real ordering when the trainer knows it. mtime only
    # breaks ties (step-based runs report epoch -1 for every file).
    files.sort(key=lambda p: (parse_sample_name(p.name)[0], p.stat().st_mtime, p.name),
               reverse=True)
    out = []
    for p in files:
        epoch, idx = parse_sample_name(p.name)
        out.append({"name": p.name, "epoch": epoch, "idx": idx})
    return out


#: how many thumbnails the contact sheet shows before collapsing into "+N"
THUMB_LIMIT = 24
THUMB_EDGE = 220


def dataset_thumbs(directory: Path, limit: int = THUMB_LIMIT) -> tuple[list[str], int]:
    """The first `limit` image names in a dataset, plus how many there are.

    Images inside concept folders (the Krea 2 mixed kind) come as
    `<concept>/<name>`, after the loose ones."""
    try:
        names = sorted(p.name for p in directory.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    except OSError:
        return [], 0
    for sub in ds.concept_dirs(directory):
        names += sorted(f"{sub.name}/{p.name}" for p in sub.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return names[:limit], len(names)


def safe_thumb_name(name: str) -> bool:
    """A basename, or one concept folder plus a basename. No traversal."""
    parts = name.split("/") if name else []
    if not 1 <= len(parts) <= 2 or "\x00" in name:
        return False
    return all(part and part == Path(part).name and part not in (".", "..")
               and not part.startswith(".") for part in parts)


def render_thumb(path: Path, edge: int = THUMB_EDGE) -> bytes:
    """A small square-ish JPEG. The browser would otherwise pull full-size
    originals — a 40-image dataset of 4K art is hundreds of MB per poll."""
    import io

    from PIL import Image

    with Image.open(path) as im:
        if im.mode not in ("RGB", "L"):
            im = im.convert("RGB")
        im.thumbnail((edge, edge), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=78)
    return buf.getvalue()


def safe_sample_name(name: str) -> bool:
    """A plain .png basename — no separators, no traversal, no NUL.

    A NUL byte survives Path().name and endswith() but makes open() raise
    ValueError, which is not an OSError — it would escape the handler.
    """
    return bool(name) and "\x00" not in name and name == Path(name).name \
        and name.lower().endswith(".png") and ".." not in name


def current_project() -> str:
    return load_state().get("project", "")


def current_meta() -> dict:
    project = current_project()
    return pj.load_meta(project_dir(project)) if project else {}


def migrate_global_trigger() -> None:
    """Move the one trigger the global state may still hold into its project.

    Ran once at startup. Leaving it in state.json is what made the trigger
    follow the session instead of the dataset; leaving it in *both* places
    would be a second channel, so it is removed from state as it moves.
    """
    state = load_state()
    trigger, project = state.get("trigger"), state.get("project")
    if trigger and project:
        pdir = project_dir(project)
        if pdir.is_dir() and not pj.load_meta(pdir).get("trigger"):
            pj.save_meta(pdir, name=project, trigger=trigger)
    if "trigger" in state:
        state.pop("trigger")
        save_state(state)


def dataset_dir(side: str = "pos") -> Path:
    pdir = project_dir(current_project() or "projeto")
    return pdir / {"neg": "dataset_neg", "convert": "dataset_convert",
                   "sbs": "dataset_sbs"}.get(side, "dataset")


def sample_dir() -> Path:
    return project_dir(current_project() or "projeto") / "output" / "sample"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, fmt, *args):  # quiet access log
        pass

    # -- helpers -----------------------------------------------------------
    def _json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, msg: str, code: int = 400) -> None:
        self._json({"error": msg}, code)

    def _body_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    # -- GET ---------------------------------------------------------------
    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/status":
            return self._status()
        if url.path == "/api/presets":
            return self._presets()
        if url.path == "/api/projects":
            current = current_project()
            return self._json({"projects": pj.list_projects(),
                               "current": slugify(current) if current else ""})
        if url.path == "/api/logs":
            job = jobs.current()
            return self._json({"log": job.log_tail() if job else ""})
        if url.path == "/api/samples":
            return self._json({"samples": list_samples(sample_dir())})
        if url.path == "/api/sample":
            q = parse_qs(url.query)
            return self._serve_sample(q.get("name", [""])[0], q.get("thumb", [""])[0] == "1")
        if url.path == "/api/dataset/thumbs":
            side = parse_qs(url.query).get("side", ["pos"])[0]
            names, total = dataset_thumbs(dataset_dir(side))
            return self._json({"names": names, "total": total})
        if url.path == "/api/dataset/thumb":
            q = parse_qs(url.query)
            return self._serve_thumb(q.get("side", ["pos"])[0], q.get("name", [""])[0])
        return super().do_GET()

    def _serve_thumb(self, side: str, name: str):
        if not safe_thumb_name(name):
            return self._error("nome inválido")
        path = dataset_dir(side) / name
        if path.suffix.lower() not in IMAGE_EXTS:
            return self._error("não é imagem")
        try:
            data = render_thumb(path)
        except (OSError, ValueError):
            return self._error("miniatura indisponível", 404)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=60")
        self.end_headers()
        self.wfile.write(data)

    def _serve_sample(self, name: str, thumb: bool = False):
        """The gallery asks for thumb=1: a 1024px sample PNG is 1-2 MB and the
        grid cell is 150px, so a run with 40 epochs would push ~60 MB per view."""
        if not safe_sample_name(name):
            return self._error("nome de sample inválido")
        path = sample_dir() / name
        try:
            data = render_thumb(path, edge=340) if thumb else path.read_bytes()
        except (OSError, ValueError):
            return self._error("sample não encontrado", 404)
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg" if thumb else "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(data)

    def _status(self):
        job = jobs.current()
        project = current_project()
        stats = ds.inspect(dataset_dir("pos")) if project else {}
        stats_neg = ds.inspect(dataset_dir("neg")) if project else {}
        meta = current_meta()
        payload = {
            "project": project,
            "dataset": stats,
            "dataset_neg": stats_neg,
            "job": job.snapshot() if job else None,
            "gpu": gpu_info(),
            "hf_token": bool(hf_token()),
            "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
            "atlas": bool(os.environ.get(atlas.API_KEY_ENV)),
            "trigger": meta.get("trigger", ""),
            "trigger_locked": bool(meta.get("origin")),
            "origin": (meta.get("origin") or {}).get("project", ""),
            "dataset_convert": ds.inspect(dataset_dir("convert")) if project else {},
            "dataset_sbs": ds.inspect(dataset_dir("sbs")) if project else {},
            "style_rush_models": style_rush_models(),
            "engines": {name: is_installed(name) for name in ("musubi", "musubi-ltx", "sd-scripts", "diffsynth", "captioner")},
        }
        if project and stats.get("items"):
            n = stats["items"]
            payload["schedules"] = {key: suggest_schedule(key, n) for key in MODEL_ORDER}
            # Style Rush trains on all three datasets, so its epochs come from
            # what the conversion and side-by-side steps are planned to add
            payload["default_convert_target"] = sr.default_convert_target(n)
            planned = n + sr.default_convert_target(n) + sr.sbs_count(n)
            payload["style_rush_schedules"] = {key: suggest_schedule(key, planned)
                                               for key in style_rush_models()}
        if project:
            payload.update(self._kind_status(meta, stats, payload["gpu"]))
            # Krea 2 trains on its recipe, not on suggest_schedule: the panel
            # has to show the numbers that will actually run
            if "krea2_schedule" in payload:
                payload.setdefault("schedules", {})["krea2"] = payload.pop("krea2_schedule")
        self._json(payload)

    def _kind_status(self, meta: dict, stats: dict, gpu: dict) -> dict:
        """What the Krea 2 recipe would do with this dataset right now."""
        style_folders = meta.get("style_folders") or []
        concepts = ds.concepts(dataset_dir("pos"), style_folders)
        choice = meta.get("lora_kind") or ""
        out = {
            "lora_kind": choice,
            "kind": resolve_kind(choice, stats.get("items", 0), len(concepts)),
            "character_class": meta.get("character_class", ""),
            "style_folders": style_folders,
            "concepts": concepts,
            "expand_refs": len(ex.reference_images(dataset_dir("pos"))),
            "expand_generated": len(ex.generated_images(dataset_dir("pos"))),
        }
        if stats.get("items") or concepts:
            vram_gb = (gpu.get("vram_mb") or 24576) / 1024
            try:
                recipe = dataset_recipe("krea2", dataset_dir("pos"), vram_gb, choice, style_folders)
            except ValueError as exc:
                out["recipe"] = {"error": str(exc)}
            else:
                out["recipe"] = recipe
                out["krea2_schedule"] = recipe_schedule(recipe)
        return out

    def _presets(self):
        self._json({
            "models": public_presets(),
            "order": MODEL_ORDER,
            "caption_profiles": CAPTION_PROFILES,
            "convert_models": [{"key": k, "label": v["label"], "price": v["price"]}
                               for k, v in sorted(atlas.CONVERT_MODELS.items(),
                                                  key=lambda kv: kv[1]["price"])],
            "default_convert_model": atlas.DEFAULT_CONVERT_MODEL,
            "lora_kinds": {k: KIND_LABELS[k] for k in LORA_KINDS},
            "expand": {"default_target": ex.DEFAULT_TARGET, "image_model": ex.IMAGE_MODEL,
                       "judge_model": ex.JUDGE_MODEL},
        })

    # -- POST --------------------------------------------------------------
    def do_POST(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/api/project":
                return self._set_project()
            if url.path == "/api/project/fork":
                return self._fork_project()
            if url.path == "/api/dataset/import":
                return self._import(query)
            if url.path == "/api/dataset/file":
                return self._upload_file(query)
            if url.path == "/api/dataset/clear":
                return self._clear_dataset(query)
            if url.path == "/api/captions":
                return self._captions()
            if url.path == "/api/expand":
                return self._expand()
            if url.path == "/api/train":
                return self._train()
            if url.path == "/api/cancel":
                job = jobs.current()
                if job and job.status == "running":
                    job.cancel()
                return self._json({"ok": True})
            if url.path == "/api/shutdown":
                return self._shutdown()
            return self._error("rota desconhecida", 404)
        except RuntimeError as exc:  # job slot busy
            return self._error(str(exc), 409)

    def _set_project(self):
        body = self._body_json()
        name = (body.get("name") or "").strip()
        if not name:
            return self._error("nome vazio")
        update_state(project=name)
        pdir = project_dir(name)
        (pdir / "dataset").mkdir(parents=True, exist_ok=True)
        fields = {"name": name}
        # only touch the trigger when the client actually sent one: the UI omits
        # it until it has read the stored value, so a fast typist cannot wipe it
        if "trigger" in body and not pj.trigger_locked(pdir):
            fields["trigger"] = (body.get("trigger") or "").strip()
        # same rule as the trigger: only what the client actually sent
        if "lora_kind" in body:
            kind = body.get("lora_kind") or ""
            if kind and kind not in LORA_KINDS:
                return self._error(f"tipo de LoRA inválido: {kind}")
            fields["lora_kind"] = kind
        if "character_class" in body:
            fields["character_class"] = (body.get("character_class") or "").strip()
        if "style_folders" in body:
            fields["style_folders"] = [str(n) for n in (body.get("style_folders") or [])
                                       if isinstance(n, str)]
        pj.save_meta(pdir, **fields)
        self._json({"ok": True, "slug": slugify(name),
                    "trigger": pj.load_meta(pdir).get("trigger", "")})

    def _fork_project(self):
        """Fill the current (empty) project with another project's dataset."""
        project = self._require_project()
        if not project:
            return
        if not self._require_idle():
            return
        source = (self._body_json().get("source") or "").strip()
        if not source:
            return self._error("escolha o projeto de origem")
        try:
            copied = pj.fork_dataset(project_dir(source), project_dir(project))
        except pj.ForkError as exc:
            return self._error(str(exc), 409)
        except OSError as exc:
            return self._error(f"cópia falhou: {exc}", 500)
        self._json({"ok": True, "copied": copied,
                    "stats": ds.inspect(dataset_dir("pos"))})

    def _shutdown(self):
        """Stop the server from the UI. Without this the only way out is finding
        the pid on the pod, and a leftover process makes the next bootstrap fail
        with 'Address already in use'."""
        job = jobs.current()
        if job and job.status == "running" and not self._body_json().get("force"):
            return self._error("há um job rodando — cancele antes ou confirme para encerrar", 409)
        if job and job.status == "running":
            job.cancel()
        self._json({"ok": True})
        # shutdown() blocks until serve_forever returns, so it can never run on
        # the thread that is currently serving this request
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def _require_project(self) -> str | None:
        project = current_project()
        if not project:
            self._error("defina o nome do projeto primeiro")
            return None
        return project

    def _require_idle(self) -> bool:
        """Refuse to touch the dataset while a job is reading it."""
        job = jobs.current()
        if job and job.status == "running":
            self._error(f"{job.title} está rodando — cancele antes de mexer no dataset", 409)
            return False
        return True

    def _import(self, query):
        project = self._require_project()
        if not project:
            return
        source = (self._body_json().get("source") or "").strip()
        side = query.get("side", "pos")
        target = dataset_dir(side)
        pdir = project_dir(project)
        keep = side == "pos" and current_meta().get("lora_kind") == "mixed"
        job = jobs.start("import", f"Importando dataset ({side})", pdir / "logs" / "import.log",
                         lambda j: ds.import_source(source, target, j, keep_concepts=keep))
        self._json({"ok": True, "job": job.kind}, 202)

    def _upload_file(self, query):
        project = self._require_project()
        if not project:
            return
        if not self._require_idle():
            return
        name = Path(query.get("name", "")).name  # basename only — no traversal
        if not name:
            return self._error("nome do arquivo ausente")
        side = query.get("side", "pos")
        target_root = dataset_dir(side)
        sub = query.get("dir", "")
        if sub == "control":
            target_root = target_root / "control"
        target_root.mkdir(parents=True, exist_ok=True)
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._error("corpo vazio")
        dest = target_root / name
        # staged next to the destination: the trainer and inspect() glob the
        # dataset dir by media extension, so a half-received file must never
        # carry a media name — a dropped connection would leave a truncated
        # image that trains without a single error
        tmp = target_root / f".{name}.uploading"
        with _UploadInFlight():
            try:
                with open(tmp, "wb") as f:
                    remaining = length
                    while remaining > 0:
                        chunk = self.rfile.read(min(1 << 20, remaining))
                        if not chunk:
                            break
                        f.write(chunk)
                        remaining -= len(chunk)
                if remaining > 0:
                    return self._error(f"upload de {name} truncado "
                                       f"(faltaram {remaining} bytes) — envie de novo")
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
            ext = ds.archive_ext(name)
            if ext:
                import uuid

                # unique per request: parallel uploads of two zips must not share staging
                staging = target_root.parent / f"_upload_staging_{uuid.uuid4().hex}"
                try:
                    sync = jobs.SyncJob()
                    ds.extract_archive(dest, staging / "src", sync)
                    ds.normalize_into(staging, target_root, sync, keep_concepts=(
                        side == "pos" and sub != "control"
                        and current_meta().get("lora_kind") == "mixed"))
                except (JobFailed, OSError) as exc:
                    return self._error(f"extração de {name} falhou: {exc}")
                finally:
                    dest.unlink(missing_ok=True)
                    shutil.rmtree(staging, ignore_errors=True)
        self._json({"ok": True, "stats": ds.inspect(dataset_dir(side))})

    def _clear_dataset(self, query):
        project = self._require_project()
        if not project:
            return
        if not self._require_idle():
            return
        pending = uploads_in_flight()
        if pending:
            return self._error(f"{pending} upload(s) ainda em andamento — "
                               f"espere terminar antes de limpar", 409)
        side = query.get("side", "pos")
        pdir = project_dir(project)
        ds.clear_dataset(pdir, side)
        if side == "pos":
            pj.clear_origin(pdir)
        self._json({"ok": True})

    def _captions(self):
        project = self._require_project()
        if not project:
            return
        body = self._body_json()
        profile = body.get("profile") or "default"
        side = body.get("side", "pos")
        redo = bool(body.get("redo"))
        media = "video" if ds.inspect(dataset_dir(side)).get("videos") else "image"
        pdir = project_dir(project)
        target = dataset_dir(side)
        meta = current_meta()
        if body.get("kind") == "mixed" and side == "pos":
            plan = concept_caption_plan(target, meta.get("style_folders") or [], redo)
            if not plan:
                return self._error("nenhuma subpasta precisa de caption")

            def run_mixed(j):
                for step in plan:
                    j.check_cancel()
                    j.log(f"— {step['name']}: perfil {step['profile']}, "
                          f"{', '.join(f'{k}={v}' for k, v in step['vars'].items())}")
                    if redo:
                        clear_captions(step["dir"], j)
                    generate_captions(step["dir"], "image", step["profile"], step["vars"],
                                      j, mode="lora")

            job = jobs.start("captions", "Gerando captions por subpasta",
                             pdir / "logs" / "captions.log", run_mixed)
            return self._json({"ok": True, "job": job.kind, "folders": len(plan)}, 202)

        prompt_vars = {}
        entry = next((e for e in CAPTION_PROFILES.get(media, []) if e["key"] == profile), {})
        # a UI manda var_name; quem chama a API direto só manda o trigger, e o
        # perfil já declara qual variável o recebe
        var = body.get("var_name") or entry.get("var")
        trigger = body.get("trigger") or meta.get("trigger")
        if var and trigger:
            prompt_vars[var] = trigger
        if "character_class" in entry.get("extra_vars", []):
            char_class = (body.get("character_class") or meta.get("character_class") or "").strip()
            if char_class:
                prompt_vars["character_class"] = char_class

        def run(j):
            # Deleting the .txt is not enough on its own: the tagger skips
            # whatever is in its processing log, so the clear has to happen
            # inside the job, right before the pass that rewrites them.
            if redo:
                clear_captions(target, j)
            generate_captions(target, media, profile, prompt_vars, j, mode="lora")

        job = jobs.start("captions", "Gerando captions com LLM",
                         pdir / "logs" / "captions.log", run)
        self._json({"ok": True, "job": job.kind}, 202)

    def _expand(self):
        """Few images of one character -> gen_*.png images, judged, into dataset/."""
        project = self._require_project()
        if not project:
            return
        if not os.environ.get("OPENROUTER_API_KEY"):
            return self._error("defina OPENROUTER_API_KEY no pod para gerar imagens")
        pending = uploads_in_flight()
        if pending:
            return self._error(f"{pending} upload(s) ainda em andamento — espere terminar", 409)
        body = self._body_json()
        try:
            target = int(body.get("n") or ex.DEFAULT_TARGET)
        except (TypeError, ValueError):
            return self._error("quantidade inválida")
        if not 1 <= target <= 200:
            return self._error("peça entre 1 e 200 imagens")
        target_dir = dataset_dir("pos")
        if not ex.reference_images(target_dir):
            return self._error("mande de 1 a 5 imagens do personagem primeiro")
        char_class = (body.get("character_class") or current_meta().get("character_class")
                      or "").strip()
        pdir = project_dir(project)
        job = jobs.start("expand", "Gerando imagens do personagem", pdir / "logs" / "expand.log",
                         lambda j: ex.expand_dataset(target_dir, j, target=target,
                                                     char_class=char_class))
        self._json({"ok": True, "job": job.kind}, 202)

    def _train(self):
        project = self._require_project()
        if not project:
            return
        body = self._body_json()
        model_key = body.get("model")
        if model_key not in MODELS:
            return self._error(f"modelo inválido: {model_key}")
        pending = uploads_in_flight()
        if pending:
            return self._error(f"{pending} upload(s) ainda em andamento — espere terminar", 409)
        params = {
            "project": project,
            "model": model_key,
            "mode": body.get("mode", "lora"),
            "trigger": (body.get("trigger") or current_meta().get("trigger") or "").strip(),
            "overrides": body.get("overrides") or {},
            "slider_targets": body.get("slider_targets") or [],
            "lora_kind": body.get("lora_kind") or current_meta().get("lora_kind") or "",
            "style_folders": current_meta().get("style_folders") or [],
        }
        pdir = project_dir(project)
        title = f"Treinando {MODELS[model_key]['label']}"
        job = jobs.start("train", title, pdir / "logs" / "train.log",
                         lambda j: run_training(j, params))
        self._json({"ok": True, "job": job.kind}, 202)


def main():
    ensure_dirs()
    migrate_global_trigger()
    port = WEB_PORT
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    # without this a handler thread can keep the process alive after shutdown,
    # and the port stays taken until someone hunts down the pid
    server.daemon_threads = True
    print(f"⚔ Arrakis Trainero em http://0.0.0.0:{port}")
    try:
        server.serve_forever()
        print("Desligado pela interface. Até logo.")
    except KeyboardInterrupt:
        job = jobs.current()
        if job and job.status == "running":
            job.cancel()
        print("\nAté logo.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
