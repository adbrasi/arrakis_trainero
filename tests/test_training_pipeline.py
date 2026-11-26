"""End-to-end wiring of run_training, the plain LoRA path (no GPU, no network).

The style-rush path has its own harness; this one exists because that coverage
gap let run_training ship referencing a `trigger` name it never bound — every
LoRA run died right after the Configuração phase, and no unit test noticed
because none of them ever called run_training.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class _FakeJob:
    def __init__(self):
        self.lines = []
        self.extra = {}
        self.phase = ""

    def log(self, msg):
        self.lines.append(msg)

    def check_cancel(self):
        pass

    def set_phases(self, names):
        self.phases = list(names)

    def start_phase(self, name):
        self.phase = name

    def end_phase(self, name, ok=True):
        pass


def _make_dataset(pdir: Path, n: int = 6) -> Path:
    base = pdir / "dataset"
    base.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    for i in range(n):
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(
            base / f"img_{i:03d}.png")
        (base / f"img_{i:03d}.txt").write_text("makima, a girl")
    return base


class TestRunTrainingLora(unittest.TestCase):
    def _run(self, td: Path, model_key: str, params_extra: dict | None = None):
        from trainero import training

        pdir = td / "projects" / "p"
        _make_dataset(pdir)
        uploaded = {}

        def fake_launch(mk, cfg, project_dir, job, toml_name="train.toml"):
            uploaded["cfg"] = cfg
            (Path(cfg["output_dir"]) / "p-000001.safetensors").write_bytes(b"ckpt")

        def fake_upload_run_files(repo_id, job, info, captions=None):
            uploaded["info"] = info

        class _Watcher:
            def __init__(self, *a, **kw):
                pass

            def start(self):
                pass

            def stop_and_sweep(self):
                pass

        job = _FakeJob()
        params = {"project": "p", "model": model_key, "mode": "lora",
                  "trigger": "anime loven", "overrides": {}}
        params.update(params_extra or {})

        with mock.patch.object(training, "PROJECTS_DIR", td / "projects"), \
             mock.patch.object(training, "ensure_engine"), \
             mock.patch.object(training, "ensure_models"), \
             mock.patch.object(training, "run_caches"), \
             mock.patch.object(training, "resolve", lambda mk, rel: Path("/models") / rel), \
             mock.patch.object(training, "supports_sampling", return_value=True), \
             mock.patch.object(training, "hf_username", return_value="dono"), \
             mock.patch.object(training, "create_repo", return_value="dono/p"), \
             mock.patch.object(training, "upload_run_files", fake_upload_run_files), \
             mock.patch.object(training, "UploadWatcher", _Watcher), \
             mock.patch.object(training, "comfy_converter", return_value=None), \
             mock.patch.object(training, "gpu_info",
                               return_value={"name": "T", "vram_mb": 32768}), \
             mock.patch.object(training, "launch_training", fake_launch):
            training.run_training(job, params)
        return pdir, job, uploaded

    def test_a_lora_run_reaches_the_end(self):
        """Guards the exact break: the HF-upload block referenced an unbound
        name, so every run with a token died after Configuração."""
        with tempfile.TemporaryDirectory() as td:
            pdir, job, uploaded = self._run(Path(td), "qwen-image")
            self.assertTrue(list((pdir / "output").glob("*.safetensors")))
            self.assertEqual(uploaded["info"]["trigger"], "anime loven")
            self.assertEqual(uploaded["info"]["mode"], "lora")

    def test_the_trigger_reaches_the_sample_prompt(self):
        """A sample rendered without the trigger does not exercise the LoRA, so
        the owner watches five epochs of images that cannot show progress."""
        with tempfile.TemporaryDirectory() as td:
            pdir, _, _ = self._run(Path(td), "qwen-image")
            prompt = (pdir / "sample_prompts.txt").read_text()
            self.assertTrue(prompt.startswith("anime loven, "), prompt[:60])

    def test_the_trigger_survives_an_api_call_that_omits_overrides(self):
        """The UI happens to copy the trigger into overrides too. Reading it
        from there made a direct API call sample without it — silently."""
        with tempfile.TemporaryDirectory() as td:
            pdir, _, _ = self._run(Path(td), "qwen-image",
                                   {"overrides": {"hf_upload": False}})
            self.assertIn("anime loven", (pdir / "sample_prompts.txt").read_text())

    def test_sd_scripts_path_also_completes(self):
        """Anima is the only sd-scripts model and skips the cache phases; its
        config goes through a different branch of write_dataset_toml."""
        with tempfile.TemporaryDirectory() as td:
            pdir, job, _ = self._run(Path(td), "anima")
            self.assertTrue(list((pdir / "output").glob("*.safetensors")))
            toml = (pdir / "dataset.toml").read_text()
            self.assertIn("[[datasets.subsets]]", toml)
            self.assertNotIn("Cache de latents", job.phases)

    def test_flux3_klein_trains_from_a_run_json(self):
        """FLUX 3 Klein trains on DiffSynth through our own loop: no
        dataset.toml, no cache phases, everything the trainer reads in one dict."""
        with tempfile.TemporaryDirectory() as td:
            pdir, job, uploaded = self._run(Path(td), "flux3-klein")
            cfg = uploaded["cfg"]
            self.assertTrue(list((pdir / "output").glob("*.safetensors")))
            self.assertFalse((pdir / "dataset.toml").exists())
            self.assertNotIn("Cache de latents", job.phases)
            self.assertEqual(cfg["subsets"][0]["dir"], str(pdir / "dataset"))
            self.assertIsNone(cfg["subsets"][0]["control_dir"])
            self.assertEqual((cfg["network_dim"], cfg["betas"]), (32, [0.9, 0.95]))
            self.assertEqual(len(cfg["samples"]), 1)  # no control subset, no edit sample
            self.assertTrue(cfg["samples"][0]["prompt"].startswith("anime loven, "))
            self.assertEqual(cfg["output_name"], "p")


if __name__ == "__main__":
    unittest.main()


class TestStyleRushOverrides(unittest.TestCase):
    """Estes overrides existem para o dono mexer neles pela UI; um deles não
    ligado ao pipeline é um campo que mente sobre o que vai acontecer."""

    def _source(self):
        from pathlib import Path as P
        return (P(__file__).resolve().parent.parent / "trainero" / "training.py").read_text()

    def test_the_convert_target_reaches_the_builder(self):
        src = self._source()
        self.assertIn('overrides.get("convert_target")', src)
        self.assertIn("target=convert_target", src)

    def test_the_default_target_comes_from_style_rush(self):
        self.assertIn("sr.default_convert_target(", self._source())

    def test_redo_captions_clears_before_the_caption_phase(self):
        src = self._source()
        self.assertIn('overrides.get("redo_captions")', src)
        self.assertIn("clear_captions(", src)

    def test_style_rush_captions_use_the_style_rush_cascade(self):
        """No Style Rush o primário tem de ser o Gemini: é a recusa dele que
        alimenta o content_flagged da fase paga."""
        self.assertIn('mode="style-rush"', self._source())


class TestRunStyleRush(unittest.TestCase):
    """The whole Style Rush job with the image API faked: captions present,
    conversion pairs bought from the fake, side-by-side cut from them, then
    the config each engine would train on."""

    def _run(self, td: Path, model_key: str, overrides: dict | None = None, refuse_first: bool = False):
        import io
        import threading

        from trainero import atlas
        from trainero import style_rush as sr
        from trainero import training

        pdir = td / "projects" / "p"
        _make_dataset(pdir)
        seen, uploaded = {"models": set()}, {}
        lock = threading.Lock()

        def fake_generate(model, prompt, image, fields):
            with lock:
                seen["models"].add(model)
                first = refuse_first and not seen.get("refused")
                seen["refused"] = seen.get("refused") or first
            if first:
                raise atlas.RefusedError("moderação recusou a imagem")
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            return buf.getvalue(), 0.01

        real_build = sr.build_convert_dataset

        def build(*a, **kw):
            return real_build(*a, generate=fake_generate, workers=2, **kw)

        def fake_launch(mk, cfg, project_dir, job, toml_name="train.toml"):
            uploaded["cfg"] = cfg
            (pdir / "output" / "p.safetensors").write_bytes(b"ckpt")

        job = _FakeJob()
        params = {"project": "p", "model": model_key, "mode": "style-rush",
                  "trigger": "arkstyle", "overrides": {"hf_upload": False, **(overrides or {})}}
        with mock.patch.object(training, "PROJECTS_DIR", td / "projects"), \
             mock.patch.object(training, "ensure_engine"), \
             mock.patch.object(training, "ensure_models"), \
             mock.patch.object(training, "run_caches"), \
             mock.patch.object(training, "resolve", lambda mk, rel: Path("/models") / rel), \
             mock.patch.object(training, "supports_sampling", return_value=True), \
             mock.patch.object(training, "gpu_info",
                               return_value={"name": "T", "vram_mb": 32768}), \
             mock.patch.object(training.sr, "build_convert_dataset", build), \
             mock.patch.object(training, "launch_training", fake_launch):
            training.run_style_rush_training(job, params)
        return pdir, job, uploaded.get("cfg"), seen

    def test_three_datasets_reach_the_diffsynth_run(self):
        from trainero.presets import suggest_schedule
        from trainero.style_rush import SBS_RESOLUTION, sbs_count

        with tempfile.TemporaryDirectory() as td:
            pdir, job, cfg, _ = self._run(Path(td), "flux3-klein")
            dirs = [s["dir"] for s in cfg["subsets"]]
            self.assertEqual(dirs, [str(pdir / n) for n in
                                    ("dataset", "dataset_convert", "dataset_sbs")])
            sbs = cfg["subsets"][2]
            self.assertEqual(sbs["mask_dir"], str(pdir / "dataset_sbs" / "mask"))
            self.assertEqual(sbs["resolution"], SBS_RESOLUTION)
            self.assertEqual(job.extra["sbs"]["pairs"], sbs_count(6))
            # epochs follow all three datasets, not the owner's images alone
            total = 6 + job.extra["style_rush"]["pairs"] + sbs_count(6)
            self.assertEqual(cfg["epochs"], suggest_schedule("flux3-klein", total)["epochs"])
            self.assertFalse(any("restaura" in p for p in job.phases))

    def test_the_conversion_preview_keeps_the_control_shape(self):
        with tempfile.TemporaryDirectory() as td:
            pdir, _, cfg, _ = self._run(Path(td), "flux3-klein")
            edit = cfg["samples"][1]
            self.assertTrue(edit["ctrl_img"].startswith(str(pdir / "dataset_convert" / "control")))
            self.assertIn("arkstyle", edit["prompt"])
            with Image.open(edit["ctrl_img"]) as im:
                w, h = im.size
            self.assertAlmostEqual(edit["width"] / edit["height"], w / h, delta=0.05)

    def test_musubi_trains_three_blocks_and_previews_the_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            pdir, _, _, _ = self._run(Path(td), "flux-klein")
            toml = (pdir / "dataset.toml").read_text()
            self.assertEqual(toml.count("[[datasets]]"), 3)
            self.assertIn(str(pdir / "dataset_sbs" / "control"), toml)
            lines = (pdir / "sample_prompts.txt").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn(f"--ci {pdir / 'dataset_convert' / 'control'}", lines[1])

    def test_a_refused_image_stays_in_the_style_dataset_only(self):
        from trainero import style_rush as sr

        with tempfile.TemporaryDirectory() as td:
            pdir, _, cfg, _ = self._run(Path(td), "flux3-klein", refuse_first=True)
            refused = sr._load_manifest(pdir / "dataset_convert")["refused_images"]
            self.assertEqual(len(refused), 1)
            self.assertTrue((pdir / "dataset" / refused[0]).exists())
            self.assertEqual(len(sr.base_images(pdir / "dataset")), 6)
            self.assertEqual(cfg["subsets"][0]["dir"], str(pdir / "dataset"))
            # the side-by-side items are cut from the finished conversion pairs only
            slots = sr._load_manifest(pdir / "dataset_convert")["slots"]
            sources = {Path(e["source"]).name for e in slots.values() if e.get("status") == "ok"}
            self.assertTrue(sources)
            self.assertNotIn(refused[0], sources)

    def test_the_chosen_conversion_model_is_the_one_called(self):
        with tempfile.TemporaryDirectory() as td:
            model = "google/nano-banana-2-lite/edit-developer"
            _, _, _, seen = self._run(Path(td), "flux3-klein", {"convert_model": model})
            self.assertEqual(seen["models"], {model})
