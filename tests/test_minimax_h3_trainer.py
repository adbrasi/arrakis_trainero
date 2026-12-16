"""The MiniMax-H3-Image path: the DiffSynth trainer's pure helpers, ComfyUI
LoRA naming, multi-reference subset loading, and the run JSON training.py writes."""

import ast
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trainero import style_rush as sr  # noqa: E402
from trainero.trainers import minimax_h3_diffsynth as t  # noqa: E402


class TestH3TrainerIsSelfContained(unittest.TestCase):
    def test_it_imports_nothing_from_trainero(self):
        tree = ast.parse(Path(t.__file__).read_text(encoding="utf-8"))
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        self.assertFalse([m for m in mods if m.startswith("trainero")], mods)


class TestH3FitSize(unittest.TestCase):
    def test_large_image_lands_on_budget_in_multiples_of_32(self):
        (rw, rh), box = t.fit_size(1920, 1080, 1024 * 1024)
        cw, ch = box[2] - box[0], box[3] - box[1]
        self.assertEqual((cw % 32, ch % 32), (0, 0))
        self.assertLessEqual(cw * ch, 1024 * 1024)
        self.assertGreater(cw * ch, 0.90 * 1024 * 1024)
        self.assertAlmostEqual(rw / rh, 16 / 9, places=2)


class TestH3ComfyKeys(unittest.TestCase):
    NAMES = [
        "blocks.0.attn.qkv_proj.lora_A.default.weight",
        "blocks.0.attn.qkv_proj.lora_B.default.weight",
        "blocks.0.attn.qkv_proj.lora_A.decfg.weight",
        "blocks.0.mlp.fc1.lora_A.default.weight",
        "blocks.0.mlp.fc1.lora_B.default.weight",
        "blocks.0.attn.qkv_proj.base_layer.weight",
    ]

    def test_peft_names_become_comfy_generic_keys_ignoring_other_adapters(self):
        m = t.comfy_lora_names(self.NAMES)
        self.assertEqual(m["blocks.0.attn.qkv_proj.lora_A.default.weight"],
                         "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight")
        self.assertEqual(m["blocks.0.mlp.fc1.lora_B.default.weight"],
                         "diffusion_model.blocks.0.mlp.fc1.lora_B.weight")
        self.assertNotIn("blocks.0.attn.qkv_proj.lora_A.decfg.weight", m)
        self.assertNotIn("blocks.0.attn.qkv_proj.base_layer.weight", m)

    def test_one_alpha_per_default_module(self):
        self.assertEqual(t.lora_modules(self.NAMES),
                         ["blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1"])


class TestH3MultiRefItems(unittest.TestCase):
    def _img(self, d: Path, name: str, caption: str | None = "cap"):
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64)).save(d / f"{name}.png")
        if caption is not None:
            (d / f"{name}.txt").write_text(caption, encoding="utf-8")

    def test_supports_zero_one_and_two_controls_in_order(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._img(root / "t2i", "a", "ohmyloven style, a witch")
            self._img(root / "conv", "b", sr.convert_caption_ref("ohmyloven style"))
            self._img(root / "conv" / "control", "b", None)
            self._img(root / "ref", "c", sr.ref_style_caption("ohmyloven style"))
            self._img(root / "ref" / "control1", "c", None)
            self._img(root / "ref" / "control2", "c", None)

            items = t.list_items([
                {"dir": str(root / "t2i"), "num_repeats": 1},
                {"dir": str(root / "conv"), "control_dir": str(root / "conv" / "control"), "num_repeats": 1},
                {"dir": str(root / "ref"),
                 "control_dirs": [str(root / "ref" / "control1"), str(root / "ref" / "control2")],
                 "num_repeats": 1},
            ])
            self.assertEqual(items[0]["controls"], [])
            self.assertEqual(len(items[1]["controls"]), 1)
            self.assertEqual(len(items[2]["controls"]), 2)
            self.assertTrue(items[2]["controls"][0].endswith("control1/c.png") or
                            items[2]["controls"][0].endswith("control1\\c.png"))
            self.assertTrue(items[2]["controls"][1].endswith("control2/c.png") or
                            items[2]["controls"][1].endswith("control2\\c.png"))


class TestH3StyleRushStratificationAndRefDataset(unittest.TestCase):
    def test_balanced_five_category_style_rush_v3_stratification(self):
        from collections import Counter
        from trainero.style_rush import load_style_prompts, plan_attempts
        prompts = load_style_prompts()
        imgs = [Path(f"/ds/img_{i:03d}.png") for i in range(120)]
        plan = plan_attempts(imgs, prompts, 120)[:120]
        cats = Counter(a["category"] for a in plan)
        self.assertEqual(cats["photo"], 30)          # 25%
        self.assertEqual(cats["other_anime"], 24)    # 20%
        self.assertEqual(cats["3d_cgi"], 24)         # 20%
        self.assertEqual(cats["cartoon_voxel"], 24)  # 20%
        self.assertEqual(cats["traditional"], 18)    # 15%

    def test_captions_for_h3_picture_tags(self):
        self.assertEqual(sr.convert_caption_ref("ohmyloven style"),
                         "Convert the style of <Picture 1> to the ohmyloven style.")
        self.assertEqual(sr.ref_style_caption("ohmyloven style"),
                         "Using <Picture 1> as the style reference for the ohmyloven style, "
                         "convert the style of <Picture 2> to the ohmyloven style.")

    def test_build_ref_style_dataset_writes_control1_control2_and_target(self):
        class FakeJob:
            def log(self, _): pass
            def check_cancel(self): pass

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            conv = root / "convert"
            (conv / "control").mkdir(parents=True)
            manifest = {"recipe": sr.RECIPE, "slots": {}}
            for i in range(6):
                name = f"slot_{i:03d}"
                Image.new("RGB", (64, 64), (i * 30, 0, 0)).save(conv / f"{name}.png")
                Image.new("RGB", (64, 64), (0, i * 30, 0)).save(conv / "control" / f"{name}.png")
                manifest["slots"][name] = {"status": "ok", "source": f"/ds/img_{i}.jpg"}
            (conv / sr.MANIFEST_NAME).write_text(__import__("json").dumps(manifest))

            ref_dir = root / "ref_style"
            stats = sr.build_ref_style_dataset(conv, ref_dir, 200, "ohmyloven style", FakeJob(), count=6)
            self.assertEqual(stats["pairs"], 6)
            self.assertEqual(len(list(ref_dir.glob("ref_*.png"))), 6)
            self.assertEqual(len(list((ref_dir / "control1").glob("ref_*.png"))), 6)
            self.assertEqual(len(list((ref_dir / "control2").glob("ref_*.png"))), 6)
            self.assertEqual((ref_dir / "ref_000.txt").read_text(encoding="utf-8"),
                             sr.ref_style_caption("ohmyloven style"))


class TestH3PresetAndConfig(unittest.TestCase):
    def test_minimax_h3_preset_builds_diffsynth_config(self):
        from trainero.presets import MODELS, suggest_schedule
        from trainero.training import build_diffsynth_config, image_subset

        self.assertIn("minimax-h3-image", MODELS)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            subsets = [
                image_subset(root / "target", root / "c1", 1),
                image_subset(root / "conv", root / "c2", 1, control_dir=root / "conv" / "control"),
                image_subset(root / "ref", root / "c3", 1,
                             control_dirs=[root / "ref" / "control1", root / "ref" / "control2"]),
            ]
            cfg = build_diffsynth_config(
                "minimax-h3-image", {}, suggest_schedule("minimax-h3-image", 500),
                {"items": 500}, 80, subsets, [1024, 1024], root / "out", "ohmyloven",
                root / "cache", [],
            )
            self.assertIn("processor", cfg["model"])
            self.assertEqual(cfg["subsets"][2]["control_dirs"],
                             [str(root / "ref" / "control1"), str(root / "ref" / "control2")])
            self.assertEqual(cfg["lora_target_modules"], "attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2")
            self.assertFalse(cfg["fp8_dit"])


if __name__ == "__main__":
    unittest.main()
