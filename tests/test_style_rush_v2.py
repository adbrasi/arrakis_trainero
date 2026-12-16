"""Unit tests for Style Rush v2: Nano Banana 3 fallback, ref_gen (Dataset 3), and ref_gen_styled (Dataset 4)."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from trainero import atlas, style_rush as sr


class FakeJob:
    def __init__(self):
        self.logs = []

    def check_cancel(self):
        pass

    def log(self, msg):
        self.logs.append(msg)


def _png_bytes(color=(120, 80, 200), size=(256, 144)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class TestStyleRushV2(unittest.TestCase):
    def test_nano_banana_3_registered_and_flare_is_primary(self):
        self.assertEqual(atlas.DEFAULT_CONVERT_MODEL, "openai/gpt-image-2.6-flare/edit")
        self.assertIsNone(atlas.FALLBACK_CONVERT_MODEL)
        spec = atlas.model_spec("google/nano-banana-3/edit")
        self.assertEqual(spec["images_field"], "reference_images")
        self.assertGreater(spec["price"], atlas.model_spec(atlas.DEFAULT_CONVERT_MODEL)["price"])

    def test_generate_with_fallback_uses_explicit_fallback_on_refusal(self):
        calls = []

        def fake_gen(model_id, prompt, image, fields, timeout=600.0):
            calls.append(model_id)
            if model_id == atlas.DEFAULT_CONVERT_MODEL:
                raise atlas.RefusedError("moderated")
            return _png_bytes((20, 200, 50)), 0.034

        im = Image.new("RGB", (256, 144), (10, 10, 10))
        raw, cost, used = atlas.generate_with_fallback(
            atlas.DEFAULT_CONVERT_MODEL, "test", im,
            fallback_model="google/nano-banana-3/edit", generate_fn=fake_gen,
        )
        self.assertEqual(calls, [atlas.DEFAULT_CONVERT_MODEL, "google/nano-banana-3/edit"])
        self.assertEqual(used, "google/nano-banana-3/edit")
        self.assertAlmostEqual(cost, 0.034)
        self.assertTrue(len(raw) > 0)

    def test_weights_sum_to_one_and_five_epochs(self):
        self.assertAlmostEqual(sum(sr.STYLE_RUSH_WEIGHTS.values()), 1.0)
        self.assertEqual(sr.STYLE_RUSH_WEIGHTS["target"], 0.35)
        self.assertEqual(sr.STYLE_RUSH_WEIGHTS["convert"], 0.35)
        self.assertEqual(sr.STYLE_RUSH_WEIGHTS["ref_gen"], 0.15)
        self.assertEqual(sr.STYLE_RUSH_WEIGHTS["ref_gen_styled"], 0.15)
        self.assertEqual(sr.STYLE_RUSH_EPOCHS, 10)

    def test_build_ref_gen_and_styled_end_to_end_with_resume_and_budget(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            for i in range(6):
                Image.new("RGB", (256, 144), (30 * i, 100, 180)).save(src / f"img_{i:02d}.png")

            def fake_vlm(img_path, recipe, trigger):
                if recipe == "char_and_env":
                    return {
                        "recipe": recipe,
                        "refs": [
                            {"role": "character", "extract_prompt": "Extract main character on white bg"},
                            {"role": "environment", "extract_prompt": "Remove character, keep empty room"},
                        ],
                        "scene_caption": f"{trigger}, the character from <Picture 1> inside the room from <Picture 2>.",
                    }
                return {
                    "recipe": recipe,
                    "refs": [{"role": "character", "extract_prompt": "Extract main character on white bg"}],
                    "scene_caption": f"{trigger}, the character from <Picture 1> walking down a street.",
                }

            gen_calls = []

            def fake_gen(model_id, prompt, image, fields, timeout=600.0):
                gen_calls.append((model_id, prompt[:24]))
                return _png_bytes((200, 120, 60)), 0.008

            rg_dir = root / "ref_gen"
            job = FakeJob()
            stats3 = sr.build_ref_gen_dataset(
                src, rg_dir, "ohmyloven style", job,
                target_items=4, budget_usd=1.0, workers=2,
                vlm_fn=fake_vlm, generate_fn=fake_gen,
            )
            self.assertEqual(stats3["items"], 4)
            self.assertFalse(stats3["budget_hit"])
            manifest3 = json.loads((rg_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest3["items"]), 4)
            for it in manifest3["items"]:
                self.assertTrue((rg_dir / it["target"]).exists())
                for rel in it["controls"]:
                    self.assertTrue((rg_dir / rel).exists())
                self.assertIn("<Picture 1>", it["caption"])

            # Resume should make ZERO new API calls
            before = len(gen_calls)
            stats3_resume = sr.build_ref_gen_dataset(
                src, rg_dir, "ohmyloven style", job,
                target_items=4, budget_usd=1.0, workers=2,
                vlm_fn=fake_vlm, generate_fn=fake_gen,
            )
            self.assertEqual(len(gen_calls), before)
            self.assertEqual(stats3_resume["items"], 4)

            # Dataset 4: ref_gen_styled
            rgs_dir = root / "ref_gen_styled"
            stats4 = sr.build_ref_gen_styled_dataset(
                rg_dir, rgs_dir, "ohmyloven style", job,
                budget_usd=1.0, workers=2, generate_fn=fake_gen,
            )
            self.assertEqual(stats4["items"], 4)
            manifest4 = json.loads((rgs_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest4["items"]), 4)
            for it in manifest4["items"]:
                self.assertTrue((rgs_dir / it["target"]).exists())
                self.assertEqual(len(it["ref_styles"]), len(it["controls"]))
                for rel in it["controls"]:
                    self.assertTrue((rgs_dir / rel).exists())

    def test_vlm_default_is_haiku_55_and_chroma_pairs_split_75_25(self):
        self.assertEqual(sr.VLM_PRIMARY_MODEL, "anthropic/claude-haiku-5.5")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            conv = root / "convert"
            src.mkdir()
            for i in range(8):
                Image.new("RGB", (256, 144), (20 * i, 120, 180)).save(src / f"art_{i:02d}.png")

            def fake_gen(model_id, prompt, image, fields, timeout=600.0):
                return _png_bytes((255, 0, 255), image.size), 0.008

            stats = sr.build_chroma_convert_pairs(
                src, conv, "ohmyloven style", FakeJob(),
                count=8, budget_usd=1.0, workers=2, generate_fn=fake_gen,
            )
            self.assertEqual(stats["pairs"], 8)
            self.assertEqual(stats["magenta"], 6)  # 75%
            self.assertEqual(stats["green"], 2)    # 25%
            for i in range(8):
                self.assertTrue((conv / f"chroma_{i:03d}.png").exists())
                self.assertTrue((conv / "control" / f"chroma_{i:03d}.png").exists())
                self.assertEqual(
                    (conv / f"chroma_{i:03d}.txt").read_text(encoding="utf-8"),
                    "Convert the style of <Picture 1> to the ohmyloven style.",
                )


if __name__ == "__main__":
    unittest.main()
