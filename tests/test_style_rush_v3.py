"""Unit tests for Style Rush v3 Official defaults."""
import collections
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw

from trainero import style_rush as sr


class TestStyleRushV3(unittest.TestCase):
    def test_five_category_pool_balanced_and_stratified(self):
        prompts = sr.load_style_prompts()
        self.assertEqual(len(prompts), 100)
        cats = sr.split_style_categories(prompts)
        self.assertEqual(set(cats.keys()), {"photo", "other_anime", "3d_cgi", "cartoon_voxel", "traditional"})
        self.assertEqual(len(cats["photo"]), 25)
        self.assertEqual(len(cats["other_anime"]), 20)
        self.assertEqual(len(cats["3d_cgi"]), 20)
        self.assertEqual(len(cats["cartoon_voxel"]), 20)
        self.assertEqual(len(cats["traditional"]), 15)

        imgs = [Path(f"/ds/img_{i:03d}.png") for i in range(100)]
        plan = sr.plan_attempts(imgs, prompts, 100)[:100]
        counts = collections.Counter(a["category"] for a in plan)
        self.assertEqual(counts["photo"], 25)
        self.assertEqual(counts["other_anime"], 20)
        self.assertEqual(counts["3d_cgi"], 20)
        self.assertEqual(counts["cartoon_voxel"], 20)
        self.assertEqual(counts["traditional"], 15)

    def test_hybrid_captions_alternate_native_3part_and_directional(self):
        scene = "ohmyloven style, a girl with braided hair drawing a glyph at a wooden desk."
        c0 = sr.convert_caption_hybrid("ohmyloven style", 0, scene_caption=scene)
        c1 = sr.convert_caption_hybrid("ohmyloven style", 1, scene_caption=scene)
        self.assertIn("<Picture 1>", c0)
        self.assertIn("<Subject 1>", c0)
        self.assertIn("partially preserved", c0)
        self.assertIn("a girl with braided hair", c0)
        self.assertNotIn("ohmyloven style, ohmyloven style", c0.lower())
        self.assertIn("<Picture 1>", c1)
        self.assertNotIn("<Subject 1>", c1)
        self.assertIn("ohmyloven style", c1)

    def test_apply_hybrid_convert_captions_rewrites_folder_at_zero_cost(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tgt = root / "target"
            conv = root / "convert"
            tgt.mkdir()
            conv.mkdir()
            slots = {}
            for i in range(4):
                tpath = tgt / f"ep_{i}.jpg"
                Image.new("RGB", (64, 36), (50, 60, 70)).save(tpath)
                (tgt / f"ep_{i}.txt").write_text(f"ohmyloven style, character {i} walking in a village.", encoding="utf-8")
                Image.new("RGB", (64, 36), (50, 60, 70)).save(conv / f"slot_{i:03d}.png")
                slots[f"slot_{i:03d}"] = {"status": "ok", "source": str(tpath)}
            (conv / sr.MANIFEST_NAME).write_text(json.dumps({"slots": slots}), encoding="utf-8")

            res = sr.apply_hybrid_convert_captions(conv, tgt, "ohmyloven style")
            self.assertEqual(res["total"], 4)
            self.assertEqual(res["native_3part"], 2)
            self.assertEqual(res["directional"], 2)

    def test_multi_aspect_paired_crop_keeps_alignment_and_distribution(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            conv = root / "convert"
            ctrl = conv / "control"
            ctrl.mkdir(parents=True)
            for i in range(40):
                im = Image.new("RGB", (320, 180), (40, 40, 40))
                ImageDraw.Draw(im).rectangle([210, 30, 290, 150], fill=(240, 220, 80))
                im.save(conv / f"item_{i:03d}.png")
                im.save(ctrl / f"item_{i:03d}.png")

            stats = sr.apply_multi_aspect_crops(conv, control_dir=ctrl, crop_controls=True)
            self.assertEqual(stats["total"], 40)
            self.assertGreater(stats["by_aspect"]["original"], 15)
            self.assertGreater(stats["by_aspect"]["1:1"], 2)
            self.assertGreater(stats["by_aspect"]["3:4"] + stats["by_aspect"]["9:16"], 2)
            for i in range(40):
                with Image.open(conv / f"item_{i:03d}.png") as ti, Image.open(ctrl / f"item_{i:03d}.png") as ci:
                    t_sz, c_sz = ti.size, ci.size
                self.assertEqual(t_sz, c_sz)

    def test_estimate_style_rush_cost_scales_cleanly(self):
        c100 = sr.estimate_style_rush_cost(100)
        c200 = sr.estimate_style_rush_cost(200)
        c300 = sr.estimate_style_rush_cost(300)
        self.assertLess(c100["estimated_usd"], c200["estimated_usd"])
        self.assertLess(c200["estimated_usd"], c300["estimated_usd"])
        self.assertAlmostEqual(c200["estimated_usd"], 3.40, delta=0.25)
        self.assertEqual(c200["multi_aspect_crops_usd"], 0.0)
        self.assertEqual(c200["hybrid_captions_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
