"""The FLUX 3 Klein path: the DiffSynth trainer's pure helpers and the run JSON
training.py writes for it. The training loop itself needs torch and a GPU and
does not run here; these cover every decision it makes without one."""

import ast
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trainero.trainers import flux3_diffsynth as t  # noqa: E402


class TestTrainerIsSelfContained(unittest.TestCase):
    def test_it_imports_nothing_from_trainero(self):
        """It runs in the DiffSynth venv with cwd = the engine dir, where the
        trainero package does not exist."""
        tree = ast.parse(Path(t.__file__).read_text(encoding="utf-8"))
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        self.assertFalse([m for m in mods if m.startswith("trainero")], mods)


class TestFitSize(unittest.TestCase):
    def test_a_large_image_lands_on_the_budget_in_multiples_of_16(self):
        (rw, rh), box = t.fit_size(4000, 3000, 1024 * 1024)
        cw, ch = box[2] - box[0], box[3] - box[1]
        self.assertEqual((cw % 16, ch % 16), (0, 0))
        self.assertLessEqual(cw * ch, 1024 * 1024)
        self.assertGreater(cw * ch, 0.95 * 1024 * 1024)
        self.assertAlmostEqual(rw / rh, 4000 / 3000, places=2)

    def test_a_small_image_is_not_upscaled_unless_asked(self):
        self.assertEqual(t.fit_size(500, 400, 1024 * 1024)[0], (500, 400))
        self.assertGreater(t.fit_size(500, 400, 1024 * 1024, upscale=True)[0][0], 500)

    def test_the_crop_is_centred_and_only_trims_the_remainder(self):
        size, box = t.fit_size(1000, 750, 10 ** 7)
        self.assertEqual(size, (1000, 750))
        self.assertEqual(box, (4, 7, 996, 743))

    def test_a_side_by_side_pair_only_loses_edge_pixels(self):
        """Two 4:3 frames side by side are 8:3; the crop may only shave edges,
        never squash one half against the other."""
        (rw, rh), box = t.fit_size(2048, 768, 1248 * 1248)
        self.assertLess(rw - (box[2] - box[0]), 16)
        self.assertLess(rh - (box[3] - box[1]), 16)
        self.assertAlmostEqual(rw / rh, 2048 / 768, places=2)


class TestMaskWeights(unittest.TestCase):
    def test_one_weight_per_token_row_major(self):
        mask = Image.new("L", (64, 32), 0)
        mask.paste(255, (32, 0, 64, 32))  # only the right half learns
        w = t.mask_token_weights(mask, 64, 32)
        self.assertEqual(w, [0.0, 0.0, 1.0, 1.0] * 2)

    def test_a_token_straddling_the_seam_gets_a_partial_weight(self):
        mask = Image.new("L", (32, 16), 0)
        mask.paste(255, (24, 0, 32, 16))
        w = t.mask_token_weights(mask, 32, 16)
        self.assertEqual(w[0], 0.0)
        self.assertAlmostEqual(w[1], 0.5, places=2)


class TestComfyKeys(unittest.TestCase):
    NAMES = ["single_blocks.0.q_proj.lora_A.default.weight",
             "single_blocks.0.q_proj.lora_B.default.weight",
             "content_mode_blocks.image.1.mlp_in.lora_A.default.weight",
             "content_mode_blocks.image.1.mlp_in.lora_B.default.weight",
             "single_blocks.0.q_proj.base_layer.weight"]

    def test_peft_names_become_comfy_generic_keys(self):
        m = t.comfy_lora_names(self.NAMES)
        self.assertEqual(m["single_blocks.0.q_proj.lora_A.default.weight"],
                         "diffusion_model.single_blocks.0.q_proj.lora_A.weight")
        self.assertEqual(m["content_mode_blocks.image.1.mlp_in.lora_B.default.weight"],
                         "diffusion_model.content_mode_blocks.image.1.mlp_in.lora_B.weight")
        self.assertNotIn("single_blocks.0.q_proj.base_layer.weight", m)

    def test_one_alpha_per_module(self):
        self.assertEqual(t.lora_modules(self.NAMES),
                         ["content_mode_blocks.image.1.mlp_in", "single_blocks.0.q_proj"])


class TestNamesTheAppReads(unittest.TestCase):
    def test_checkpoints_follow_musubi(self):
        self.assertEqual(t.checkpoint_name("p", 3), "p-000003.safetensors")
        self.assertEqual(t.checkpoint_name("p", None), "p.safetensors")

    def test_samples_parse_back_to_their_epoch_and_index(self):
        import server

        self.assertEqual(server.parse_sample_name(t.sample_name("makima_202601", 4, 1)), (4, 1))


class TestItems(unittest.TestCase):
    def _img(self, d: Path, name: str, caption: str | None = "cap"):
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32)).save(d / f"{name}.png")
        if caption is not None:
            (d / f"{name}.txt").write_text(caption)

    def test_controls_and_masks_pair_by_stem(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "ds"
            self._img(ds, "a")
            self._img(ds / "control", "a", caption=None)
            self._img(ds / "mask", "a", caption=None)
            items = t.list_items([{"dir": str(ds), "num_repeats": 1,
                                   "control_dir": str(ds / "control"),
                                   "mask_dir": str(ds / "mask")}])
            self.assertEqual(len(items), 1)
            self.assertEqual(Path(items[0]["control"]), ds / "control" / "a.png")
            self.assertEqual(Path(items[0]["mask"]), ds / "mask" / "a.png")

    def test_a_missing_control_stops_the_run(self):
        """Training it as text-to-image instead would hide a broken pair."""
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "ds"
            self._img(ds, "a")
            (ds / "control").mkdir()
            with self.assertRaises(SystemExit):
                t.list_items([{"dir": str(ds), "num_repeats": 1,
                               "control_dir": str(ds / "control")}])

    def test_an_epoch_applies_each_subsets_repeats(self):
        items = [{"subset": 0}, {"subset": 0}, {"subset": 1}]
        subsets = [{"num_repeats": 2}, {"num_repeats": 3}]
        order = t.epoch_order(items, subsets, 42, 1)
        self.assertEqual(sorted(order), [0, 0, 1, 1, 2, 2, 2])
        self.assertEqual(order, t.epoch_order(items, subsets, 42, 1))


class TestRunConfig(unittest.TestCase):
    """The run JSON training.py hands the trainer for a three-dataset Style Rush."""

    def _subsets(self, root: Path):
        from trainero.training import image_subset

        conv = root / "dataset_convert"
        (conv / "control").mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(conv / "slot_000.png")
        Image.new("RGB", (32, 32)).save(conv / "control" / "slot_000.png")
        (conv / "slot_000.txt").write_text("convert the style of this image to the makima style")
        return [
            image_subset(root / "dataset", root / "cache" / "images", 2),
            image_subset(conv, root / "cache" / "convert", 2, control_dir=conv / "control"),
            image_subset(root / "sbs", root / "cache" / "sbs", 2, control_dir=root / "sbs" / "c",
                         mask_dir=root / "sbs" / "m", resolution=[1248, 1248]),
        ]

    def _cfg(self, root: Path, overrides=None, vram=32, items=300):
        from trainero.presets import suggest_schedule
        from trainero.training import build_diffsynth_config, diffsynth_samples

        subsets = self._subsets(root)
        samples = diffsynth_samples("a cat", "makima", [1024, 1024], "flux3-klein", subsets)
        return build_diffsynth_config("flux3-klein", overrides or {},
                                      suggest_schedule("flux3-klein", items), {"items": items},
                                      vram, subsets, [1024, 1024], root / "out", "p",
                                      root / "cache" / "captions", samples)

    def test_subsets_carry_control_mask_and_their_own_budget(self):
        with tempfile.TemporaryDirectory() as td:
            base, conv, sbs = self._cfg(Path(td))["subsets"]
            self.assertIsNone(base["control_dir"])
            self.assertEqual(base["resolution"], [1024, 1024])
            self.assertTrue(conv["control_dir"].endswith("control"))
            self.assertIsNone(conv["mask_dir"])
            self.assertEqual(sbs["resolution"], [1248, 1248])
            self.assertTrue(sbs["mask_dir"].endswith("m"))

    def test_an_edit_run_also_previews_an_edit(self):
        with tempfile.TemporaryDirectory() as td:
            samples = self._cfg(Path(td))["samples"]
            self.assertEqual(len(samples), 2)
            self.assertTrue(samples[0]["prompt"].startswith("makima, a cat"))
            edit = samples[1]
            self.assertTrue(edit["ctrl_img"].endswith("slot_000.png"))
            self.assertIn("makima style", edit["prompt"])
            self.assertEqual((edit["cfg"], edit["steps"]), (3.5, 28))

    def test_warmup_is_200_steps_or_5_percent_of_the_run(self):
        from trainero.presets import suggest_schedule

        for items in (20, 300, 3000):
            s = suggest_schedule("flux3-klein", items)
            with tempfile.TemporaryDirectory() as td:
                self.assertEqual(self._cfg(Path(td), items=items)["warmup_steps"],
                                 min(200, round(0.05 * items * s["num_repeats"] * s["epochs"])))

    def test_overrides_win_and_small_cards_get_fp8_and_offload(self):
        from trainero.jobs import JobFailed

        with tempfile.TemporaryDirectory() as td:
            cfg = self._cfg(Path(td), {"network_dim": "64", "learning_rate": "5e-5"})
            self.assertEqual((cfg["network_dim"], cfg["learning_rate"]), (64, 5e-5))
            self.assertFalse(cfg["fp8_dit"] or cfg["gradient_checkpointing_offload"])
        with tempfile.TemporaryDirectory() as td:
            cfg = self._cfg(Path(td), vram=12)
            self.assertTrue(cfg["fp8_dit"] and cfg["gradient_checkpointing_offload"])
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(JobFailed):
                self._cfg(Path(td), {"loraplus": True})

    def test_musubi_gets_the_subset_budget_but_no_mask(self):
        """musubi's dataset config has no per-dataset mask: the side-by-side
        subset trains unmasked there, at its own resolution."""
        from trainero.training import write_dataset_toml

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            toml = write_dataset_toml("flux-klein", root / "dataset.toml", self._subsets(root),
                                      [1024, 1024], 1).read_text()
            self.assertEqual(toml.count("[[datasets]]"), 3)
            self.assertIn("resolution = [1248, 1248]", toml)
            self.assertNotIn("mask", toml)


if __name__ == "__main__":
    unittest.main()
