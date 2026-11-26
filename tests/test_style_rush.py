"""Unit tests for the Style Rush synthetic datasets (no GPU, no network)."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trainero.atlas import (AccountError, ImageGenError, RefusedError,
                               RetriableError, output_frame)
from trainero.jobs import JobFailed
from trainero.style_rush import (ATTEMPT_MULTIPLIER, MANIFEST_NAME,
                                 MIN_CONVERT_TARGET, RECIPE,
                                 attempt_at, attempt_order, build_convert_dataset,
                                 convert_caption,
                                 build_sbs_dataset, compose_sbs, content_flagged,
                                 crop_to_ratio, default_convert_target, fit_output,
                                 load_style_prompts, plan_attempts, sbs_count)


class _FakeJob:
    """Minimal stand-in for trainero.jobs.Job — collects log lines."""

    def __init__(self):
        self.lines = []

    def log(self, msg):
        self.lines.append(msg)

    def check_cancel(self):
        pass


#: originals are black; the fake model paints its output red, which is how a
#: test tells control (generated) from target (original) once both share a size
SOURCE_SIZE = (64, 48)
GENERATED = (255, 0, 0)


def _png(size, color=GENERATED) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _render(image) -> bytes:
    """What a well-behaved model returns: the frame it was given, at half size."""
    return _png((max(1, image.size[0] // 2), max(1, image.size[1] // 2)))


def _ok(model, prompt, image, fields):
    return _render(image), 0.011


def _make_dataset(root: Path, n: int, size=SOURCE_SIZE) -> Path:
    """Image i is filled with its own grey level, so a fake model can tell
    which original it was handed the way moderation would: by the picture."""
    assert n <= 60, "the colour code below holds 60 images"
    base = root / "dataset"
    base.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        # mixed extensions on purpose: real datasets are not all PNG
        ext = ".png" if i % 2 == 0 else ".jpg"
        Image.new("RGB", size, (4 * i,) * 3).save(base / f"img_{i:03d}{ext}")
        (base / f"img_{i:03d}.txt").write_text("makima, a girl")
    return base


def _source_of(image) -> str:
    """The file name of the original a cropped image came from."""
    i = round(image.getpixel((image.size[0] // 2, image.size[1] // 2))[0] / 4)
    return f"img_{i:03d}{'.png' if i % 2 == 0 else '.jpg'}"


def _refusing(names, seen=None):
    def gen(model, prompt, image, fields):
        if seen is not None:
            seen.append(_source_of(image))
        if _source_of(image) in names:
            raise RefusedError("moderacao recusou a imagem")
        return _ok(model, prompt, image, fields)
    return gen


def _paths(base: Path) -> list[Path]:
    return sorted(p for p in base.iterdir() if p.suffix.lower() in {".png", ".jpg"})


class TestStylePrompts(unittest.TestCase):
    def test_enough_distinct_prompts(self):
        prompts = load_style_prompts()
        self.assertGreaterEqual(len(prompts), 60)
        self.assertEqual(len(set(prompts)), len(prompts), "prompts must be distinct")

    def test_no_prompt_touches_colour_or_light(self):
        """O dono quer a cor e a luz 100% preservadas: um descritor que pede
        paleta, tom ou iluminacao briga com o template e ensina o LoRA a
        recolorir. 'coloured pencil' e 'watercolour' sao meios, nao cores."""
        banned = ("black and white", "black-and-white", "monochrome", "greyscale",
                  "grayscale", "sepia", "graphite", "charcoal", "palette ", "pastel colo",
                  "vivid", "saturat", "muted", "faded", "neon", "glow", "warm ", "cool ",
                  "golden", "sunset", "night", "dark", "bright", "lighting", "tint")
        for prompt in load_style_prompts():
            low = prompt.lower()
            for word in banned:
                self.assertNotIn(word, low, prompt)

    def test_no_prompt_is_a_quality_or_degradation_request(self):
        """Pedir 'HD' ou 'jpeg artifacts' gera um controle que difere do alvo
        por qualidade, nao por estilo — o dono descartou essa parte."""
        banned = ("keep same style", "improve the quality", "make it hd", "enhance",
                  "jpeg", "artifact", "blurry", "low quality", "noise")
        for prompt in load_style_prompts():
            low = prompt.lower()
            for word in banned:
                self.assertNotIn(word, low, prompt)

    def test_no_prompt_adds_scene_elements(self):
        """O alvo do par nao tem moldura nem linhas de velocidade: um controle
        que tem ensina o LoRA a remove-las de tudo que ele converter."""
        banned = ("border", "frame", "speed line", "label", "lettering", "signature")
        for prompt in load_style_prompts():
            low = prompt.lower()
            for word in banned:
                self.assertNotIn(word, low, prompt)

    def test_every_prompt_names_the_tradition_and_how_it_draws(self):
        """'nome: descricao' — o nome sozinho ('artistic') nao muda estilo."""
        for prompt in load_style_prompts():
            name, _, how = prompt.partition(":")
            self.assertTrue(name.strip() and how.strip(), prompt)
            self.assertGreaterEqual(len(how.split()), 6, prompt)

    def test_the_file_holds_descriptors_and_not_instructions(self):
        for prompt in load_style_prompts():
            low = prompt.lower()
            self.assertNotIn("convert", low, prompt)
            self.assertNotIn("redraw", low, prompt)


class TestConvertTemplate(unittest.TestCase):
    def _prompt(self, i=0):
        return attempt_at(i, load_style_prompts(),
                          attempt_order([Path("/ds/a.png")]))["prompt"]

    def test_the_style_descriptor_reaches_the_model(self):
        prompt = attempt_at(0, ["x-style: drawn a certain way"],
                            attempt_order([Path("/ds/a.png")]))["prompt"]
        self.assertIn("x-style: drawn a certain way", prompt)

    def test_a_real_style_change_is_licensed(self):
        """Mudar so o traco nao ensina como o estilo do dono constroi um corpo
        — o dono quer proporcoes e anatomia do estilo novo."""
        low = self._prompt().lower()
        for word in ("anatomy", "proportions", "head-to-body", "not like a filter"):
            self.assertIn(word, low)

    def test_content_composition_colour_and_light_are_pinned(self):
        low = self._prompt().lower()
        for word in ("same composition", "same colours", "palette", "tint",
                     "same lighting", "add nothing", "remove nothing",
                     "do not crop, zoom, pad or extend"):
            self.assertIn(word, low)

    def test_every_style_gets_the_same_constraints(self):
        first = self._prompt(0)
        constraints = first[first.index("Change the art style"):]
        for i in (1, 37, 70):
            self.assertIn(constraints, self._prompt(i))


class TestConvertCaption(unittest.TestCase):
    def test_a_trigger_that_already_says_style_is_not_doubled(self):
        self.assertEqual(convert_caption("animeka style"),
                         "convert the style of this image to the animeka style")

    def test_a_bare_trigger_gets_the_word_style(self):
        self.assertEqual(convert_caption("makima"),
                         "convert the style of this image to the makima style")


class TestMatchColours(unittest.TestCase):
    def test_a_colour_drift_is_pulled_back_to_the_original(self):
        """Dark red that came back light red, a tint that came back washed out:
        a global drift of the palette is undone."""
        import numpy as np

        from trainero.style_rush import match_colours

        rng = np.random.default_rng(3)
        ref = rng.integers(20, 200, (64, 96, 3)).astype(np.float64)
        drift = np.clip(ref * [1.3, 0.8, 0.9] + [30, 5, -10], 0, 255).astype(np.uint8)
        out = np.asarray(match_colours(Image.fromarray(drift), Image.fromarray(ref.astype(np.uint8))),
                         dtype=np.float64)
        self.assertLess(np.abs(out - ref).mean(), 2.0)
        self.assertGreater(np.abs(drift - ref).mean(), 15.0)


class TestPlanAttempts(unittest.TestCase):
    @staticmethod
    def _imgs(n):
        return [Path(f"/ds/img_{i:03d}.png") for i in range(n)]

    def test_the_queue_is_long_enough_to_absorb_refusals(self):
        attempts = plan_attempts(self._imgs(10), load_style_prompts(), 20)
        self.assertEqual(len(attempts), 20 * ATTEMPT_MULTIPLIER)

    def test_the_first_round_converts_every_image_once(self):
        """'Vamos trocar os estilos de todas as artes': n tentativas, n imagens."""
        images = self._imgs(37)
        attempts = plan_attempts(images, load_style_prompts(), 37)[:37]
        self.assertEqual({a["source"] for a in attempts}, {str(p) for p in images})

    def test_a_reused_image_always_gets_a_new_style(self):
        prompts = [f"p{i}: drawn some way or other" for i in range(5)]
        attempts = plan_attempts(self._imgs(3), prompts, 5)
        by_image = {}
        for a in attempts[:15]:  # 5 rounds of 3 images
            by_image.setdefault(a["source"], []).append(a["style"])
        for styles in by_image.values():
            self.assertEqual(len(set(styles)), len(styles), styles)

    def test_images_do_not_march_through_the_styles_together(self):
        attempts = plan_attempts(self._imgs(30), load_style_prompts(), 30)[:30]
        self.assertGreater(len({a["style"] for a in attempts}), 15)

    def test_refused_images_never_enter_the_queue(self):
        images = self._imgs(6)
        avoid = {images[0].name, images[1].name}
        attempts = plan_attempts(images, load_style_prompts(), 10, avoid=avoid)
        self.assertEqual({Path(a["source"]).name for a in attempts} & avoid, set())

    def test_it_is_deterministic(self):
        a = plan_attempts(self._imgs(9), load_style_prompts(), 7)
        b = plan_attempts(self._imgs(9), load_style_prompts(), 7)
        self.assertEqual(a, b, "um run retomado tem de reconstruir a mesma fila")

    def test_an_empty_or_fully_flagged_dataset_is_refused(self):
        with self.assertRaises(ValueError):
            plan_attempts([], load_style_prompts(), 10)
        images = self._imgs(3)
        with self.assertRaises(ValueError):
            plan_attempts(images, load_style_prompts(), 10, avoid={p.name for p in images})

    def test_the_default_target_converts_everything_and_never_less_than_the_minimum(self):
        self.assertEqual(default_convert_target(50), MIN_CONVERT_TARGET)
        self.assertEqual(default_convert_target(200), 200)


class TestFraming(unittest.TestCase):
    """O par so ensina estilo se controle e alvo mostram o mesmo quadro. Um
    modelo que renderiza 4:3 a partir de um original 1.25 estica o conteudo
    ou inventa uma borda, e o LoRA aprende a achatar o que ele converte."""

    def test_a_free_size_model_renders_the_source_ratio(self):
        ratio, fields = output_frame("openai/gpt-image-2.6-flare/edit", 1152, 928)
        self.assertAlmostEqual(ratio, 1152 / 928, delta=0.02)
        w, h = (int(x) for x in fields["size"].split("x"))
        self.assertEqual((w % 16, h % 16), (0, 0))
        self.assertAlmostEqual(w * h, 1024 * 1024, delta=0.06 * 1024 * 1024)

    def test_a_free_size_model_uses_its_own_separator_and_grid(self):
        _ratio, fields = output_frame("minimax/h3-image-developer/edit", 768, 1376)
        w, h = (int(x) for x in fields["size"].split("*"))
        self.assertEqual((w % 32, h % 32), (0, 0))

    def test_a_ratio_list_model_gets_the_nearest_ratio(self):
        ratio, fields = output_frame("google/nano-banana-2-lite/edit-developer", 1920, 1080)
        self.assertEqual(fields, {"aspect_ratio": "16:9"})
        self.assertAlmostEqual(ratio, 16 / 9)

    def test_a_preset_model_gets_the_nearest_preset(self):
        ratio, fields = output_frame("bytedance/seedream-v5.5/edit", 1000, 1000)
        self.assertEqual(fields, {"size": "1024*1024"})

    def test_the_crop_keeps_shapes_and_hits_the_ratio(self):
        im = Image.new("RGB", (1000, 800))
        cropped = crop_to_ratio(im, 4 / 3)
        self.assertEqual(cropped.size, (1000, 750))
        self.assertEqual(crop_to_ratio(im, 0.5).size, (400, 800))

    def test_an_output_in_the_right_frame_is_scaled_uniformly(self):
        out = fit_output(_png((600, 450)), (1000, 750))
        self.assertEqual(out.size, (1000, 750))

    def test_an_output_in_the_wrong_frame_is_refused_not_stretched(self):
        with self.assertRaises(ImageGenError):
            fit_output(_png((512, 512)), (1000, 750))

    def test_every_pair_on_disk_shares_one_frame(self):
        """Fonte 1.241 num modelo de lista de proporcoes: alvo recortado para
        a proporcao do modelo, controle exatamente do mesmo tamanho."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 4, size=(1152, 928))
            convert = root / "dataset_convert"
            build_convert_dataset(base, convert, "makima", _FakeJob(),
                                  model="google/nano-banana-2-lite/edit-developer",
                                  generate=_ok, workers=1, target=4)
            for target in convert.glob("slot_*.png"):
                with Image.open(target) as t, Image.open(convert / "control" / target.name) as c:
                    self.assertEqual(t.size, c.size)
                    self.assertAlmostEqual(t.size[0] / t.size[1], 5 / 4, delta=0.01)

    def test_a_model_that_ignores_the_frame_costs_the_attempt_not_the_shape(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 3, size=(1152, 928))

            def square(model, prompt, image, fields):
                return _png((512, 512)), 0.011

            with self.assertRaises(JobFailed):
                build_convert_dataset(base, root / "dataset_convert", "makima", _FakeJob(),
                                      generate=square, workers=1, target=2)
            self.assertEqual(list((root / "dataset_convert" / "control").glob("*.png")), [])


class TestBuildConvertDataset(unittest.TestCase):
    TARGET = 12  # pequeno de proposito: o teste nao pode depender do default

    def test_the_happy_path_hits_the_target_exactly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 20)
            convert = root / "dataset_convert"
            calls = []

            def gen(model, prompt, image, fields):
                calls.append(prompt)
                return _ok(model, prompt, image, fields)

            result = build_convert_dataset(base, convert, "makima", _FakeJob(),
                                           generate=gen, workers=2, target=self.TARGET)

            self.assertEqual(result["pairs"], self.TARGET)
            self.assertEqual(len(calls), self.TARGET)
            targets = sorted(p.name for p in convert.glob("slot_*.png"))
            controls = sorted(p.name for p in (convert / "control").glob("slot_*.png"))
            self.assertEqual(len(targets), self.TARGET)
            self.assertEqual(targets, controls)
            self.assertEqual(next(convert.glob("slot_*.txt")).read_text(),
                             convert_caption("makima"))
            self.assertEqual(json.loads((convert / MANIFEST_NAME).read_text())["recipe"], RECIPE)

    def test_the_chosen_model_is_the_one_called(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 3)
            seen = set()

            def gen(model, prompt, image, fields):
                seen.add(model)
                return _ok(model, prompt, image, fields)

            build_convert_dataset(base, root / "dataset_convert", "makima", _FakeJob(),
                                  model="xai/grok-imagine-image-2.0-developer/edit",
                                  generate=gen, workers=1, target=3)
            self.assertEqual(seen, {"xai/grok-imagine-image-2.0-developer/edit"})

    def test_the_target_is_never_exceeded_with_many_workers(self):
        import threading as _t

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 40)
            calls, lock = [], _t.Lock()

            def gen(model, prompt, image, fields):
                with lock:
                    calls.append(1)
                return _ok(model, prompt, image, fields)

            result = build_convert_dataset(base, root / "dataset_convert", "makima",
                                           _FakeJob(), generate=gen, workers=16,
                                           target=self.TARGET)
            self.assertEqual(result["pairs"], self.TARGET)
            self.assertEqual(len(calls), self.TARGET, "pagou por imagem alem da meta")

    def test_control_is_the_generated_image_and_target_is_the_original(self):
        """Trocar os dois ensina o LoRA a conversao inversa."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "dataset"
            base.mkdir()
            rng = np.random.default_rng(5)
            for k in range(20):      # textured originals: a flat one has no palette to match
                Image.fromarray(rng.integers(0, 255, (SOURCE_SIZE[1], SOURCE_SIZE[0], 3),
                                             dtype=np.uint8)).save(base / f"img_{k:03d}.png")
                (base / f"img_{k:03d}.txt").write_text("makima, a girl")
            convert = root / "dataset_convert"
            def two_halves(model, prompt, image, fields):
                im = Image.new("RGB", image.size, (255, 0, 0))
                im.paste((0, 0, 255), (image.size[0] // 2, 0, image.size[0], image.size[1]))
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                return buf.getvalue(), 0.011

            build_convert_dataset(base, convert, "makima", _FakeJob(),
                                  generate=two_halves, workers=2, target=self.TARGET)

            # the model's picture is two flat halves, the original is noise. Colours
            # are matched to the original, the drawing is what identifies it
            pair = sorted(convert.glob("slot_*.png"))[0]
            with Image.open(convert / "control" / pair.name) as im:
                self.assertEqual(len(im.convert("RGB").getcolors(1 << 24)), 2)
            with Image.open(pair) as im:
                self.assertGreater(len(im.convert("RGB").getcolors(1 << 24)), 100)

    def test_a_refusal_keeps_going_until_the_target_is_met(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 20)
            convert = root / "dataset_convert"
            refused_names = {"img_000.png", "img_001.jpg", "img_002.png"}
            result = build_convert_dataset(base, convert, "makima", _FakeJob(),
                                           generate=_refusing(refused_names), workers=1,
                                           target=self.TARGET)

            self.assertEqual(result["pairs"], self.TARGET, "a meta tem de ser atingida")
            self.assertGreater(result["refused"], 0)
            manifest = json.loads((convert / MANIFEST_NAME).read_text())
            self.assertTrue(set(manifest["refused_images"]) <= refused_names)

    def test_a_refused_image_is_paid_for_only_once(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 4)
            seen = []
            build_convert_dataset(base, root / "dataset_convert", "makima", _FakeJob(),
                                  generate=_refusing({"img_000.png"}, seen), workers=1,
                                  target=self.TARGET)
            self.assertEqual(seen.count("img_000.png"), 1)

    def test_the_attempt_ceiling_ends_a_hopeless_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 6)
            calls = {"n": 0}

            def gen(model, prompt, image, fields):
                calls["n"] += 1
                raise RefusedError("moderacao recusou a imagem")

            with self.assertRaises(JobFailed):
                build_convert_dataset(base, root / "dataset_convert", "makima", _FakeJob(),
                                      generate=gen, workers=1, target=10)
            self.assertLessEqual(calls["n"], 10 * ATTEMPT_MULTIPLIER)

    def test_a_short_run_says_so_out_loud(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 4)
            job = _FakeJob()

            def gen(model, prompt, image, fields):
                if _source_of(image) != "img_000.png":
                    raise OSError("arquivo ilegivel")
                return _ok(model, prompt, image, fields)

            result = build_convert_dataset(base, root / "dataset_convert", "makima",
                                           job, generate=gen, workers=1,
                                           target=self.TARGET)

            self.assertLess(result["pairs"], self.TARGET)
            short = [ln for ln in job.lines if "meta de" in ln]
            self.assertTrue(short, "o log tem de dizer que o dataset saiu curto")
            self.assertIn("teto", short[0], "tem de dizer QUAL limite encerrou o run")

    def test_retriable_error_retries_the_same_image(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 20)
            attempts, calls, failed_at = {}, [], []

            def gen(model, prompt, image, fields):
                src = _source_of(image)
                calls.append((prompt, src))
                attempts[src] = attempts.get(src, 0) + 1
                if attempts[src] == 1:
                    failed_at.append(len(calls) - 1)
                    raise RetriableError("HTTP 503")
                return _ok(model, prompt, image, fields)

            with mock.patch("trainero.style_rush.time.sleep"):
                result = build_convert_dataset(base, root / "dataset_convert", "makima",
                                               _FakeJob(), generate=gen, workers=1,
                                               target=self.TARGET)
            self.assertEqual(result["pairs"], self.TARGET)
            for i in failed_at:
                self.assertEqual(calls[i + 1], calls[i], f"retry {i} trocou de imagem")

    def test_resume_does_not_regenerate(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 20)
            convert = root / "dataset_convert"
            build_convert_dataset(base, convert, "makima", _FakeJob(),
                                  generate=_ok, workers=2, target=self.TARGET)
            again = []

            def gen(model, prompt, image, fields):
                again.append(prompt)
                return _ok(model, prompt, image, fields)

            result = build_convert_dataset(base, convert, "makima", _FakeJob(),
                                           generate=gen, workers=2, target=self.TARGET)
            self.assertEqual(again, [])
            self.assertEqual(result["pairs"], self.TARGET)

    def test_a_raised_target_only_buys_the_difference(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 30)
            convert = root / "dataset_convert"
            build_convert_dataset(base, convert, "makima", _FakeJob(),
                                  generate=_ok, workers=2, target=self.TARGET)
            bought = []

            def gen(model, prompt, image, fields):
                bought.append(prompt)
                return _ok(model, prompt, image, fields)

            result = build_convert_dataset(base, convert, "makima", _FakeJob(),
                                           generate=gen, workers=2, target=self.TARGET + 6)
            self.assertEqual(len(bought), 6)
            self.assertEqual(result["pairs"], self.TARGET + 6)

    def test_pairs_from_an_older_recipe_are_moved_aside_not_trained(self):
        """Pares feitos com o prompt antigo (que travava as proporcoes) seriam
        treinados junto, porque o trainer anda o diretorio inteiro."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 4)
            convert = root / "dataset_convert"
            (convert / "control").mkdir(parents=True)
            (convert / "slot_000.png").write_bytes(_png(SOURCE_SIZE))
            (convert / "control" / "slot_000.png").write_bytes(_png(SOURCE_SIZE))
            (convert / MANIFEST_NAME).write_text(json.dumps(
                {"slots": {"slot_000": {"status": "ok", "source": str(_paths(base)[0])}}}))

            result = build_convert_dataset(base, convert, "makima", _FakeJob(),
                                           generate=_ok, workers=1, target=4)
            self.assertEqual(result["pairs"], 4)
            retired = [p for p in root.iterdir() if p.name.startswith("dataset_convert.recipe1-")]
            self.assertEqual(len(retired), 1, "os pares pagos tem de ser guardados, nao apagados")
            self.assertTrue((retired[0] / "slot_000.png").exists())


class TestContentFlagged(unittest.TestCase):
    def _flag(self, ds: Path, names):
        (ds / ".caption_refused.json").write_text(json.dumps(
            {"model": "google/gemini-3.7-flash", "refused_by_primary": list(names)}))

    def test_images_the_caption_model_refused_stay_out_of_the_conversion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 40)
            convert = root / "dataset_convert"
            convert.mkdir()
            banned = {p.name for p in _paths(base)[:10]}
            self._flag(base, banned)

            avoid = content_flagged(base, convert)
            self.assertEqual(avoid, banned)
            attempts = plan_attempts(_paths(base), load_style_prompts(), 30, avoid=avoid)
            self.assertEqual({Path(a["source"]).name for a in attempts} & banned, set())

    def test_a_refusal_from_an_earlier_run_also_counts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 10)
            convert = root / "dataset_convert"
            convert.mkdir()
            img = _paths(base)[0]
            (convert / MANIFEST_NAME).write_text(json.dumps({"slots": {
                "slot_00": {"status": "refused", "source": str(img)},
                "slot_01": {"status": "ok", "source": str(_paths(base)[1])},
            }}))
            self.assertEqual(content_flagged(base, convert), {img.name})


class TestConversionFailureModes(unittest.TestCase):
    def test_running_out_of_credit_fails_the_phase_instead_of_the_slot(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 60)
            calls = {"n": 0}

            def gen(model, prompt, image, fields):
                calls["n"] += 1
                if calls["n"] > 5:
                    raise AccountError("Atlas Cloud sem crédito (HTTP 402)")
                return _ok(model, prompt, image, fields)

            with self.assertRaises(JobFailed) as ctx:
                build_convert_dataset(base, root / "dataset_convert", "makima",
                                      _FakeJob(), generate=gen, workers=1)
            self.assertIn("crédito", str(ctx.exception).lower())
            self.assertLess(calls["n"], 50, "continuou chamando a API depois do 402")

    def test_an_image_paid_for_but_not_written_still_counts_as_spent(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 10)
            convert = root / "dataset_convert"

            def gen(model, prompt, image, fields):
                return b"nao e um png", 0.0142  # pago, mas quebra ao gravar

            with self.assertRaises(JobFailed):
                build_convert_dataset(base, convert, "makima", _FakeJob(),
                                      generate=gen, workers=1, target=3)
            manifest = json.loads((convert / MANIFEST_NAME).read_text())
            paid = [e for e in manifest["slots"].values() if e.get("paid")]
            self.assertTrue(paid, "gastou e não registrou que gastou")
            self.assertTrue(all(e.get("cost") for e in paid))

    def test_the_refusal_survives_into_the_next_run(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = _make_dataset(root, 3)
            convert = root / "dataset_convert"
            build_convert_dataset(base, convert, "makima", _FakeJob(),
                                  generate=_refusing({"img_000.png"}), workers=1, target=4)
            self.assertIn("img_000.png", content_flagged(base, convert))


class TestSideBySide(unittest.TestCase):
    def test_the_count_is_half_the_dataset_capped_at_fifty(self):
        """Regra do dono: 200 -> 50, 100 -> 50, 50 -> 25."""
        self.assertEqual(sbs_count(200), 50)
        self.assertEqual(sbs_count(100), 50)
        self.assertEqual(sbs_count(50), 25)
        self.assertEqual(sbs_count(1), 0)

    def test_the_composite_keeps_both_halves_undistorted(self):
        a = Image.new("RGB", (600, 800), (0, 0, 255))     # 0.75, the reference
        b = Image.new("RGB", (900, 600), (0, 255, 0))     # 1.5, original of B
        bc = Image.new("RGB", (900, 600), (255, 0, 0))    # B converted
        target, control, mask = compose_sbs(a, b, bc)

        self.assertEqual(target.size, control.size)
        self.assertEqual(target.size, mask.size)
        height = target.size[1]
        self.assertEqual(height, 600)
        left_w = round(600 * height / 800)
        self.assertEqual(target.size[0], left_w + 900)
        # left half: the same reference in both, masked out
        self.assertEqual(target.getpixel((5, 5)), (0, 0, 255))
        self.assertEqual(control.getpixel((5, 5)), (0, 0, 255))
        self.assertEqual(mask.getpixel((left_w - 1, 5)), 0)
        # right half: original in the target, converted in the control, learned
        self.assertEqual(target.getpixel((left_w + 5, 5)), (0, 255, 0))
        self.assertEqual(control.getpixel((left_w + 5, 5)), (255, 0, 0))
        self.assertEqual(mask.getpixel((left_w, 5)), 255)

    def _convert(self, root, n, size=SOURCE_SIZE):
        base = _make_dataset(root, n, size=size)
        convert = root / "dataset_convert"
        build_convert_dataset(base, convert, "makima", _FakeJob(), generate=_ok,
                              workers=1, target=n)
        return convert

    def test_the_dataset_holds_target_control_mask_and_caption(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            convert = self._convert(root, 10)
            sbs = root / "dataset_sbs"
            result = build_sbs_dataset(convert, sbs, 10, "makima", _FakeJob())

            self.assertEqual(result["pairs"], sbs_count(10))
            names = sorted(p.stem for p in sbs.glob("sbs_*.png"))
            self.assertEqual(len(names), sbs_count(10))
            for name in names:
                self.assertTrue((sbs / "control" / f"{name}.png").exists())
                self.assertTrue((sbs / "mask" / f"{name}.png").exists())
                self.assertEqual((sbs / f"{name}.txt").read_text(),
                                 convert_caption("makima"))

    def test_each_pair_of_pictures_is_used_both_ways(self):
        """'O mesmo acontece vice-versa': A|B' e B|A'."""
        from trainero.style_rush import converted_pairs, plan_sbs

        with tempfile.TemporaryDirectory() as td:
            convert = self._convert(Path(td), 10)
            pairs = converted_pairs(convert)
            plan = plan_sbs(pairs, {p["slot"]: 1.33 for p in pairs}, 4)
            self.assertEqual(len(plan), 4)
            self.assertEqual(plan[1], (plan[0][1], plan[0][0]))
            for left, right in plan:
                self.assertNotEqual(left["slot"], right["slot"])

    def test_two_frames_too_wide_together_are_not_paired(self):
        from trainero.style_rush import plan_sbs

        pairs = [{"slot": f"s{i}"} for i in range(4)]
        ratios = {"s0": 2.4, "s1": 2.4, "s2": 0.7, "s3": 0.7}
        for left, right in plan_sbs(pairs, ratios, 10):
            self.assertLessEqual(ratios[left["slot"]] + ratios[right["slot"]], 4.0)

    def test_a_single_converted_picture_skips_the_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            convert = self._convert(root, 1)
            result = build_sbs_dataset(convert, root / "dataset_sbs", 50, "makima", _FakeJob())
            self.assertEqual(result["pairs"], 0)


if __name__ == "__main__":
    unittest.main()
