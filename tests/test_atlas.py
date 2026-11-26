"""Unit tests for the Atlas Cloud image-edit client (no network)."""

import base64
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trainero import atlas
from trainero.atlas import (CONVERT_MODELS, DEFAULT_CONVERT_MODEL, REFERENCE_PIXELS,
                               AccountError, ImageGenError, RefusedError, RetriableError,
                               build_payload, classify_failed_prediction,
                               classify_http_error, output_frame, reference_data_url)


class TestModelTable(unittest.TestCase):
    def test_the_default_is_in_the_table(self):
        self.assertIn(DEFAULT_CONVERT_MODEL, CONVERT_MODELS)

    def test_every_model_says_how_it_takes_images_and_frames(self):
        for model, spec in CONVERT_MODELS.items():
            self.assertIn(spec["frame"]["kind"], ("free", "ratios", "sizes"), model)
            self.assertTrue(spec["images_field"], model)
            self.assertGreater(spec["price"], 0, model)

    def test_every_model_resolves_a_frame_for_odd_sources(self):
        for model in CONVERT_MODELS:
            for size in ((1152, 928), (768, 1376), (1584, 672), (1024, 1024)):
                ratio, fields = output_frame(model, *size)
                self.assertGreater(ratio, 0, model)
                self.assertTrue(fields, model)


class TestPayload(unittest.TestCase):
    def test_each_model_gets_its_own_image_field(self):
        for model, spec in CONVERT_MODELS.items():
            payload = build_payload(model, "p", "data:x", {"size": "1x1"})
            self.assertEqual(payload["model"], model)
            self.assertEqual(payload[spec["images_field"]], ["data:x"])
            self.assertEqual(payload["prompt"], "p")

    def test_the_frame_fields_reach_the_request(self):
        payload = build_payload("google/nano-banana-2-lite/edit-developer", "p", "data:x",
                                {"aspect_ratio": "4:3"})
        self.assertEqual(payload["aspect_ratio"], "4:3")
        self.assertEqual(payload["resolution"], "1k")


class TestReference(unittest.TestCase):
    def _decode(self, url):
        self.assertTrue(url.startswith("data:image/png;base64,"))
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))

    def test_a_big_reference_is_downscaled_keeping_its_ratio(self):
        im = self._decode(reference_data_url(Image.new("RGB", (4096, 3072))))
        self.assertLessEqual(im.size[0] * im.size[1], REFERENCE_PIXELS * 1.01)
        self.assertAlmostEqual(im.size[0] / im.size[1], 4 / 3, places=2)

    def test_a_small_reference_keeps_its_size(self):
        im = self._decode(reference_data_url(Image.new("RGB", (640, 480))))
        self.assertEqual(im.size, (640, 480))


class TestErrorClassification(unittest.TestCase):
    def test_moderation_is_refusal(self):
        self.assertIsInstance(classify_http_error(400, '{"msg":"content flagged by safety"}'),
                              RefusedError)

    def test_rate_limit_and_server_errors_are_retriable(self):
        self.assertIsInstance(classify_http_error(429, "slow down"), RetriableError)
        self.assertIsInstance(classify_http_error(503, "busy"), RetriableError)

    def test_no_credit_and_dead_key_are_account_errors(self):
        """Medido em 2026-11-26: a conta sem saldo responde
        {"code":402,"msg":"insufficient balance"} — isso encerra a fase."""
        self.assertIsInstance(classify_http_error(402, '{"code":402,"msg":"insufficient balance"}'),
                              AccountError)
        self.assertIsInstance(classify_http_error(401, "unauthorized"), AccountError)

    def test_a_moderated_prediction_is_refusal(self):
        self.assertIsInstance(classify_failed_prediction({"error": "x", "error_code": 1039}),
                              RefusedError)
        self.assertIsInstance(classify_failed_prediction({"error": "boom", "error_code": 5}),
                              ImageGenError)
        self.assertNotIsInstance(classify_failed_prediction({"error": "boom"}), RefusedError)


class _Response:
    def __init__(self, body):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestGenerate(unittest.TestCase):
    """The submit -> poll -> download flow against a scripted server."""

    def _run(self, replies):
        seen = []

        def urlopen(request, timeout=None):
            seen.append(request)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return _Response(reply)

        with mock.patch.dict("os.environ", {atlas.API_KEY_ENV: "k"}), \
             mock.patch("trainero.atlas.urllib.request.urlopen", urlopen), \
             mock.patch("trainero.atlas.time.sleep"):
            out = atlas.generate(DEFAULT_CONVERT_MODEL, "p", Image.new("RGB", (64, 48)),
                                    {"size": "1184x880"})
        return out, seen

    def test_submit_poll_and_download(self):
        png = io.BytesIO()
        Image.new("RGB", (8, 6)).save(png, format="PNG")
        (data, cost), seen = self._run([
            {"code": 200, "data": {"id": "pred_1", "status": "processing"}},
            {"code": 200, "data": {"id": "pred_1", "status": "processing"}},
            {"code": 200, "data": {"id": "pred_1", "status": "completed",
                                   "outputs": ["https://cdn/x.png"]}},
            png.getvalue(),
        ])
        self.assertEqual(data, png.getvalue())
        self.assertEqual(cost, CONVERT_MODELS[DEFAULT_CONVERT_MODEL]["price"])
        submit = json.loads(seen[0].data)
        self.assertEqual(submit["size"], "1184x880")
        self.assertTrue(seen[0].full_url.endswith("/generateImage"))
        self.assertTrue(seen[1].full_url.endswith("/prediction/pred_1"))
        self.assertEqual(seen[3].full_url, "https://cdn/x.png")

    def test_every_request_carries_a_user_agent(self):
        """Medido: sem User-Agent o Cloudflare da Atlas devolve 403 (código 1010)."""
        png = io.BytesIO()
        Image.new("RGB", (8, 6)).save(png, format="PNG")
        _, seen = self._run([
            {"code": 200, "data": {"id": "pred_1", "status": "completed",
                                   "outputs": ["https://cdn/x.png"]}},
            png.getvalue(),
        ])
        for request in seen:
            self.assertEqual(request.get_header("User-agent"), atlas.USER_AGENT)

    def test_a_failed_prediction_raises(self):
        with self.assertRaises(RefusedError):
            self._run([{"code": 200, "data": {"id": "p", "status": "processing"}},
                       {"code": 200, "data": {"id": "p", "status": "failed",
                                              "error": "blocked", "error_code": 1039}}])

    def test_an_http_402_is_an_account_error(self):
        error = urllib.error.HTTPError("u", 402, "pay", {}, io.BytesIO(
            b'{"code":402,"msg":"insufficient balance"}'))
        with self.assertRaises(AccountError):
            self._run([error])

    def test_a_business_error_inside_a_200_envelope_is_classified(self):
        with self.assertRaises(AccountError):
            self._run([{"code": 402, "msg": "insufficient balance", "data": None}])


if __name__ == "__main__":
    unittest.main()
