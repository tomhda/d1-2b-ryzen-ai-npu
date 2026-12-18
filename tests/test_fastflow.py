"""Host tests, plus optional parity tests on a Windows XDNA 2 device."""
import contextlib
import importlib.util
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from d1npu2.cli import main

HOST = all(importlib.util.find_spec(dep) for dep in ("PIL", "numpy", "tokenizers"))
MODEL = os.getenv("D1_2B_MODEL")
RUNTIME = os.getenv("D1_FASTFLOW_DIR")


class CliTests(unittest.TestCase):
    def test_reject_mixed_options_before_loading(self):
        for flag in ("--packed-projections", "--tiled-attention", "--fused-swiglu",
                     "--cache-dir=cache", "--ryzen-ai-dir=sdk", "--profile-dir=profiles"):
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    main(["decide", "--model", "unused", "--questions", "unused",
                          "--fastflow", "runtime", flag])
                self.assertIn("--fastflow requires", err.getvalue())

    def test_fastflow_arguments_require_backend_and_image(self):
        for args in (["--image-size", "480x256"], ["--pack-questions"],
                     ["--fastflow", "dir", "--image-size", "480x256"],
                     ["--fastflow", "dir", "--image", "foo", "--image-size", "1x-2"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(["decide", "--model", "unused", "--questions", "unused", *args])


class PlanningTests(unittest.TestCase):
    def test_saves_a_whole_round_or_keeps_existing_sets(self):
        from d1npu2.packing import _plan
        self.assertEqual(_plan([100] * 16, [25] * 16), [16])
        self.assertEqual(_plan([241] * 24, [40] * 24), [12, 24])
        self.assertEqual(_plan([4000] * 3, [110] * 3), [1, 2, 3])
        self.assertEqual(_plan([4096], [1]), [1])
        with self.assertRaisesRegex(ValueError, "4096"):
            _plan([4097], [1])


@unittest.skipUnless(HOST, "Requires numpy, tokenizers and Pillow")
class LayoutTests(unittest.TestCase):
    def test_pixels_in_merge_order(self):
        import numpy as np
        from PIL import Image
        from d1npu2.inputs import pixels
        from d1npu2.fastflow import _patches

        source = np.random.default_rng(10).integers(0, 256, (384, 640, 3), dtype=np.uint8)
        picture = Image.fromarray(source)
        raster = pixels(picture).reshape(12, 2, 20, 2, 1536)
        bits = raster.transpose(0, 2, 1, 3, 4).copy().view(np.uint32)
        expected = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        actual = _patches(picture)
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_array_equal(actual, expected.reshape(960, 1536))

    def test_padding_and_row_limit(self):
        from d1npu2.fastflow import _batches
        items = [SimpleNamespace(ids=range(n)) for n in (685, 1073, 2048, 1, 4096)]
        self.assertEqual(list(_batches(items)), [items[:3], items[3:4], items[4:]])
        with self.assertRaises(ValueError):
            list(_batches([SimpleNamespace(ids=range(4097))]))

    def test_size_limits_and_grid(self):
        from PIL import Image
        from d1npu2.fastflow import _validate_size, _patches
        for size in [(256, 256), (480, 256), (384, 640), (800, 448), (1280, 1280)]:
            self.assertEqual(_validate_size(size), size)
            patches = _patches(Image.new("RGB", size))
            self.assertEqual(patches.shape, (size[0] * size[1] // 256, 1536))
        for size in [(0, 256), (256, -256), (256, 255), (128, 128),
                     (1312, 1280), (480.0, 256), (True, 256), (256,), "480x256"]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                _validate_size(size)

    def test_cache_key_and_error_recovery(self):
        from PIL import Image
        from d1npu2.fastflow import FastFlowD1
        from unittest.mock import Mock
        model = FastFlowD1.__new__(FastFlowD1)
        model._grid = Mock(return_value=0)
        model._ctx = 1
        model._cache_image = True
        model._image_key = None
        model.prepare_vision = Mock()
        image = Image.new("RGB", (640, 384), "blue")
        encode = lambda size: model._encode_image(image, size)[1]
        self.assertFalse(encode((640, 384)))
        self.assertTrue(encode((640, 384)))
        self.assertFalse(encode((384, 640)))
        self.assertFalse(encode((640, 384)))
        image.putpixel((0, 0), (255, 0, 0))
        self.assertFalse(encode((640, 384)))
        self.assertEqual(model._grid.call_count, 4)
        model._grid.side_effect = RuntimeError("failed encode")
        with self.assertRaisesRegex(RuntimeError, "failed encode"):
            encode((480, 256))
        model._grid.side_effect = None
        self.assertFalse(encode((640, 384)))
        model._cache_image = False
        self.assertFalse(encode((640, 384)))
        self.assertFalse(encode((640, 384)))

    def test_environment_does_not_redirect_kernels(self):
        from d1npu2.fastflow import FastFlowD1
        with patch.dict(os.environ, {"D1_SWITCH_DIR": "other"}):
            with self.assertRaisesRegex(ValueError, "D1_SWITCH_DIR"):
                FastFlowD1("unused", "unused")


@unittest.skipUnless(HOST and MODEL and RUNTIME, "Set D1_2B_MODEL and D1_FASTFLOW_DIR")
class DeviceTests(unittest.TestCase):
    def test_resolution_changes_cache_and_question_boundaries(self):
        from PIL import Image
        from d1npu2.fastflow import FastFlowD1
        from d1npu2.questions import validate_questions

        questions = {str(i): {"type": "noul", "instructions": "Is this a blue image?"}
                     for i in range(16)}
        image = Image.new("RGB", (640, 384), "blue")
        state = "Examine the screenshot."
        with FastFlowD1(MODEL, RUNTIME, pack_questions=True) as model:
            def run(size):
                answers = model.decide(state, questions, image, image_size=size)
                self.assertEqual(list(answers), list(questions))
                return answers

            small = run((480, 256))
            info = model.last_timing
            self.assertFalse(info["vision_cached"])
            self.assertEqual(info["question_counts"], [16])
            self.assertEqual(small, run((480, 256)))
            self.assertTrue(model.last_timing["vision_cached"])
            self.assertEqual(model.last_timing["vision_s"], 0.)
            run((256, 480))
            self.assertFalse(model.last_timing["vision_cached"])
            run((800, 448))
            self.assertFalse(model.last_timing["vision_cached"])
            expected, _ = model.encoder.prepare(state, validate_questions(questions), image_tokens=350)
            self.assertEqual(model.last_timing["packed_tokens"], [expected["input_ids"].shape[1]])
            self.assertEqual(small, run((480, 256)))
            self.assertFalse(model.last_timing["vision_cached"])
            with self.assertRaisesRegex(ValueError, "requires an image"):
                model.decide(state, questions, image_size=(480, 256))

    def test_batch_uses_independent_sequences_and_releases_session(self):
        from PIL import Image
        from d1npu2.fastflow import FastFlowD1
        import d1npu2.fastflow as ff

        questions = {
            "a": {"type": "noul", "instructions": "Is a refund requested?"},
            "b": {"type": "choice", "instructions": "What color is mentioned?",
                  "criteria": {"blue": "Blue", "red": "Red"}},
            "c": {"type": "score", "instructions": "Rate urgency.",
                  "criteria": ["low", "medium", "high"]},
        }
        states = ["Refund my red shoes immediately.", "I like blue.", "Thank you."]
        with FastFlowD1(MODEL, RUNTIME) as model:
            serial = [model.decide(s, questions) for s in states]
            self.assertNotEqual(serial[0], serial[1])
            self.assertEqual(model.decide_text_batch(states, questions), serial)
            self.assertEqual(len(model.last_timing["language_s"]), 1)
            self.assertEqual(model.decide_text_batch(states[::-1], questions), serial[::-1])
            with self.assertRaises(ValueError):
                model.decide_text_batch([], questions)
            feed, _ = model.encoder.prepare(" example" * 100, questions, has_image=False)
            state = " example" * (100 + 4096 - feed["input_ids"].shape[1])
            model.decide(state, questions)
            self.assertEqual(model.last_timing["packed_tokens"], [4096])
            with self.assertRaisesRegex(ValueError, "4096"):
                model.decide(state + " example", questions)
            self.assertEqual(model.decide_text_batch(states * 6, questions), serial * 6)
            self.assertEqual(len(model.last_timing["language_s"]), 2)
            image = Image.new("RGB", (820, 515), "blue")
            many = {f"{k}{i}": v for i in range(8) for k, v in questions.items()}
            batched = model.decide(states[0], many, image)
            self.assertEqual(len(model.last_timing["packed_tokens"]), 2)
            self.assertEqual(len(model.last_timing["language_s"]), 1)
            with patch.object(ff, "_batches", lambda sets: ([item] for item in sets)):
                self.assertEqual(model.decide(states[0], many, image), batched)
            self.assertEqual(model.decide(states[0], questions), serial[0])
        model.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model.decide(states[0], questions)
