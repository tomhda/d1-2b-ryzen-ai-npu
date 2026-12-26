"""Host tests, plus optional parity tests on a Windows XDNA 2 device."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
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


class InstallTests(unittest.TestCase):
    def test_medium_requires_a_fresh_short_build(self):
        from tools import build_fastflow
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "--short-kernel"):
                build_fastflow.build(root, medium_kernel=root)
            with self.assertRaisesRegex(ValueError, "128 or 256"):
                build_fastflow.verify_short(root, rows=512)
            with patch.object(build_fastflow, "verify_short") as verify:
                (root / "native").mkdir()
                with self.assertRaises(FileExistsError):
                    build_fastflow.build(root, short_kernel=root, medium_kernel=root)
                verify.assert_called_once_with(root, rows=256)

    @unittest.skipUnless(HOST, "Install the runtime dependencies")
    def test_tokenizer_supports_checkpoint_calls(self):
        from tokenizers import Tokenizer
        for method in ("from_file", "encode", "decode", "token_to_id"):
            self.assertTrue(callable(getattr(Tokenizer, method, None)), method)

    def test_prebuilt_rejects_unverified_archive_without_touching_existing_build(self):
        from tools import build_fastflow
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "native/bin/d1_fastflow.dll"
            dest.parent.mkdir(parents=True)
            dest.write_bytes(b"existing")
            with patch.object(build_fastflow, "urlopen", return_value=io.BytesIO(b"invalid")):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    build_fastflow.install_prebuilt(root, "download")
            self.assertEqual(dest.read_bytes(), b"existing")
            self.assertEqual(list(root.iterdir()), [root / "native"])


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

    def test_resize_keeps_the_same_rgb_snapshot_for_all_sources(self):
        from tempfile import TemporaryDirectory
        from PIL import Image
        from d1npu2.fastflow import _resize

        with TemporaryDirectory() as tmp:
            for mode in ("RGB", "RGBA", "L", "P"):
                source = Image.new(mode, (263, 419))
                source.paste(1, (12, 19, 72, 41))
                path = Path(tmp) / "pixels.png"
                source.save(path)
                for size in (source.size, (256, 384)):
                    for image in (source, path):
                        with self.subTest(mode=mode, size=size, file=image is path):
                            if image is path:
                                with Image.open(path) as opened:
                                    reference = opened.convert("RGB")
                            else:
                                reference = source.convert("RGB")
                            expected = reference.resize(size, Image.Resampling.BICUBIC)
                            actual = _resize(image, size)
                            self.assertEqual(actual.mode, "RGB")
                            self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_cache_key_and_error_recovery(self):
        from PIL import Image
        from d1npu2.fastflow import FastFlowD1
        from unittest.mock import Mock
        model = FastFlowD1.__new__(FastFlowD1)
        model._grid = Mock(return_value=0)
        model._pack_rgb = None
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
    def test_native_patches_match_numpy_for_every_pixel_value(self):
        import numpy as np
        from PIL import Image
        from d1npu2.fastflow import _load, _patches, _PIXEL_BF16

        dll = _load(Path(RUNTIME).resolve() / "native/bin/d1_fastflow.dll")
        if not hasattr(dll, "d1_pack_rgb"):
            self.skipTest("Legacy bridge without native RGB packing")
        rng = np.random.default_rng(101)
        for w, h in [(256, 256), (640, 512), (384, 640), (1280, 1280)]:
            rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            rgb[0, :256, 0] = np.arange(256, dtype=np.uint8)
            image = Image.fromarray(rgb)
            expected = _patches(image)
            actual = _patches(image, pack=dll.d1_pack_rgb)
            np.testing.assert_array_equal(actual, expected)
            pixels = image.tobytes()
            for length, columns, count in [(len(pixels)-1, w, actual.size), (len(pixels), w-1, actual.size),
                                            (len(pixels), w, actual.size-1)]:
                self.assertEqual(dll.d1_pack_rgb(pixels, length, columns, h, _PIXEL_BF16.ctypes.data,
                                                 actual.ctypes.data, count), -1)

    def test_trailing_groups_are_independent_of_the_previous_pass(self):
        from d1npu2.fastflow import FastFlowD1
        from d1npu2.questions import validate_questions

        questions = {"a": {"type": "noul", "instructions": "Is a refund requested?"}}
        items = validate_questions(questions)
        prefix = "I need a refund."
        with FastFlowD1(MODEL, RUNTIME) as model:
            feed, _ = model.encoder.prepare(prefix + " x", items, has_image=False, image_tokens=0)
            offset = len(feed["input_ids"][0]) - 1
            # Cross host packing, short projection, attention and full projection
            # boundaries. Batching forces the original projection for all sets.
            lengths = (127, 128, 129, 255, 256, 257, 511, 512, 513)
            states = [prefix + " x" * (n - offset) for n in lengths]
            serial = []
            for n, state in zip(lengths, states):
                serial.append(model.decide(state, questions))
                self.assertEqual(model.last_timing["packed_tokens"], [n])
            self.assertEqual(model.decide_text_batch(states, questions), serial)
            self.assertEqual(model.decide_text_batch(states[::-1], questions), serial[::-1])
            self.assertEqual(model.decide(states[0], questions), serial[0])

    def test_final_convolution_history_and_medium_kernel(self):
        from d1npu2.fastflow import FastFlowD1
        from d1npu2.questions import validate_questions

        # Batches keep the full 512-row path. A single sequence can trim the
        # final block only if each readout has six preceding rows in that block.
        single = {"a": {"type": "noul", "instructions": "返金は承認済みですか？"}}
        mixed = dict(single, b={"type": "choice", "instructions": "Which color?",
                                "criteria": {"blue": "Blue", "red": "Red"}},
                     c={"type": "score", "instructions": "Rate urgency.",
                        "criteria": ["low", "medium", "high"]})
        with FastFlowD1(MODEL, RUNTIME, cache_image=False) as model:
            for questions, lengths in ((single, (518, 519, 768, 769, 1030, 1031)),
                                       (mixed, (513, 676, 1244, 1025, 704))):
                prefix = "至急、青い靴を返品したい。返金はまだです。"
                feed, _ = model.encoder.prepare(prefix + " x", validate_questions(questions),
                                                has_image=False, image_tokens=0)
                offset = feed["input_ids"].shape[1] - 1
                for n in lengths:
                    with self.subTest(tokens=n):
                        state = prefix + " x" * (n - offset)
                        expected = model.decide_text_batch([state, "Control"], questions)[0]
                        self.assertEqual(len(model.last_timing["language_s"]), 1)
                        self.assertEqual(model.decide(state, questions), expected)
                        self.assertEqual(model.last_timing["packed_tokens"], [n])

    def test_single_short_sets_match_full_kernel_across_mask_changes(self):
        from d1npu2.fastflow import FastFlowD1

        states = ["I need a refund.", "The delivery was fine.", "No.", "この支払いは重複しています。"]
        with FastFlowD1(MODEL, RUNTIME) as model:
            for label in ("anything", "a payment", "a refund", "a delivered item", "a billing error"):
                qs = {"a": {"type": "noul", "instructions": f"Is {label} mentioned?"}}
                if label != "anything":
                    qs["b"] = {"type": "noul", "instructions": "Does the user need help?"}
                expected = model.decide_text_batch(states, qs)
                self.assertEqual(len(model.last_timing["language_s"]), 1)
                for state, answer in zip(states, expected):
                    self.assertEqual(model.decide(state, qs), answer)
                    self.assertLessEqual(model.last_timing["packed_tokens"][0], 128)

    def test_short_accumulation_order_at_95_and_128_tokens(self):
        # These sequences exposed a rounding difference when odd core rows
        # processed the second K half first. Compare probabilities, not labels.
        from d1npu2.fastflow import FastFlowD1

        cases = [
            (95, (
                'No more changes. sun sun one dog green dog bus one bus soup green sort sun red green sort'
                ' soup red one bus bus red one one green sun bus dog one sort sort one sun dog one dog bus'
            ), {"a": {"type": "noul", "instructions": "Is help requested?"},
                "b": {"type": "choice", "instructions": "Which color is mentioned?",
                      "criteria": {"blue": "Blue", "red": "Red"}}}),
            (128, (
                'Hello. green bus dog bus sort sun one sort sun sun sort dog sun bus green dog soup dog '
                'sort sort sun sun green bus bus bus bus dog sort dog sun one red sort bus sort bus green '
                'one one one green red green sun one sort dog red dog red red bus green sun red one bus '
                'dog sort bus sort sun green sun bus sort sort soup sun green soup bus bus sort sun red '
                'green red green soup sun dog dog bus bus sun one sun'
            ), {"c": {"type": "score", "instructions": "Rate urgency.",
                      "criteria": ["low", "medium", "high"]}}),
        ]
        with FastFlowD1(MODEL, RUNTIME) as model:
            for length, state, questions in cases:
                reference = model.decide_text_batch([state, "Control"], questions)[0]
                answer = model.decide(state, questions)
                self.assertEqual(model.last_timing["packed_tokens"], [length])
                self.assertEqual(answer, reference)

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
