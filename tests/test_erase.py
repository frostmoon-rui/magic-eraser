"""Offline unit tests for the Magic Eraser CLI (torch is mocked, no model download)."""

import contextlib
import hashlib
import io
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
from PIL import Image

import erase


class FakeTensor:
    """Minimal tensor stand-in that carries a numpy array through the chain."""

    def __init__(self, arr):
        self.arr = arr

    def permute(self, *dims):
        return FakeTensor(np.transpose(self.arr, dims))

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.arr, dim))

    def float(self):
        return self

    def div(self, other):
        return self

    def clamp(self, low, high):
        return self

    def mul(self, other):
        return self

    def round(self):
        return self

    def byte(self):
        return self

    def __getitem__(self, item):
        return FakeTensor(self.arr[item])

    def numpy(self):
        return self.arr.astype("uint8")


class FakeModel:
    """Callable model that fills the whole canvas with one constant."""

    def __init__(self, fill=77):
        self.fill = fill
        self.received_image_shape = None
        self.received_mask_shape = None

    def eval(self):
        return self

    def __call__(self, image_tensor, mask_tensor):
        self.received_image_shape = image_tensor.arr.shape
        self.received_mask_shape = mask_tensor.arr.shape
        height, width = self.received_mask_shape[2:4]
        return FakeTensor(np.full((1, 3, height, width), float(self.fill),
                                  dtype=np.float32))


class FakeJit:
    def __init__(self, torch_module):
        self.torch_module = torch_module
        self.loaded_path = None
        self.map_location = None

    def load(self, path, map_location=None):
        self.loaded_path = path
        self.map_location = map_location
        return self.torch_module.model


class FakeTorch(types.ModuleType):
    def __init__(self, fill=77):
        super().__init__("torch")
        self.fill = fill
        self.model = FakeModel(fill)
        self.jit = FakeJit(self)

    def inference_mode(self):
        return contextlib.nullcontext()

    def from_numpy(self, arr):
        return FakeTensor(arr)


def make_model_file(path, content=b"offline fake checkpoint"):
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


class EraseTests(unittest.TestCase):
    """Validation and success-path behavior of erase.erase."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "input.png"
        self.mask = self.root / "mask.png"
        self.model = self.root / "big-lama.pt"
        self.output = self.root / "repaired.png"
        image = np.zeros((6, 10, 3), dtype=np.uint8)
        image[:3, :, :] = (255, 0, 0)
        image[3:, :, :] = (0, 0, 255)
        Image.fromarray(image).save(self.image)
        selection = np.zeros((6, 10), dtype=np.uint8)
        selection[:3, :5] = 255
        Image.fromarray(selection).save(self.mask)
        self.fake_digest = make_model_file(self.model)

    def run_erase(self, **kwargs):
        return erase.erase(
            kwargs.get("image_path", self.image),
            kwargs.get("mask_path", self.mask),
            kwargs.get("model_path", self.model),
            kwargs.get("output", self.output),
        )

    def test_rejects_non_png_suffix(self):
        with unittest.mock.patch.dict(sys.modules, {"torch": FakeTorch()}):
            with self.assertRaisesRegex(ValueError, "Choose a new PNG output file"):
                self.run_erase(output=self.root / "repaired.jpg")

    def test_rejects_existing_output(self):
        self.output.write_bytes(b"already there")
        with unittest.mock.patch.dict(sys.modules, {"torch": FakeTorch()}):
            with self.assertRaisesRegex(ValueError, "Choose a new PNG output file"):
                self.run_erase()

    def test_rejects_model_sha256_mismatch(self):
        with unittest.mock.patch.dict(sys.modules, {"torch": FakeTorch()}):
            with self.assertRaisesRegex(ValueError, "does not match the published"):
                self.run_erase()

    def test_rejects_more_than_four_megapixels(self):
        big = self.root / "big.png"
        Image.fromarray(np.zeros((2000, 2100, 3), dtype=np.uint8)).save(big)
        with unittest.mock.patch.dict(sys.modules, {"torch": FakeTorch()}):
            with unittest.mock.patch.object(erase, "MODEL_SHA256", self.fake_digest):
                with self.assertRaisesRegex(ValueError, "at most four megapixels"):
                    self.run_erase(image_path=big)

    def test_rejects_mask_size_mismatch(self):
        small = self.root / "small-mask.png"
        Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(small)
        with unittest.mock.patch.dict(sys.modules, {"torch": FakeTorch()}):
            with unittest.mock.patch.object(erase, "MODEL_SHA256", self.fake_digest):
                with self.assertRaisesRegex(ValueError, "mask must match the image"):
                    self.run_erase(mask_path=small)

    def test_rejects_all_black_mask(self):
        black = self.root / "black-mask.png"
        Image.fromarray(np.zeros((6, 10), dtype=np.uint8)).save(black)
        with unittest.mock.patch.dict(sys.modules, {"torch": FakeTorch()}):
            with unittest.mock.patch.object(erase, "MODEL_SHA256", self.fake_digest):
                with self.assertRaisesRegex(ValueError, "at least one white pixel"):
                    self.run_erase(mask_path=black)

    def test_success_pads_edges_and_preserves_unmasked_pixels(self):
        fake_torch = FakeTorch(fill=77)
        with unittest.mock.patch.dict(sys.modules, {"torch": fake_torch}):
            with unittest.mock.patch.object(erase, "MODEL_SHA256", self.fake_digest):
                self.run_erase()
        self.assertTrue(self.output.is_file())
        with Image.open(self.output) as repaired:
            self.assertEqual(repaired.format, "PNG")
            self.assertEqual(repaired.mode, "RGB")
            self.assertEqual(repaired.size, (10, 6))
            result = np.asarray(repaired)
        self.assertEqual(fake_torch.model.received_image_shape, (1, 3, 8, 16))
        self.assertEqual(fake_torch.model.received_mask_shape, (1, 1, 8, 16))
        padded_height, padded_width = fake_torch.model.received_image_shape[2:]
        self.assertEqual(padded_height % 8, 0)
        self.assertEqual(padded_width % 8, 0)
        self.assertGreaterEqual(padded_height, 6)
        self.assertGreaterEqual(padded_width, 10)
        self.assertEqual(fake_torch.jit.loaded_path, str(self.model))
        self.assertEqual(fake_torch.jit.map_location, "cpu")
        np.testing.assert_array_equal(result[:3, :5], np.full((3, 5, 3), 77, dtype=np.uint8))
        np.testing.assert_array_equal(result[:3, 5:], np.full((3, 5, 3), (255, 0, 0), dtype=np.uint8))
        np.testing.assert_array_equal(result[3:, :], np.full((3, 10, 3), (0, 0, 255), dtype=np.uint8))

class CliTests(unittest.TestCase):
    """erase.main must exit with code 1 and a clear message on failure."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "input.png"
        self.mask = self.root / "mask.png"
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(self.image)
        Image.fromarray(np.full((4, 4), 255, dtype=np.uint8)).save(self.mask)
        self.model = self.root / "big-lama.pt"
        self.model.write_bytes(b"placeholder")

    def invoke_cli(self, argv):
        stderr = io.StringIO()
        with unittest.mock.patch.dict(sys.modules, {"torch": FakeTorch()}), \
                unittest.mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                erase.main()
        return caught.exception.code, stderr.getvalue()

    def test_cli_validation_failure_exits_1(self):
        code, stderr = self.invoke_cli([
            "erase.py", str(self.image), str(self.mask),
            "--model", str(self.model), "--output", str(self.root / "out.jpg"),
        ])
        self.assertEqual(code, 1)
        self.assertIn("Inpainting failed", stderr)
        self.assertIn("Choose a new PNG output file", stderr)


if __name__ == "__main__":
    unittest.main()
