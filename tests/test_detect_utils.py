"""Unit tests for shared inference validation helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from detect_utils import validate_inference_params


class TestValidateInferenceParams(unittest.TestCase):
    def test_valid_boundary_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            weights = Path(tmpdir) / "best.pt"
            weights.write_bytes(b"weights")

            validate_inference_params(weights, conf=0.0, imgsz=640)
            validate_inference_params(weights, conf=1.0, imgsz=1024)

    def test_missing_model_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "missing.pt"
            with self.assertRaises(FileNotFoundError):
                validate_inference_params(missing, conf=0.5, imgsz=1024)

    def test_invalid_conf_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            weights = Path(tmpdir) / "best.pt"
            weights.write_bytes(b"weights")

            for bad_conf in (-0.1, 1.01):
                with self.subTest(conf=bad_conf):
                    with self.assertRaises(ValueError):
                        validate_inference_params(weights, conf=bad_conf, imgsz=1024)

    def test_invalid_imgsz_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            weights = Path(tmpdir) / "best.pt"
            weights.write_bytes(b"weights")

            for bad_imgsz in (0, -640):
                with self.subTest(imgsz=bad_imgsz):
                    with self.assertRaises(ValueError):
                        validate_inference_params(weights, conf=0.5, imgsz=bad_imgsz)


if __name__ == "__main__":
    unittest.main()
