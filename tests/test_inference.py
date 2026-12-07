"""Unit tests for batch image inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import inference


class TestImageInference(unittest.TestCase):
    def test_find_images_missing_dir_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            inference.find_images(Path("/nonexistent_drone_test_dir"))

    def test_find_images_returns_sorted_matching_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "b.jpg").write_bytes(b"img")
            (root / "a.jpg").write_bytes(b"img")
            (root / "ignore.png").write_bytes(b"img")
            (root / "nested.jpg").mkdir()

            found = inference.find_images(root, pattern="*.jpg")
            self.assertEqual([p.name for p in found], ["a.jpg", "b.jpg"])

    def test_run_image_inference_empty_dir_skips_model_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            weights = root / "best.pt"
            weights.write_bytes(b"weights")
            source_dir = root / "empty"
            source_dir.mkdir()

            fake_cls = MagicMock()
            count = inference.run_image_inference(
                model_path=weights,
                source_dir=source_dir,
                project_dir=root,
                model_cls=fake_cls,
            )

            self.assertEqual(count, 0)
            fake_cls.assert_not_called()

    def test_run_image_inference_invokes_predict_with_expected_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            weights = root / "best.pt"
            weights.write_bytes(b"weights")
            source_dir = root / "images"
            source_dir.mkdir()
            img1 = source_dir / "01.jpg"
            img2 = source_dir / "02.jpg"
            img1.write_bytes(b"1")
            img2.write_bytes(b"2")

            fake_model = MagicMock()
            fake_model.predict.return_value = iter(["res1", "res2"])
            fake_cls = MagicMock(return_value=fake_model)

            count = inference.run_image_inference(
                model_path=weights,
                source_dir=source_dir,
                project_dir=root,
                name="out",
                conf=0.45,
                imgsz=1024,
                save=True,
                model_cls=fake_cls,
            )

            self.assertEqual(count, 2)
            fake_cls.assert_called_once_with(str(weights))
            fake_model.predict.assert_called_once_with(
                source=[str(img1), str(img2)],
                project=str(root),
                name="out",
                save=True,
                conf=0.45,
                imgsz=1024,
                exist_ok=True,
                stream=True,
            )

    def test_parse_args_no_save_flag(self) -> None:
        args = inference.parse_args(["--conf", "0.35", "--imgsz", "640", "--no-save"])
        self.assertEqual(args.conf, 0.35)
        self.assertEqual(args.imgsz, 640)
        self.assertTrue(args.no_save)


if __name__ == "__main__":
    unittest.main()
