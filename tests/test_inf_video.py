"""Unit tests for video inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from ultralytics import YOLO

import inf_video


class TestVideoInference(unittest.TestCase):
    def test_validate_video_file_missing_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            inf_video.validate_video_file(Path("/nonexistent_video.mp4"))

    def test_validate_video_file_unopenable_releases_capture_and_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            video = Path(tmpdir) / "bad.mp4"
            video.write_bytes(b"not a valid video")

            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = False
            with patch("inf_video.cv2.VideoCapture", return_value=fake_cap):
                with self.assertRaises(ValueError):
                    inf_video.validate_video_file(video)

            fake_cap.release.assert_called_once()

    def test_run_video_inference_invokes_predict_and_counts_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            weights = root / "best.pt"
            weights.write_bytes(b"weights")
            video = root / "clip.mp4"
            video.write_bytes(b"video")

            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_model = MagicMock()
            fake_model.predict.return_value = iter(["f1", "f2", "f3"])
            fake_cls = MagicMock(return_value=fake_model)

            with patch("inf_video.cv2.VideoCapture", return_value=fake_cap):
                frames = inf_video.run_video_inference(
                    model_path=weights,
                    video_path=video,
                    project_dir=root / "runs",
                    name="demo",
                    conf=0.6,
                    imgsz=1024,
                    save=True,
                    model_cls=fake_cls,
                )

            self.assertEqual(frames, 3)
            fake_cap.release.assert_called_once()
            fake_cls.assert_called_once_with(str(weights))
            fake_model.predict.assert_called_once_with(
                source=str(video),
                project=str(root / "runs"),
                name="demo",
                save=True,
                conf=0.6,
                imgsz=1024,
                exist_ok=True,
                stream=True,
            )

    def test_parse_args_defaults_and_save(self) -> None:
        default_args = inf_video.parse_args([])
        self.assertFalse(default_args.save)
        self.assertEqual(default_args.imgsz, 1024)

        save_args = inf_video.parse_args(["--save", "--conf", "0.4"])
        self.assertTrue(save_args.save)
        self.assertEqual(save_args.conf, 0.4)

    @unittest.skipUnless(inf_video.DEFAULT_MODEL_PATH.is_file(), "best.pt weights not present")
    def test_best_pt_loads_visdrone_classes(self) -> None:
        model = YOLO(str(inf_video.DEFAULT_MODEL_PATH))
        self.assertEqual(model.task, "detect")
        self.assertEqual(len(model.names), 10)


if __name__ == "__main__":
    unittest.main()
