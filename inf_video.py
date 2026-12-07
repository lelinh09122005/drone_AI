"""Video inference script for the Drone AI object detection model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from detect_utils import validate_inference_params

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "best.pt"
DEFAULT_VIDEO_PATH = (
    BASE_DIR / "data_drone" / "Royalty-Free 4K Drone Footage - City Traffic - No Copyright.mp4"
)
DEFAULT_PROJECT_DIR = BASE_DIR / "runs" / "detect"


def validate_video_file(video_path: Path) -> None:
    """Verify that video_path exists and can be opened by OpenCV."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
    finally:
        cap.release()


def run_video_inference(
    model_path: Path = DEFAULT_MODEL_PATH,
    video_path: Path = DEFAULT_VIDEO_PATH,
    project_dir: Path = DEFAULT_PROJECT_DIR,
    name: str = "predict",
    conf: float = 0.5,
    imgsz: int = 1024,
    save: bool = False,
    model_cls: Any = YOLO,
    validate_video: bool = True,
) -> int:
    """Run YOLO inference on a video file and return processed frame count."""
    validate_inference_params(model_path=model_path, conf=conf, imgsz=imgsz)

    if validate_video:
        validate_video_file(video_path)
    elif not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    model = model_cls(str(model_path))
    results = model.predict(
        source=str(video_path),
        project=str(project_dir),
        name=name,
        save=save,
        conf=conf,
        imgsz=imgsz,
        exist_ok=True,
        stream=True,
    )
    return sum(1 for _ in results)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for video inference."""
    parser = argparse.ArgumentParser(description="Run Drone AI detection on a video file.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to YOLO .pt weights.")
    parser.add_argument("--source", type=Path, default=DEFAULT_VIDEO_PATH, help="Path to input video file.")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR, help="Root output directory.")
    parser.add_argument("--name", type=str, default="predict", help="Output subdirectory name.")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold in [0, 1].")
    parser.add_argument("--imgsz", type=int, default=1024, help="Inference image size.")
    parser.add_argument("--save", action="store_true", help="Save annotated output video.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for video inference."""
    args = parse_args(argv)
    frames = run_video_inference(
        model_path=args.model,
        video_path=args.source,
        project_dir=args.project,
        name=args.name,
        conf=args.conf,
        imgsz=args.imgsz,
        save=args.save,
    )
    print(f"Processed {frames} frame(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
