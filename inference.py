"""Batch image inference script for the Drone AI object detection model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from detect_utils import validate_inference_params

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "best.pt"
DEFAULT_SOURCE_DIR = BASE_DIR / "test"
DEFAULT_PROJECT_DIR = BASE_DIR
DEFAULT_OUTPUT_NAME = "test_inference"


def find_images(source_dir: Path, pattern: str = "*.jpg") -> list[Path]:
    """Return sorted image paths matching pattern inside source_dir."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source image directory not found: {source_dir}")
    return sorted(p for p in source_dir.glob(pattern) if p.is_file())


def run_image_inference(
    model_path: Path = DEFAULT_MODEL_PATH,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    project_dir: Path = DEFAULT_PROJECT_DIR,
    name: str = DEFAULT_OUTPUT_NAME,
    conf: float = 0.5,
    imgsz: int = 1024,
    save: bool = True,
    pattern: str = "*.jpg",
    model_cls: Any = YOLO,
) -> int:
    """Run YOLO inference on images in source_dir and return processed count."""
    validate_inference_params(model_path=model_path, conf=conf, imgsz=imgsz)

    image_paths = find_images(source_dir, pattern=pattern)
    if not image_paths:
        return 0

    model = model_cls(str(model_path))
    results = model.predict(
        source=[str(path) for path in image_paths],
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
    """Parse CLI arguments for image inference."""
    parser = argparse.ArgumentParser(description="Run Drone AI detection on a folder of images.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to YOLO .pt weights.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_DIR, help="Directory containing input images.")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR, help="Root output directory.")
    parser.add_argument("--name", type=str, default=DEFAULT_OUTPUT_NAME, help="Output subdirectory name.")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold in [0, 1].")
    parser.add_argument("--imgsz", type=int, default=1024, help="Inference image size.")
    parser.add_argument("--pattern", type=str, default="*.jpg", help="Glob pattern for input images.")
    parser.add_argument("--no-save", action="store_true", help="Disable saving annotated output images.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for image inference."""
    args = parse_args(argv)
    count = run_image_inference(
        model_path=args.model,
        source_dir=args.source,
        project_dir=args.project,
        name=args.name,
        conf=args.conf,
        imgsz=args.imgsz,
        save=not args.no_save,
        pattern=args.pattern,
    )
    print(f"Processed {count} image(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
