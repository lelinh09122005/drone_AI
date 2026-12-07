"""Shared validation helpers for Drone AI inference scripts."""

from __future__ import annotations

from pathlib import Path


def validate_inference_params(model_path: Path, conf: float, imgsz: int) -> None:
    """Validate common YOLO model path and inference parameters."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {model_path}")
    if not 0.0 <= conf <= 1.0:
        raise ValueError(f"Confidence threshold must be between 0 and 1, got {conf}")
    if imgsz <= 0:
        raise ValueError(f"Image size must be positive, got {imgsz}")
