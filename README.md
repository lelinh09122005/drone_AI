# Drone AI — Object Detection

Inference toolkit for detecting aerial traffic and pedestrians from drone imagery and video using a fine-tuned YOLO (`yolo26n`) model trained on VisDrone (10 classes).

## Model Summary (`best.pt`)

- **Architecture:** `yolo26n` (`nc=10`)
- **Input size (training):** `1024x1024`, 50 epochs
- **Classes:** `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`
- **Validation metrics recorded in checkpoint:**
  - Precision(B): `0.52467`
  - Recall(B): `0.40957`
  - mAP50(B): `0.41937`
  - mAP50-95(B): `0.24685`

## Project Structure

```text
.
├── detect_utils.py     # Shared parameter validation helpers
├── inference.py        # Batch image inference CLI
├── inf_video.py        # Video inference CLI
├── tests/              # Automated unit tests
├── pyproject.toml      # Project metadata and pytest configuration
├── requirements.txt    # Runtime dependencies
└── best.pt             # Trained YOLO weights (git-ignored)
```

## Setup

Using the existing virtual environment or creating a new one:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the trained weights file at `./best.pt` (or pass `--model /path/to/best.pt`).

## Usage

### Image Inference

Run inference on all `.jpg` files in `test/` and save annotated images to `test_inference/`:

```bash
./venv/bin/python inference.py
```

With custom options:

```bash
./venv/bin/python inference.py --model best.pt --source test --name test_inference --conf 0.5 --imgsz 1024
```

### Video Inference

Run inference on a drone video (add `--save` to write the annotated output video under `runs/detect/predict/`):

```bash
./venv/bin/python inf_video.py --save
```

With a custom video path:

```bash
./venv/bin/python inf_video.py --source "data_drone/Royalty-Free 4K Drone Footage - City Traffic - No Copyright.mp4" --conf 0.5 --imgsz 1024 --save
```

## Running Tests

Run the automated test suite with Python's built-in `unittest` runner:

```bash
./venv/bin/python -m unittest discover -s tests -v
```

Or with `pytest` if installed:

```bash
pytest
```
