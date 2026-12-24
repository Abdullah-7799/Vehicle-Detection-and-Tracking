# Vehicle Detection & Tracking — YOLO26-Small

<<<<<<< HEAD
A video-based vehicle detection and multi-object tracking project built with
**Ultralytics YOLO26-Small** and **ByteTrack**.

## Current default configuration

| Setting | Value |
|---|---|
| Detection model | YOLO26-Small (`yolo26s.pt`) |
| Model input size | 320 × 320 |
| Tracker | ByteTrack |
| Confidence threshold | 0.35 |
| IoU threshold | 0.50 |
| Classes | Car, motorcycle, bus, truck |
| Device | CUDA GPU when available; otherwise CPU |

The project uses the standard Ultralytics `yolo26s.pt` checkpoint. The weights
are not included in this repository/ZIP. On first run, Ultralytics downloads
the checkpoint if it is not already available in its cache. An internet
connection is therefore required for the first model download.

## Features

- Automatically discovers supported video files placed directly in `data/`.
=======
A video-based computer vision project using a pretrained YOLO26 model and ByteTrack. No custom model training is required.

## Features

- Automatically discovers **all supported video files** placed directly in `data/`.
- Downloads the pretrained `yolo26n.pt` weights automatically on first run when they are not already cached by Ultralytics.
>>>>>>> 6e5003909b654c859c85d942b05da7905ea1e11a
- Detects cars, motorcycles, buses, and trucks (COCO classes).
- Tracks vehicles across frames using ByteTrack.
- Displays bounding boxes, tracker IDs, current vehicle counts, frame number,
  and live FPS.
- Saves an annotated MP4 for each processed input video in `outputs/`.
- Writes a batch summary to `outputs/processing_summary.csv`.
- Prints rolling performance profiles every 100 processed frames, including
  video reading, tracking, plotting, dashboard drawing, writing, and loop time.
- Uses CUDA when PyTorch detects a compatible NVIDIA GPU; falls back to CPU.

> Tracker IDs are temporary tracking identities, not guaranteed permanent
> real-world vehicle identities. Occlusion, missed detections, similar-looking
> vehicles, and tracker re-association can still cause ID switches or new IDs.

## Project structure

```text
Vehicle-Detection-and-Tracking-YOLO26-Small/
├── app_rt.py
├── config/
│   ├── config.yaml
│   └── config_rt.yaml
├── data/                 # Place input videos here (not committed)
├── docs/
│   └── performance_benchmark.md
├── models/               # Optional local model weights (not committed)
├── outputs/              # Generated videos and CSV reports (not committed)
├── utils/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Python 3.10–3.12 is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### PyTorch and NVIDIA GPU

For NVIDIA GPU acceleration, install a PyTorch build compatible with the
CUDA driver/runtime on your system. Check the official PyTorch installation
instructions if the default dependency installation does not provide a
working CUDA-enabled build.

Verify GPU availability:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Run

1. Put one or more supported videos directly inside `data/`.
2. Run:

   ```bash
   python app_rt.py
   ```

3. On first run, Ultralytics may download `yolo26s.pt`.
4. Annotated videos and `processing_summary.csv` are saved in `outputs/`.

Supported video extensions: `.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v`, `.mpeg`,
`.mpg`, `.wmv`, and `.webm`.

## Keyboard controls

- `SPACE`: pause/resume the current video
- `N`: skip the current video and continue with the next one
- `S`: save a screenshot of the current annotated frame
- `Q`: stop the batch and exit

## Performance profiling

The application prints a rolling profile every 100 frames. `track_total`
measures the complete `model.track()` call, including model inference,
post-processing, and tracker work; it is not neural-network inference time
alone. The overall FPS includes reading, annotation, output writing, and
display.

For meaningful comparisons, use the same video, machine, model settings,
and display mode. Unique tracker-ID count is not an accuracy metric.

## Notes

- Videos are discovered directly inside `data/`, not recursively in nested
  folders.
- The default 320 input size is the configuration selected from the latest
  project tests. Different cameras and object sizes may require re-evaluation.
- This is a general vehicle detection and tracking application. Accurate
  speed estimation or lane-specific counting requires additional camera
  calibration and scene-specific configuration.
