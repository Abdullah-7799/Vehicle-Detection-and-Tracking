# Vehicle Detection & Tracking System

A video-based computer vision project using a pretrained YOLO26 model and ByteTrack. No custom model training is required.

## Features

- Automatically discovers **all supported video files** placed directly in `data/`.
- Downloads the pretrained `yolo26n.pt` weights automatically on first run when they are not already cached by Ultralytics.
- Detects cars, motorcycles, buses, and trucks (COCO classes).
- Tracks detected vehicles across frames and displays tracker IDs with bounding boxes.
- Shows frame number, live FPS, current vehicle counts, and unique tracked IDs.
- Saves an annotated MP4 for each processed input video in `outputs/`.
- Writes a batch summary to `outputs/processing_summary.csv`.

> Tracking IDs are tracker identities, not guaranteed permanent real-world identities. The unique-ID totals are useful estimates and can be affected by occlusion, camera cuts, or tracker ID reuse.

## Project structure

```text
car-detection-master/
├── app_rt.py
├── data/                 # Put one or more input videos here
├── outputs/              # Annotated videos, screenshots, CSV summary
├── config/
├── utils/
├── requirements.txt
└── README.md
```

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

1. Copy any number of videos into the `data/` folder. Supported extensions: `.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v`, `.mpeg`, `.mpg`, `.wmv`, and `.webm`.
2. Run:

   ```bash
   python app_rt.py
   ```

3. The application processes each video in filename order. The first run may download `yolov8s.pt` automatically; an internet connection is needed for this initial download unless the weights are already cached.
4. Find annotated videos and the CSV report in `outputs/`.

## Keyboard controls

- `SPACE`: pause/resume the current video
- `N`: skip the current video and continue with the next one
- `S`: save a screenshot of the current annotated frame
- `Q`: stop the batch and exit

## Notes and current scope

- Videos are discovered directly inside `data/` (not recursively in nested folders).
- The camera view in the supplied highway example has opposing traffic flows separated by a central median. This version performs general vehicle detection and multi-object tracking on any input video.
- Per-lane counts and direction-specific line-crossing counts require calibrated lane polygons/counting lines for each camera viewpoint. They are intentionally not guessed from arbitrary videos.
- Output video names are based on input filenames, with `_tracked` appended.
