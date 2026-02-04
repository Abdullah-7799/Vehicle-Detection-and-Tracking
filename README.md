# Embedded Vision Project - Vehicle Detection System

A complete embedded vision system for real-time vehicle detection using YOLOv8.

## Features

- Real-time vehicle detection from video files
- Proper bounding box scaling for different video resolutions
- Performance monitoring with FPS display
- Interactive controls (pause, save frames, fast forward, rewind)
- Comprehensive logging and debugging

## Project Structure

embedded_vision_project/
├── app_rt.py # Main application
├── utils/
│ ├── preprocessing.py # Image preprocessing
│ ├── visualization.py # Bounding box drawing
│ └── logger.py # Logging configuration
├── models/
│ └── yolov8s.pt # YOLO model weights
├── data/
│ └── carsample.mp4 # Input video file
└── outputs/
└── screenshots/ # Saved frames

## Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

Usage
Place your video file in the data/ directory

Run the application:
```
bash
python app_rt.py
```

Controls
q - Quit application

p - Pause/Resume video

s - Save current frame

f - Fast forward 100 frames

r - Rewind 100 frames

d - Toggle debug mode

Model
Uses YOLOv8s model for optimal balance between speed and accuracy. The model automatically handles different input resolutions and properly scales bounding boxes back to original dimensions.

text

## 🎯 **Key Fixes in This Version:**