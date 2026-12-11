"""Batch vehicle detection and tracking for every video in the data folder."""
from __future__ import annotations

import csv
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
MODEL_NAME = "yolov8s.pt"  # Ultralytics downloads this checkpoint if it is missing.
CONFIDENCE = 0.35
IOU = 0.50
IMAGE_SIZE = 640
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpeg", ".mpg", ".wmv", ".webm"}
CLASS_LABELS = {"car": "Car", "motorcycle": "Motorcycle", "bus": "Bus", "truck": "Truck"}


def find_videos() -> list[Path]:
    """Return supported video files directly inside data/, in filename order."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        (p for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def output_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    safe_fps = fps if fps and fps > 0.1 else 25.0
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), safe_fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {path}")
    return writer


def draw_dashboard(frame, frame_number: int, fps: float, current_counts: Counter,
                   unique_tracks: set[tuple[int, str]]) -> None:
    """Draw a clean, readable dashboard without outlined/shadowed text."""
    total_now = sum(current_counts.values())
    lines = [
        f"Frame: {frame_number}   FPS: {fps:.1f}   Vehicles in frame: {total_now}",
        "Current: " + " | ".join(
            f"{name}: {current_counts.get(name, 0)}"
            for name in CLASS_LABELS.values()
        ),
        f"Unique tracked vehicles so far: {len(unique_tracks)}",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.58
    text_thickness = 1
    padding_x = 12
    padding_y = 10
    line_gap = 9

    text_sizes = [
        cv2.getTextSize(line, font, font_scale, text_thickness)[0]
        for line in lines
    ]
    panel_width = max(width for width, _ in text_sizes) + padding_x * 2
    line_height = max(height for _, height in text_sizes)
    panel_height = padding_y * 2 + len(lines) * line_height + (len(lines) - 1) * line_gap

    # Keep the panel inside the frame, even for unusually small videos.
    frame_h, frame_w = frame.shape[:2]
    panel_width = min(panel_width, max(1, frame_w - 16))
    panel_height = min(panel_height, max(1, frame_h - 16))
    x1, y1 = 12, 12
    x2 = min(frame_w - 1, x1 + panel_width)
    y2 = min(frame_h - 1, y1 + panel_height)

    # A subtle translucent panel improves contrast without adding text shadows.
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 24, 32), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

    y = y1 + padding_y + line_height
    for line in lines:
        cv2.putText(
            frame,
            line,
            (x1 + padding_x, y),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )
        y += line_height + line_gap


def process_video(model: YOLO, video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[SKIP] Cannot open video: {video_path.name}")
        return {"video": video_path.name, "status": "failed to open", "frames": 0, "unique_tracks": 0}

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        print(f"[SKIP] Invalid video dimensions: {video_path.name}")
        return {"video": video_path.name, "status": "invalid video", "frames": 0, "unique_tracks": 0}

    out_path = OUTPUT_DIR / f"{video_path.stem}_tracked.mp4"
    writer: Optional[cv2.VideoWriter] = None
    frame_number = 0
    unique_tracks: set[tuple[int, str]] = set()
    class_totals: Counter = Counter()
    started = time.perf_counter()
    paused = False
    last_frame = None

    print(f"\n[START] {video_path.name} ({width}x{height}, {source_fps:.2f} FPS, {total_frames} frames)")
    print("Controls: SPACE=pause/resume | N=skip this video | Q=quit all | S=save screenshot")

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_number += 1
                tick = time.perf_counter()

                # persist=True keeps tracker identities between consecutive frames.
                result = model.track(
                    frame, persist=True, tracker="bytetrack.yaml", classes=VEHICLE_CLASSES,
                    conf=CONFIDENCE, iou=IOU, imgsz=IMAGE_SIZE, verbose=False,
                )[0]
                annotated = result.plot()
                current_counts: Counter = Counter()

                if result.boxes is not None and len(result.boxes) > 0:
                    ids = result.boxes.id
                    classes = result.boxes.cls.int().cpu().tolist()
                    track_ids = ids.int().cpu().tolist() if ids is not None else [None] * len(classes)
                    for class_id, track_id in zip(classes, track_ids):
                        name = model.names.get(class_id, str(class_id))
                        display_name = CLASS_LABELS.get(name, name.title())
                        current_counts[display_name] += 1
                        if track_id is not None:
                            unique_tracks.add((int(track_id), display_name))

                class_totals.update(current_counts)
                elapsed = time.perf_counter() - tick
                live_fps = 1.0 / elapsed if elapsed > 0 else 0.0
                draw_dashboard(annotated, frame_number, live_fps, current_counts, unique_tracks)
                if writer is None:
                    writer = output_writer(out_path, source_fps, (width, height))
                writer.write(annotated)
                last_frame = annotated

            if last_frame is not None:
                cv2.imshow("Vehicle Detection & Tracking", last_frame)
            key = cv2.waitKey(20 if paused else 1) & 0xFF
            if key in (ord("q"), ord("Q")):
                return {"video": video_path.name, "status": "interrupted", "frames": frame_number,
                        "unique_tracks": len(unique_tracks), "output": str(out_path.relative_to(ROOT))}
            if key in (ord("n"), ord("N")):
                print(f"[SKIP] User skipped {video_path.name}")
                break
            if key == 32:  # Space
                paused = not paused
            if key in (ord("s"), ord("S")) and last_frame is not None:
                screenshot = OUTPUT_DIR / f"{video_path.stem}_frame_{frame_number}.jpg"
                cv2.imwrite(str(screenshot), last_frame)
                print(f"[SAVED] {screenshot.relative_to(ROOT)}")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    duration = time.perf_counter() - started
    status = "completed" if frame_number >= total_frames or total_frames <= 0 else "stopped"
    print(f"[DONE] {video_path.name}: {frame_number} frames, {len(unique_tracks)} unique tracked IDs")
    print(f"       Output: {out_path.relative_to(ROOT)} | elapsed: {duration:.1f}s")
    return {
        "video": video_path.name,
        "status": status,
        "frames": frame_number,
        "unique_tracks": len(unique_tracks),
        "car_tracks": sum(1 for _, c in unique_tracks if c == "Car"),
        "motorcycle_tracks": sum(1 for _, c in unique_tracks if c == "Motorcycle"),
        "bus_tracks": sum(1 for _, c in unique_tracks if c == "Bus"),
        "truck_tracks": sum(1 for _, c in unique_tracks if c == "Truck"),
        "output": str(out_path.relative_to(ROOT)),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = find_videos()
    if not videos:
        print(f"No supported videos found in: {DATA_DIR}")
        print("Copy one or more video files into the data folder and run again.")
        return

    print(f"Found {len(videos)} video(s) in data/:")
    for video in videos:
        print(f"  - {video.name}")
    print(f"\nLoading {MODEL_NAME}. On first run, Ultralytics may download the model weights.")
    model = YOLO(MODEL_NAME)

    summaries = []
    for index, video in enumerate(videos, start=1):
        print(f"\n=== Video {index}/{len(videos)} ===")
        summary = process_video(model, video)
        summaries.append(summary)
        if summary.get("status") == "interrupted":
            break

    report_path = OUTPUT_DIR / "processing_summary.csv"
    if summaries:
        fields = sorted({key for item in summaries for key in item})
        with report_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summaries)
        print(f"\nSummary saved: {report_path.relative_to(ROOT)}")
    print("All requested video processing finished.")


if __name__ == "__main__":
    main()
