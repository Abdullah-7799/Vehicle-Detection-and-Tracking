"""Vehicle detection and tracking with YOLO26-Small and ByteTrack."""
from __future__ import annotations

import csv
import time
from collections import Counter, deque
from pathlib import Path
from typing import Optional

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

# Ultralytics downloads yolo26s.pt automatically if it is not available locally.
MODEL_NAME = "yolo26s.pt"
IMAGE_SIZE = 320
CONFIDENCE = 0.35
IOU = 0.50
TRACKER = "bytetrack.yaml"
VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".m4v",
    ".mpeg", ".mpg", ".wmv", ".webm",
}
CLASS_LABELS = {
    "car": "Car",
    "motorcycle": "Motorcycle",
    "bus": "Bus",
    "truck": "Truck",
}
PROFILE_WINDOW = 100
PROFILE_EVERY = 100

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE = 0 if CUDA_AVAILABLE else "cpu"
TORCH_DEVICE = "cuda:0" if CUDA_AVAILABLE else "cpu"


def sync_device() -> None:
    """Wait for queued CUDA work so profiling measurements are meaningful."""
    if CUDA_AVAILABLE:
        torch.cuda.synchronize()


def find_videos() -> list[Path]:
    """Find supported videos directly inside data/, in filename order."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(
        (p for p in DATA_DIR.iterdir()
         if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )


def create_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    safe_fps = fps if fps and fps > 0.1 else 25.0
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), safe_fps, size
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {path}")
    return writer


def draw_dashboard(
    frame,
    frame_number: int,
    fps: float,
    current_counts: Counter,
    unique_tracks: set[tuple[int, str]],
) -> None:
    """Draw a compact information panel on the annotated frame."""
    total_now = sum(current_counts.values())
    lines = [
        f"Frame: {frame_number}   FPS: {fps:.1f}   Vehicles: {total_now}",
        "Current: " + " | ".join(
            f"{name}: {current_counts.get(name, 0)}"
            for name in CLASS_LABELS.values()
        ),
        f"Unique tracked vehicles: {len(unique_tracks)}",
        f"Model: YOLO26-S | Input: {IMAGE_SIZE}",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    pad_x, pad_y, gap = 10, 8, 7
    sizes = [cv2.getTextSize(s, font, scale, thickness)[0] for s in lines]
    text_w = max(w for w, _ in sizes)
    text_h = max(h for _, h in sizes)

    frame_h, frame_w = frame.shape[:2]
    panel_w = min(text_w + 2 * pad_x, max(1, frame_w - 24))
    panel_h = min(2 * pad_y + len(lines) * text_h + (len(lines) - 1) * gap,
                  max(1, frame_h - 24))
    x1, y1 = 12, 12
    x2, y2 = min(frame_w - 1, x1 + panel_w), min(frame_h - 1, y1 + panel_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 24, 32), -1)
    cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)

    y = y1 + pad_y + text_h
    for line in lines:
        cv2.putText(frame, line, (x1 + pad_x, y), font, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
        y += text_h + gap


def print_profile(frame_number: int, samples: dict[str, deque[float]]) -> None:
    print(f"\n[PROFILE] Frame {frame_number} | rolling last {PROFILE_WINDOW} frames")
    for name, values in samples.items():
        if values:
            avg_ms = sum(values) / len(values)
            max_ms = max(values)
            print(f"  {name:<19}: avg {avg_ms:7.2f} ms | max {max_ms:7.2f} ms")

    loop_avg = sum(samples["loop_total"]) / max(1, len(samples["loop_total"]))
    print(f"  {'estimated_loop_fps':<19}: {1000.0 / loop_avg:7.2f}")
    if CUDA_AVAILABLE:
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        print(f"  CUDA memory: allocated {allocated:.1f} MiB | reserved {reserved:.1f} MiB")


def process_video(model: YOLO, video_path: Path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[SKIP] Cannot open video: {video_path.name}")
        return {
            "video": video_path.name, "status": "failed to open",
            "frames": 0, "unique_tracks": 0,
        }

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        print(f"[SKIP] Invalid video dimensions: {video_path.name}")
        return {
            "video": video_path.name, "status": "invalid video",
            "frames": 0, "unique_tracks": 0,
        }

    out_path = OUTPUT_DIR / f"{video_path.stem}_tracked.mp4"
    writer: Optional[cv2.VideoWriter] = None
    frame_number = 0
    unique_tracks: set[tuple[int, str]] = set()
    started = time.perf_counter()
    paused = False
    last_frame = None
    interrupted = False

    stage_names = (
        "read", "track_total", "plot", "extract_results",
        "dashboard", "write", "display_wait", "loop_total",
    )
    samples = {name: deque(maxlen=PROFILE_WINDOW) for name in stage_names}

    print(
        f"\n[START] {video_path.name} "
        f"({width}x{height}, {source_fps:.2f} FPS, {total_frames} frames)"
    )
    print(
        f"Model: {MODEL_NAME} | input: {IMAGE_SIZE} | device: "
        f"{'CUDA:0' if CUDA_AVAILABLE else 'CPU'}"
    )
    print("Controls: SPACE=pause/resume | N=skip this video | Q=quit all | S=save screenshot")

    try:
        while True:
            loop_start = time.perf_counter()
            if not paused:
                read_start = time.perf_counter()
                ok, frame = cap.read()
                samples["read"].append((time.perf_counter() - read_start) * 1000)
                if not ok:
                    break

                frame_number += 1

                sync_device()
                track_start = time.perf_counter()
                result = model.track(
                    frame,
                    persist=True,
                    tracker=TRACKER,
                    classes=VEHICLE_CLASSES,
                    conf=CONFIDENCE,
                    iou=IOU,
                    imgsz=IMAGE_SIZE,
                    device=DEVICE,
                    verbose=False,
                )[0]
                sync_device()
                samples["track_total"].append((time.perf_counter() - track_start) * 1000)

                plot_start = time.perf_counter()
                annotated = result.plot()
                samples["plot"].append((time.perf_counter() - plot_start) * 1000)

                extract_start = time.perf_counter()
                current_counts: Counter = Counter()
                if result.boxes is not None and len(result.boxes) > 0:
                    ids = result.boxes.id
                    classes = result.boxes.cls.int().cpu().tolist()
                    track_ids = (
                        ids.int().cpu().tolist()
                        if ids is not None else [None] * len(classes)
                    )
                    for class_id, track_id in zip(classes, track_ids):
                        class_name = model.names.get(class_id, str(class_id))
                        display_name = CLASS_LABELS.get(class_name, class_name.title())
                        current_counts[display_name] += 1
                        if track_id is not None:
                            unique_tracks.add((int(track_id), display_name))
                samples["extract_results"].append(
                    (time.perf_counter() - extract_start) * 1000
                )

                dashboard_start = time.perf_counter()
                elapsed_frame = time.perf_counter() - loop_start
                live_fps = 1.0 / elapsed_frame if elapsed_frame > 0 else 0.0
                draw_dashboard(
                    annotated, frame_number, live_fps, current_counts, unique_tracks
                )
                samples["dashboard"].append(
                    (time.perf_counter() - dashboard_start) * 1000
                )

                if writer is None:
                    writer = create_writer(out_path, source_fps, (width, height))
                write_start = time.perf_counter()
                writer.write(annotated)
                samples["write"].append((time.perf_counter() - write_start) * 1000)
                last_frame = annotated

                if frame_number % PROFILE_EVERY == 0:
                    print_profile(frame_number, samples)

            display_start = time.perf_counter()
            if last_frame is not None:
                cv2.imshow("Vehicle Detection & Tracking", last_frame)
            key = cv2.waitKey(20 if paused else 1) & 0xFF
            samples["display_wait"].append(
                (time.perf_counter() - display_start) * 1000
            )
            samples["loop_total"].append(
                (time.perf_counter() - loop_start) * 1000
            )

            if key in (ord("q"), ord("Q")):
                interrupted = True
                break
            if key in (ord("n"), ord("N")):
                print(f"[SKIP] User skipped {video_path.name}")
                break
            if key == 32:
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
    overall_fps = frame_number / duration if duration > 0 else 0.0
    status = "interrupted" if interrupted else (
        "completed" if frame_number >= total_frames or total_frames <= 0 else "stopped"
    )
    print(
        f"\n[DONE] {video_path.name}: {frame_number} frames, "
        f"{len(unique_tracks)} unique tracked IDs"
    )
    print(
        f"       Output: {out_path.relative_to(ROOT)} | "
        f"elapsed: {duration:.1f}s | overall FPS: {overall_fps:.2f}"
    )

    if CUDA_AVAILABLE:
        peak_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        peak_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        print(
            f"       CUDA peak memory: allocated {peak_allocated:.1f} MiB | "
            f"reserved {peak_reserved:.1f} MiB"
        )
        torch.cuda.reset_peak_memory_stats()

    return {
        "video": video_path.name,
        "status": status,
        "frames": frame_number,
        "elapsed_seconds": round(duration, 2),
        "overall_fps": round(overall_fps, 2),
        "unique_tracks": len(unique_tracks),
        "car_tracks": sum(1 for _, c in unique_tracks if c == "Car"),
        "motorcycle_tracks": sum(1 for _, c in unique_tracks if c == "Motorcycle"),
        "bus_tracks": sum(1 for _, c in unique_tracks if c == "Bus"),
        "truck_tracks": sum(1 for _, c in unique_tracks if c == "Truck"),
        "output": str(out_path.relative_to(ROOT)) if writer is not None else "",
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    videos = find_videos()
    if not videos:
        print(f"No supported video files found in: {DATA_DIR}")
        print("Copy one or more videos into data/ and run again.")
        return

    print(f"Found {len(videos)} video(s) in data/:")
    for video in videos:
        print(f"  - {video.name}")

    print(f"\nLoading {MODEL_NAME}. The first run may download the weights.")
    print(f"Selected device: {'CUDA:0' if CUDA_AVAILABLE else 'CPU'}")
    model = YOLO(MODEL_NAME)
    model.to(TORCH_DEVICE)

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
