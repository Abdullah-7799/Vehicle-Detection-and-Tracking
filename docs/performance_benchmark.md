# Performance benchmark notes

## Selected configuration

- Model: YOLO26-Small (`yolo26s.pt`)
- Input size: 320 × 320
- Tracker: ByteTrack
- Confidence: 0.35
- IoU: 0.50

## Important interpretation notes

- `track_total` includes the complete Ultralytics tracking call: inference,
  post-processing, and ByteTrack processing.
- `overall_fps` includes video reading, model/tracker processing, annotation,
  output writing, and display.
- Unique Track ID count is not a direct measure of detection or tracking
  accuracy. Inspect missed detections, ID switches, and track fragmentation
  on the same video when comparing configurations.

Record future benchmark runs here, including hardware, operating system,
input video, model, image size, display mode, elapsed time, and visual
tracking-quality observations.
