# app_rt_simple_fps.py - Simplified version with FPS counter
import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time
from pathlib import Path

project_root = Path(__file__).parent

def main_simple():
    # Load model
    model = YOLO(r'e:\Project\Embedded\embedded-vision-presentation\models\yolov8s.pt')
    
    # Video file
    video_path = project_root / 'data' / 'carsample.mp4'
    cap = cv2.VideoCapture(str(video_path))
    
    # FPS calculation variables
    prev_time = 0
    fps = 0
    frame_count = 0
    total_processing_time = 0
    paused = False
    
    print("Controls:")
    print("  SPACE or P = Pause/Play")
    print("  ESC = Save screenshot and exit")
    print("  Q = Quit without saving")
    print("-" * 40)
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached.")
                break
            
            frame_count += 1
            
            # Start timer for processing time
            start_time = time.time()
            
            # Process frame
            results = model(frame, conf=0.5, verbose=False)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            total_processing_time += processing_time
            
            # Calculate FPS
            current_time = time.time()
            fps = 1.0 / (current_time - prev_time) if prev_time > 0 else 0
            prev_time = current_time
            
            if len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    # Draw boxes directly
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        cls_id = int(box.cls[0].cpu().numpy())
                        
                        if conf > 0.5:
                            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                            label = f"{model.names[cls_id]}: {conf:.2f}"
                            cv2.putText(frame, label, (int(x1), int(y1-10)), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Add frame info on top left
            y_offset = 30
            line_height = 25
            
            # Frame number
            cv2.putText(frame, f"Frame: {frame_count}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += line_height
            
            # Current FPS (real-time)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += line_height
            
            # Processing time per frame
            cv2.putText(frame, f"Process: {processing_time*1000:.1f}ms", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += line_height
            
            # Average FPS
            avg_fps = frame_count / total_processing_time if total_processing_time > 0 else 0
            cv2.putText(frame, f"Avg FPS: {avg_fps:.1f}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += line_height
            
            # Detections count
            if len(results) > 0 and results[0].boxes is not None:
                detections = len(results[0].boxes)
                cv2.putText(frame, f"Detections: {detections}", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_offset += line_height
            
            # Model info
            cv2.putText(frame, f"Model: YOLOv8s", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Pause status on top right
            if paused:
                cv2.putText(frame, "PAUSED", (frame.shape[1] - 150, 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        
        # Display
        cv2.imshow('Vehicle Detection - YOLOv8', frame)
        
        # Key handling
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('p') or key == 32:  # 'p' or SPACE
            paused = not paused
            if paused:
                print(f"Paused at frame {frame_count}")
            else:
                print(f"Resumed from frame {frame_count}")
            cv2.waitKey(0)
        elif key == ord('q'):  # 'q' to quit without saving
            print("Q pressed - quitting without saving")
            break
        elif key == 27:  # ESC to save and quit
            filename = f'screenshot_{int(time.time())}.jpg'
            cv2.imwrite(filename, frame)
            print(f"ESC pressed - screenshot saved as '{filename}'")
            print("Quitting...")
            break
        
        # Print progress every 100 frames
        if frame_count % 100 == 0 and not paused:
            print(f"Processed {frame_count} frames | Current FPS: {fps:.1f} | Avg FPS: {avg_fps:.1f}")
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    # Print final statistics
    print("\n" + "="*50)
    print("PROCESSING STATISTICS")
    print("="*50)
    print(f"Total frames processed: {frame_count}")
    if total_processing_time > 0:
        print(f"Total processing time: {total_processing_time:.2f} seconds")
        print(f"Average FPS: {frame_count/total_processing_time:.1f}")
        print(f"Average processing time per frame: {total_processing_time/frame_count*1000:.1f} ms")
    print("="*50)
    print("Done!")

if __name__ == "__main__":
    main_simple()