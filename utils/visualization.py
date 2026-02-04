# utils/visualization.py
import cv2
import numpy as np
import logging
from typing import List, Tuple, Dict, Any

class DetectionVisualizer:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def draw_detections(self, 
                       image: np.ndarray, 
                       boxes: np.ndarray, 
                       scores: np.ndarray, 
                       class_ids: np.ndarray,
                       class_names: List[str],
                       confidence_threshold: float = 0.5) -> np.ndarray:
        """
        Draw bounding boxes and labels on image with proper scaling
        """
        result_image = image.copy()
        
        # Define colors for different vehicle classes
        colors = {
            'car': (0, 255, 0),      # Green
            'truck': (255, 0, 0),    # Blue
            'bus': (255, 0, 255),    # Magenta
            'motorcycle': (255, 255, 0),  # Cyan
            'person': (0, 0, 255),   # Red
            'bicycle': (0, 255, 255), # Yellow
        }
        
        detection_count = 0
        
        for i, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
            if score < confidence_threshold:
                continue
                
            class_name = class_names[class_id]
            color = colors.get(class_name, (255, 255, 255))  # Default white
            
            # Box is in corner format [x1, y1, x2, y2]
            x1, y1, x2, y2 = box
            
            # Convert to integers
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Ensure coordinates are within image bounds
            x1 = max(0, min(x1, image.shape[1]))
            y1 = max(0, min(y1, image.shape[0]))
            x2 = max(0, min(x2, image.shape[1]))
            y2 = max(0, min(y2, image.shape[0]))
            
            # Skip invalid boxes
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            label = f"{class_name}: {score:.2f}"
            
            # Calculate text size
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw text background
            cv2.rectangle(result_image, 
                         (x1, y1 - text_height - baseline - 10),
                         (x1 + text_width, y1), 
                         color, 
                         -1)
            
            # Draw text
            cv2.putText(result_image, 
                       label, 
                       (x1, y1 - baseline - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, 
                       (255, 255, 255), 
                       2)
            
            detection_count += 1
            self.logger.debug(f"Drew box for {class_name} at ({x1},{y1})-({x2},{y2})")
        
        return result_image

    def print_detection_info(self, boxes: np.ndarray, scores: np.ndarray, 
                           class_ids: np.ndarray, class_names: List[str]):
        """Print detection information for debugging"""
        if len(boxes) > 0:
            self.logger.info(f"Detected {len(boxes)} objects:")
            for i, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
                class_name = class_names[class_id]
                self.logger.info(f"  {i+1}. {class_name}: {score:.3f}")

def create_visualizer() -> DetectionVisualizer:
    """Factory function to create visualizer instance"""
    return DetectionVisualizer()