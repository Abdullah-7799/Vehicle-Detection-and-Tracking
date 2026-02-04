# utils/preprocessing.py
import cv2
import numpy as np
from typing import Tuple, Dict, Any

def scale_coordinates_to_original(coords: np.ndarray, 
                                 original_shape: Tuple[int, int], 
                                 model_input_shape: Tuple[int, int] = (640, 640)) -> np.ndarray:
    """
    Scale coordinates from model output back to original image dimensions
    FIXED: Correct scaling direction for bounding boxes
    """
    if coords.size == 0:
        return coords
    
    original_h, original_w = original_shape
    model_h, model_w = model_input_shape
    
    # Calculate scaling factors - THIS WAS THE BUG!
    # We need to scale FROM model size TO original size
    scale_x = original_w / model_w  # Scale factor for width
    scale_y = original_h / model_h  # Scale factor for height
    
    # Create copy to avoid modifying original
    scaled_coords = coords.copy()
    
    # Handle YOLO format: [x_center, y_center, width, height]
    if scaled_coords.shape[1] == 4:
        # Apply scaling to all coordinates
        scaled_coords[:, 0] = scaled_coords[:, 0] * scale_x  # x_center
        scaled_coords[:, 1] = scaled_coords[:, 1] * scale_y  # y_center
        scaled_coords[:, 2] = scaled_coords[:, 2] * scale_x  # width
        scaled_coords[:, 3] = scaled_coords[:, 3] * scale_y  # height
    
    return scaled_coords

def convert_boxes_to_corners(boxes: np.ndarray) -> np.ndarray:
    """
    Convert boxes from [x_center, y_center, width, height] to [x1, y1, x2, y2] format
    """
    if boxes.size == 0:
        return boxes
    
    boxes_corners = []
    for box in boxes:
        x_center, y_center, width, height = box
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        boxes_corners.append([x1, y1, x2, y2])
    
    return np.array(boxes_corners)

def debug_coordinates(boxes: np.ndarray, original_shape: Tuple[int, int], stage: str):
    """
    Debug function to print coordinate information
    """
    if boxes.size > 0:
        print(f"{stage} - Original shape: {original_shape}")
        print(f"{stage} - First box: {boxes[0]}")
        print(f"{stage} - Box ranges - x: [{boxes[:, 0].min():.1f}, {boxes[:, 0].max():.1f}], "
              f"y: [{boxes[:, 1].min():.1f}, {boxes[:, 1].max():.1f}]") 