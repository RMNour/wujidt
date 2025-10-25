"""
YOLO Object Detector
Handles object detection using YOLOv8
"""

import numpy as np
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.25):
        """
        Initialize YOLO detector
        
        Args:
            model_name: YOLO model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
            confidence: Minimum confidence threshold (0-1)
        """
        self.model_name = model_name
        self.confidence = confidence
        
        print(f"Loading YOLO ({model_name})...")
        
        # Load YOLO model (auto-downloads if not present)
        self.model = YOLO(model_name)
        
        print(f"✓ YOLO loaded successfully")
        print(f"  Can detect {len(self.model.names)} classes")
        print(f"  Confidence threshold: {confidence}")
    
    def detect(self, image: np.ndarray, verbose: bool = False):
        """
        Detect objects in image
        
        Args:
            image: RGB image array
            verbose: Print detection info
            
        Returns:
            List of detections with boxes, labels, and scores
        """
        # Run detection
        results = self.model(image, conf=self.confidence, verbose=verbose)
        
        detections = []
        
        if len(results) > 0:
            boxes = results[0].boxes
            
            for box in boxes:
                # Extract box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Extract class and confidence
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = self.model.names[class_id]
                
                detection = {
                    'box': np.array([x1, y1, x2, y2]),
                    'label': label,
                    'confidence': confidence,
                    'class_id': class_id
                }
                
                detections.append(detection)
        
        return detections, results[0]
    
    def get_class_names(self):
        """Get list of detectable class names"""
        return list(self.model.names.values())