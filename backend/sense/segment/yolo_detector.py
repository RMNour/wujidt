"""
YOLO Object Detector
Handles object detection using YOLOv8
"""

import numpy as np
from ultralytics import YOLO
from app.utils import get_device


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
        self.device = get_device()

        print(f"Loading YOLO ({model_name}) on {self.device}...")

        self.model = YOLO(model_name)
        self.model.to(self.device)

        print(f" YOLO loaded successfully")
        print(f"  Can detect {len(self.model.names)} classes")
        print(f"  Confidence threshold: {confidence}")
    
    def detect(self, image: np.ndarray, verbose: bool = False):
        results = self.model(
            image, 
            conf=self.confidence, 
            verbose=verbose,
            iou=0.45,        
            imgsz=1280,      
            augment=True 
            
        )

        detections = []
    
        if len(results) > 0:

            boxes = results[0].boxes
            for box in boxes:

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = self.model.names[class_id]
                detections.append({

                    'box': np.array([x1, y1, x2, y2]),
                    'label': label,
                    'confidence': confidence,
                    'class_id': class_id
                })
        if len(detections) > 1:

            filtered = []
            for i, det in enumerate(detections):

                duplicate = False
                for j, other in enumerate(filtered):

                    iou = self._compute_iou(det['box'], other['box'])
                    
                    if iou > 0.5:

                        duplicate = True
                        break
                if not duplicate:

                    filtered.append(det)
            detections = filtered
    
        return detections, results[0]
    def _compute_iou(self, box1, box2):

        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0
    
    def get_class_names(self):
        """Get list of detectable class names"""
        return list(self.model.names.values())