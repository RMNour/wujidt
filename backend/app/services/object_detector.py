from ultralytics import YOLO
from PIL import Image
from typing import List, Optional
import tempfile
import io
import os
import numpy as np
from app.utils import get_device

_yolo = None


def _load_yolo():
    global _yolo
    if _yolo is None:
        device = get_device()
        print(f"Loading YOLO for search on {device}...")
        _yolo = YOLO("yolov8n.pt")
        _yolo.to(device)
        print("YOLO loaded!")
    return _yolo


def detect_objects_in_bytes(image_bytes: bytes) -> List[dict]:
    
    yolo = _load_yolo()
    
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # Save temp file for YOLO
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        image.save(f.name)
        results = yolo(f.name, verbose=False)
    
    detected = []
    
    if results and len(results[0].boxes) > 0:
        boxes = results[0].boxes
        
        for i in range(len(boxes)):
            class_id = int(boxes.cls[i].item())
            label = yolo.names[class_id]
            conf = float(boxes.conf[i].item())
            bbox = boxes.xyxy[i].tolist()  # [x1, y1, x2, y2]
            
            # Crop object from image
            cropped = image.crop((
                int(bbox[0]), 
                int(bbox[1]), 
                int(bbox[2]), 
                int(bbox[3])
            ))
            
            # Convert cropped image to bytes
            buf = io.BytesIO()
            cropped.save(buf, format="PNG")
            cropped_bytes = buf.getvalue()
            
            detected.append({
                "label": label,
                "confidence": round(conf, 4),
                "bbox": bbox,
                "cropped_bytes": cropped_bytes
            })
    
    # Sort by confidence (highest first)
    detected.sort(key=lambda x: x["confidence"], reverse=True)
    
    return detected


def get_primary_object_label(image_bytes: bytes) -> Optional[str]:
    objects = detect_objects_in_bytes(image_bytes)

    if objects:
        return objects[0]["label"]

    return None