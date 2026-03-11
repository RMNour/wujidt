"""
Utility functions for segmentation
 with colored masks and combined visualizations
"""

import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import shutil
import json

def clean_output_directory(output_dir: str, ask: bool = True):
    """Clean output directory"""
    if os.path.exists(output_dir):
        if ask:
            choice = input(f"Delete old outputs in {output_dir}/? (y/n): ").lower().strip()
            if choice not in ['y', 'yes']:
                print("Keeping old outputs")
                return
        
        try:
            shutil.rmtree(output_dir)
            print(" Old outputs deleted")
        except Exception as e:
            print(f"Warning: Could not delete outputs: {e}")

def get_processed_images(output_dir: str) -> set:
    """
    Get list of already processed images
    
    Returns:
        Set of image base names that have been processed
    """
    if not os.path.exists(output_dir):
        return set()
    
    processed = set()
    
    # List all subdirectories in outputs
    for item in os.listdir(output_dir):
        item_path = os.path.join(output_dir, item)
        if os.path.isdir(item_path):
            # Check if it has the expected structure
            objects_dir = os.path.join(item_path, 'objects')
            if os.path.exists(objects_dir):
                processed.add(item)
    
    return processed

def create_output_directories_for_image(output_dir: str, image_name: str):
    """
    Create output directory structure for a specific image
    
    Structure:
        outputs/
        └── image_name/
            ├── objects/              # Individual objects (transparent bg)
            ├── masks/                # Binary masks
            ├── individual_outlines
            └── combined_outlines
    """
    base_name = os.path.splitext(image_name)[0]
    
    dirs = [
        f"{output_dir}/{base_name}/objects",
        f"{output_dir}/{base_name}/masks",
        #f"{output_dir}/{base_name}/visualizations",
        #f"{output_dir}/{base_name}/yolo_detections"
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    return f"{output_dir}/{base_name}"

def load_image(image_path: str):
    """Load image in RGB format"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def save_mask(mask: np.ndarray, output_path: str):
    """Save binary mask as image"""
    mask_uint8 = (mask * 255).astype(np.uint8)
    cv2.imwrite(output_path, mask_uint8)

def extract_object_with_mask(image: np.ndarray, mask: np.ndarray, padding: int = 15):
    """
    Extract object from image using mask
    
    Returns:
        RGBA image with transparent background
    """
    h, w = image.shape[:2]
    
    # Apply mask
    mask_3d = np.stack([mask] * 3, axis=-1)
    object_extracted = image * mask_3d
    
    # Bounding box
    y_indices, x_indices = np.where(mask)
    
    if len(y_indices) == 0:
        return None, None
    
    y_min, y_max = y_indices.min(), y_indices.max()
    x_min, x_max = x_indices.min(), x_indices.max()
    
    # Add padding
    y_min = max(0, y_min - padding)
    y_max = min(h, y_max + padding)
    x_min = max(0, x_min - padding)
    x_max = min(w, x_max + padding)
    
    # Crop
    cropped_object = object_extracted[y_min:y_max, x_min:x_max]
    cropped_mask = mask[y_min:y_max, x_min:x_max]
    
    # Create RGBA with transparency
    rgba = np.zeros((cropped_object.shape[0], cropped_object.shape[1], 4), dtype=np.uint8)
    rgba[:, :, :3] = cropped_object
    rgba[:, :, 3] = (cropped_mask * 255).astype(np.uint8)
    
    return rgba, (y_min, y_max, x_min, x_max)


def create_segmentation_json(image_name: str, image_shape: tuple, masks: list, 
                            labels: list, scores: list, output_path: str):
    """
    Create comprehensive JSON with object details
    
    Args:
        image_name: Name of the image file
        image_shape: (height, width) of the image
        masks: List of binary masks
        labels: List of object class names
        scores: List of confidence scores
        output_path: Where to save the JSON
    """
    import json
    
    h, w = image_shape[:2]
    
    # Prepare output structure
    output = {
        "image": image_name,
        "image_size": {
            "width": w,
            "height": h
        },
        "objects": []
    }
    
    # Process each object
    for obj_id, (mask, label, score) in enumerate(zip(masks, labels, scores), 1):
        # Get bounding box from mask
        y_indices, x_indices = np.where(mask)
        
        if len(y_indices) == 0:
            continue
        
        # Calculate bounding box
        x_min = int(x_indices.min())
        y_min = int(y_indices.min())
        x_max = int(x_indices.max())
        y_max = int(y_indices.max())
        
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min
        
        # Calculate normalized bbox (for YOLO format if needed)
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        
        x_center_norm = round(x_center / w, 6)
        y_center_norm = round(y_center / h, 6)
        width_norm = round(bbox_width / w, 6)
        height_norm = round(bbox_height / h, 6)
        
        # Calculate area
        area = int(np.sum(mask))
        
        # Create object entry
        obj_data = {
            "id": obj_id,
            "class": label,
            "confidence": round(float(score), 3),
            "bbox": {
                "x": x_min,
                "y": y_min,
                "width": bbox_width,
                "height": bbox_height
            },
            "bbox_normalized": {
                "x_center": x_center_norm,
                "y_center": y_center_norm,
                "width": width_norm,
                "height": height_norm
            },
            "area_pixels": area,
            "area_percentage": round((area / (w * h)) * 100, 2)
        }
        
        output["objects"].append(obj_data)
    
    # Add summary statistics
    output["summary"] = {
        "total_objects": len(output["objects"]),
        "objects_by_class": {}
    }
    
    # Count objects by class
    for obj in output["objects"]:
        class_name = obj["class"]
        output["summary"]["objects_by_class"][class_name] = \
            output["summary"]["objects_by_class"].get(class_name, 0) + 1
    
    # Save JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)
    
    return output_path


def get_image_files(input_dir: str):
    """Get list of image files in directory"""
    if not os.path.exists(input_dir):
        return []
    
    extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
    return sorted([f for f in os.listdir(input_dir) 
                  if f.lower().endswith(extensions)])

def get_distinct_colors(n: int):
    """
    Generate N visually distinct colors using Golden Ratio
    Ensures maximum perceptual difference between colors
    """
    import colorsys
    
    colors = []
    golden_ratio = 0.618033988749895
    hue = 0.0
    
    for i in range(n):
        hue = (hue + golden_ratio) % 1.0
        
        # Vary saturation and value for better distinction
        saturation = 0.75 + (i % 3) * 0.08  # 0.75-0.91
        value = 0.90 + (i % 2) * 0.05        # 0.90-0.95
        
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        colors.append(rgb)
    
    return colors


def get_adaptive_params(image: np.ndarray) -> dict:
   
    h, w = image.shape[:2]
    diag = np.sqrt(w**2 + h**2)

    
    thickness = max(2, round(diag * 0.0035))

    
    min_dim = min(w, h)
    k = max(5, round(min_dim * 0.01))
    kernel_size = k if k % 2 == 1 else k + 1

    return {"thickness": thickness, "kernel_size": kernel_size}



def mask_to_smooth_contours(mask: np.ndarray, kernel_size: int) -> list:
    
    # uint8 mask
    m = (mask.astype(np.uint8)) * 255

    # ── Step 1: Morphological smoothing ──────────────────
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  k, iterations=1)

    # ── Step 2: Gaussian blur → re-threshold ─────────────
    blur_k = kernel_size + (0 if kernel_size % 2 == 1 else 1)
    m = cv2.GaussianBlur(m, (blur_k, blur_k), blur_k / 3.0)
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)

    # ── Step 3: Find contours 
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # ── Step 4: B-spline 
    smooth = []
    for c in contours:
        c = c.reshape(-1, 2)
        if len(c) < 6:
            smooth.append(c.reshape(-1, 1, 2).astype(np.int32))
            continue

        
        step = max(1, len(c) // 300)
        pts = c[::step]

       
        pts = np.vstack([pts, pts[:5]])

        try:
            from scipy.interpolate import splprep, splev
            x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
            tck, u = splprep([x, y], s=len(pts) * 2.5, per=True, k=3)
            u_new = np.linspace(0, 1, max(200, len(c)))
            xi, yi = splev(u_new, tck)
            spline_pts = np.stack([xi, yi], axis=1).astype(np.int32)
            smooth.append(spline_pts.reshape(-1, 1, 2))
        except Exception:
            
            eps = 0.003 * cv2.arcLength(c.reshape(-1, 1, 2).astype(np.int32), True)
            approx = cv2.approxPolyDP(c.reshape(-1, 1, 2).astype(np.int32), eps, True)
            smooth.append(approx)

    return smooth


def create_individual_outlines(image: np.ndarray, masks: list, colors: list,
                                output_dir: str, base_name: str, thickness: int = None):
    individual_outlines_dir = os.path.join(output_dir, 'individual_outlines')
    os.makedirs(individual_outlines_dir, exist_ok=True)

    p = get_adaptive_params(image)
    t = thickness if thickness is not None else p["thickness"]
    k = p["kernel_size"]

    for idx, (mask, color) in enumerate(zip(masks, colors), 1):
        canvas = image.copy()
        contours = mask_to_smooth_contours(mask, k)
        bgr = (int(color[2]*255), int(color[1]*255), int(color[0]*255))
        cv2.drawContours(canvas, contours, -1, bgr, t, lineType=cv2.LINE_AA)

        path = os.path.join(individual_outlines_dir, f"{base_name}_object_{idx:03d}.jpg")
        cv2.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    return individual_outlines_dir


def create_combined_outlines(image: np.ndarray, masks: list, colors: list,
                              output_dir: str, base_name: str, thickness: int = None):
    combined_outlines_dir = os.path.join(output_dir, 'combined_outlines')
    os.makedirs(combined_outlines_dir, exist_ok=True)

    p = get_adaptive_params(image)
    t = thickness if thickness is not None else p["thickness"]
    k = p["kernel_size"]

    canvas = image.copy()
    for mask, color in zip(masks, colors):
        contours = mask_to_smooth_contours(mask, k)
        bgr = (int(color[2]*255), int(color[1]*255), int(color[0]*255))
        cv2.drawContours(canvas, contours, -1, bgr, t, lineType=cv2.LINE_AA)

    path = os.path.join(combined_outlines_dir, f"{base_name}_all_outlines.jpg")
    cv2.imwrite(path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    return path


def create_outlined_objects_image(image: np.ndarray, masks: list, labels: list,
                                   colors: list, output_path: str, thickness: int = None):
    p = get_adaptive_params(image)
    t = thickness if thickness is not None else p["thickness"]
    k = p["kernel_size"]

    result = image.copy()
    for mask, color in zip(masks, colors):
        contours = mask_to_smooth_contours(mask, k)
        bgr = (int(color[2]*255), int(color[1]*255), int(color[0]*255))
        cv2.drawContours(result, contours, -1, bgr, t, lineType=cv2.LINE_AA)

    # Legend
    unique_labels = {}
    for label in labels:
        unique_labels[label] = unique_labels.get(label, 0) + 1
    y_off = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    lh = 30 + len(unique_labels) * 25
    cv2.rectangle(result, (10, 10), (250, lh), (255, 255, 255), -1)
    cv2.rectangle(result, (10, 10), (250, lh), (0, 0, 0), 2)
    cv2.putText(result, f"Total: {len(masks)} objects", (20, y_off), font, 0.6, (0,0,0), 2)
    y_off += 25
    for lb, cnt in sorted(unique_labels.items()):
        cv2.putText(result, f"{lb}: {cnt}", (20, y_off), font, 0.5, (0,0,0), 1)
        y_off += 25

    cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
