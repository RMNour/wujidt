"""
Utility functions for segmentation
Enhanced with colored masks and combined visualizations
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
            print("✓ Old outputs deleted")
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
            ├── visualizations/       # Outlined + detailed views
            └── yolo_detections/      # YOLO boxes
    """
    base_name = os.path.splitext(image_name)[0]
    
    dirs = [
        f"{output_dir}/{base_name}/objects",
        f"{output_dir}/{base_name}/masks",
        f"{output_dir}/{base_name}/visualizations",
        f"{output_dir}/{base_name}/yolo_detections"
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

def create_object_with_colored_mask(image: np.ndarray, mask: np.ndarray, 
                                   color: tuple, padding: int = 15, alpha: float = 0.5):
    """
    Create object image with colored mask overlay - CROPPED TO EXACT MASK SHAPE
    
    Args:
        image: Original RGB image
        mask: Binary mask
        color: RGB color for mask (0-1 range)
        padding: Padding around object
        alpha: Transparency of colored mask (0-1)
        
    Returns:
        RGBA image with object and colored mask overlay, transparent background
    """
    h, w = image.shape[:2]
    
    # Find bounding box
    y_indices, x_indices = np.where(mask)
    
    if len(y_indices) == 0:
        return None
    
    y_min, y_max = y_indices.min(), y_indices.max()
    x_min, x_max = x_indices.min(), x_indices.max()
    
    # Add padding
    y_min = max(0, y_min - padding)
    y_max = min(h, y_max + padding)
    x_min = max(0, x_min - padding)
    x_max = min(w, x_max + padding)
    
    # Crop image and mask
    cropped_image = image[y_min:y_max, x_min:x_max].copy()
    cropped_mask = mask[y_min:y_max, x_min:x_max]
    
    # Create RGBA output with transparency
    result = np.zeros((cropped_image.shape[0], cropped_image.shape[1], 4), dtype=np.uint8)
    
    # Only fill where mask is True
    # RGB channels: blend original image with colored mask
    mask_3d = np.stack([cropped_mask] * 3, axis=-1)
    
    # Create colored overlay
    colored_overlay = np.zeros_like(cropped_image, dtype=np.float32)
    colored_overlay[cropped_mask] = [c * 255 for c in color]
    
    # Blend: original image + colored mask
    blended = cropped_image.astype(np.float32) * (1 - alpha) + colored_overlay * alpha
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    
    # Apply to result (only where mask is True)
    result[:, :, :3] = np.where(mask_3d, blended, 0)
    
    # Alpha channel: fully opaque where mask is True, transparent elsewhere
    result[:, :, 3] = (cropped_mask * 255).astype(np.uint8)
    
    return result

def create_all_objects_visualization(image: np.ndarray, masks: list, labels: list, 
                                    scores: list, colors: list, output_path: str):
    """
    Create visualization showing all objects with their colored masks
    
    Args:
        image: Original image
        masks: List of binary masks
        labels: List of labels
        scores: List of confidence scores
        colors: List of colors for each mask
        output_path: Where to save
    """
    result = image.copy().astype(np.float32)
    
    # Overlay all masks
    for mask, color in zip(masks, colors):
        colored_mask = np.zeros_like(image, dtype=np.float32)
        colored_mask[mask] = [c * 255 for c in color]
        
        # Blend
        result = np.where(
            np.expand_dims(mask, axis=-1),
            result * 0.5 + colored_mask * 0.5,
            result
        )
    
    result = np.clip(result, 0, 255).astype(np.uint8)
    
    # Add labels
    for i, (mask, label, score, color) in enumerate(zip(masks, labels, scores, colors)):
        y_idx, x_idx = np.where(mask)
        if len(y_idx) > 0:
            center_y = int(np.mean(y_idx))
            center_x = int(np.mean(x_idx))
            
            # Draw text
            text = f"{i+1}: {label} {score:.2f}"
            cv2.putText(result, text, (center_x - 40, center_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(result, text, (center_x - 40, center_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    # Save
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_bgr)

def create_visualization(image: np.ndarray, masks: list, labels: list, scores: list, 
                        title: str, output_path: str):
    """
    Create detailed visualization with matplotlib
    """
    h, w = image.shape[:2]
    
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Segmented image
    axes[1].imshow(image)
    
    np.random.seed(42)
    
    for i, (mask, label, score) in enumerate(zip(masks, labels, scores)):
        color = np.random.random(3)
        colored_mask = np.zeros((h, w, 3))
        colored_mask[mask] = color
        axes[1].imshow(colored_mask, alpha=0.5)
        
        # Add label
        y_idx, x_idx = np.where(mask)
        if len(y_idx) > 0:
            center_y = int(np.mean(y_idx))
            center_x = int(np.mean(x_idx))
            axes[1].text(center_x, center_y, f"{i+1}\n{label}\n{score:.2f}", 
                        color='white', fontsize=9, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.8),
                        ha='center', va='center')
    
    axes[1].set_title(title, fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Add summary
    unique_labels = {}
    for label in labels:
        unique_labels[label] = unique_labels.get(label, 0) + 1
    
    summary_text = f"Total: {len(masks)} objects\n\n"
    summary_text += "\n".join([f"{label}: {count}" for label, count in sorted(unique_labels.items())])
    
    fig.text(0.02, 0.98, summary_text,
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches='tight', dpi=200)
    plt.close()

def create_outlined_objects_image(image: np.ndarray, masks: list, labels: list, 
                                  colors: list, output_path: str, thickness: int = 3):
    """
    Create image with all objects outlined in different colors
    
    Args:
        image: Original RGB image
        masks: List of binary masks
        labels: List of object labels
        colors: List of RGB colors (0-1 range)
        output_path: Where to save
        thickness: Outline thickness in pixels
    """
    result = image.copy()
    
    # Draw outline for each object
    for mask, label, color in zip(masks, labels, colors):
        # Convert mask to uint8
        mask_uint8 = (mask * 255).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Convert color from 0-1 to 0-255 BGR
        bgr_color = (int(color[2] * 255), int(color[1] * 255), int(color[0] * 255))
        
        # Draw contours (outline)
        cv2.drawContours(result, contours, -1, bgr_color, thickness)
    
    # Add legend showing object counts
    y_offset = 30
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Count objects by class
    unique_labels = {}
    for label in labels:
        unique_labels[label] = unique_labels.get(label, 0) + 1
    
    # Draw legend background
    legend_height = 30 + len(unique_labels) * 25
    cv2.rectangle(result, (10, 10), (250, legend_height), (255, 255, 255), -1)
    cv2.rectangle(result, (10, 10), (250, legend_height), (0, 0, 0), 2)
    
    # Draw text
    cv2.putText(result, f"Total: {len(masks)} objects", (20, y_offset),
               font, 0.6, (0, 0, 0), 2)
    y_offset += 25
    
    for label, count in sorted(unique_labels.items()):
        cv2.putText(result, f"{label}: {count}", (20, y_offset),
                   font, 0.5, (0, 0, 0), 1)
        y_offset += 25
    
    # Save
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_bgr)

def create_yolo_format_json(image_name: str, image_shape: tuple, masks: list, 
                           labels: list, scores: list, class_mapping: dict = None):
    """
    Create JSON in YOLO format with normalized bboxes
    
    Format:
    {
        "image": "image_name.png",
        "objects": [
            {"class_id": 0, "bbox": [x_center, y_center, width, height]},
            ...
        ]
    }
    
    Args:
        image_name: Name of the image file
        image_shape: (height, width) of the image
        masks: List of binary masks
        labels: List of object class names
        scores: List of confidence scores
        class_mapping: Dict mapping class names to IDs (optional)
        
    Returns:
        Dictionary in YOLO format
    """
    h, w = image_shape[:2]
    
    # Default class mapping (YOLO COCO classes subset)
    if class_mapping is None:
        class_mapping = {
            'person': 0,
            'bicycle': 1,
            'car': 2,
            'motorcycle': 3,
            'bus': 5,
            'truck': 7,
            'traffic light': 9,
            'stop sign': 11,
            'chair': 56,
            'couch': 57,
            'bed': 59,
            'dining table': 60,
            'tv': 62,
            'laptop': 63,
            'mouse': 64,
            'keyboard': 66,
            'cell phone': 67,
            'bottle': 39,
            'wine glass': 40,
            'cup': 41,
            'fork': 42,
            'knife': 43,
            'spoon': 44,
            'bowl': 45,
            'banana': 46,
            'apple': 47,
            'orange': 49,
            'book': 73,
            'clock': 74,
            'vase': 75,
            'plant': 58,
            'dog': 16,
            'cat': 15,
        }
    
    objects = []
    
    for mask, label, score in zip(masks, labels, scores):
        # Get bounding box from mask
        y_indices, x_indices = np.where(mask)
        
        if len(y_indices) == 0:
            continue
        
        x_min, x_max = x_indices.min(), x_indices.max()
        y_min, y_max = y_indices.min(), y_indices.max()
        
        # Calculate normalized YOLO format: [x_center, y_center, width, height]
        bbox_width = x_max - x_min
        bbox_height = y_max - y_min
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        
        # Normalize to 0-1
        x_center_norm = x_center / w
        y_center_norm = y_center / h
        width_norm = bbox_width / w
        height_norm = bbox_height / h
        
        # Get class ID (default to 0 if not in mapping)
        class_id = class_mapping.get(label, 0)
        
        objects.append({
            "class_id": class_id,
            "bbox": [
                round(x_center_norm, 6),
                round(y_center_norm, 6),
                round(width_norm, 6),
                round(height_norm, 6)
            ],
            "class_name": label,  # Extra info (not in YOLO standard but useful)
            "confidence": round(float(score), 3)  # Extra info
        })
    
    return {
        "image": image_name,
        "objects": objects
    }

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
def create_yolo_format_json(image_name: str, image_shape: tuple, masks: list, 
                           labels: list, scores: list, class_mapping: dict = None):
    """
    Create JSON in YOLO format with normalized bboxes
    
    Format example:
    {
        "image": "image_name.png",
        "objects": [
            {"class_id": 0, "bbox": [x_center, y_center, width, height]},
        ]
    }
    
    Args:
        image_name: Name of the image file
        image_shape: (height, width) of the image
        masks: List of binary masks
        labels: List of object class names
        scores: List of confidence scores
        class_mapping: Dict mapping class names to IDs (optional)
        
    Returns:
        Dictionary in YOLO format
    """

def create_summary_json(image_output_dir: str, image_name: str, results: dict):
    """Create JSON summary of segmentation results"""
    import json
    
    base_name = os.path.splitext(image_name)[0]
    
    summary = {
        'image_name': image_name,
        'total_objects': len(results['labels']),
        'objects_by_class': {},
        'objects': []
    }
    
    # Count by class
    for label in results['labels']:
        summary['objects_by_class'][label] = summary['objects_by_class'].get(label, 0) + 1
    
    # Individual objects
    for i, (label, score) in enumerate(zip(results['labels'], results['scores']), 1):
        summary['objects'].append({
            'id': i,
            'class': label,
            'confidence': float(score)
        })
    
    # Fix: Use correct path
    summary_path = os.path.join(image_output_dir, "summary.json")
    
    # Make sure directory exists
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4)
    
    return summary_path