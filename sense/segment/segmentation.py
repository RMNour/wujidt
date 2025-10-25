"""
Main segmentation logic combining YOLO and SAM
Enhanced with outlined visualization and YOLO format output
"""

import os
import numpy as np
from PIL import Image
from .sam_model import SAMModel
from .yolo_detector import YOLODetector
from .utils import *
import cv2
import json

class ObjectSegmenter:
    def __init__(self, sam_model_path: str, sam_model_type: str = "vit_b",
                 yolo_model: str = "yolov8n.pt", yolo_confidence: float = 0.25,
                 device: str = "cuda"):
        """Initialize combined segmenter"""
        self.sam = SAMModel(sam_model_path, sam_model_type, device)
        self.yolo = YOLODetector(yolo_model, yolo_confidence)
        
        print("\n✓ All models loaded successfully\n")
    
    def segment_image(self, image: np.ndarray, verbose: bool = True):
        """Segment all objects in image"""
        h, w = image.shape[:2]
        
        if verbose:
            print(f"  Image size: {w}x{h}")
            print(f"  [1/2] Detecting objects with YOLO...")
        
        # YOLO detection
        detections, yolo_result = self.yolo.detect(image, verbose=False)
        
        num_detections = len(detections)
        if verbose:
            print(f"  ✓ YOLO detected {num_detections} objects")
        
        if num_detections == 0:
            return {
                'masks': [],
                'labels': [],
                'scores': [],
                'boxes': [],
                'yolo_result': yolo_result
            }
        
        if verbose:
            print(f"  [2/2] Refining with SAM segmentation...")
        
        # SAM segmentation
        self.sam.set_image(image)
        
        masks = []
        labels = []
        scores = []
        boxes = []
        
        for i, det in enumerate(detections):
            if verbose:
                print(f"    [{i+1}/{num_detections}] {det['label']} (conf: {det['confidence']:.2f})")
            
            mask, sam_score = self.sam.predict_from_box(det['box'])
            
            if mask is not None:
                masks.append(mask)
                labels.append(det['label'])
                scores.append(det['confidence'])
                boxes.append(det['box'])
        
        if verbose:
            print(f"  ✓ Generated {len(masks)} precise masks")
        
        return {
            'masks': masks,
            'labels': labels,
            'scores': scores,
            'boxes': boxes,
            'yolo_result': yolo_result
        }
    
    def process_image(self, image_path: str, output_dir: str, verbose: bool = True):
        """
        Process single image with complete outputs
        Creates separate folder for each image with all outputs
        """
        # Load image
        image = load_image(image_path)
        img_name = os.path.basename(image_path)
        base_name = os.path.splitext(img_name)[0]
        
        if verbose:
            print(f"Processing: {img_name}")
        
        # Create image-specific directory structure
        image_output_dir = create_output_directories_for_image(output_dir, img_name)
        
        # Segment
        result = self.segment_image(image, verbose=verbose)
        
        masks = result['masks']
        labels = result['labels']
        scores = result['scores']
        num_objects = len(masks)
        
        if num_objects == 0:
            if verbose:
                print(f"  No objects detected\n")
            return 0
        
        # Generate distinct colors
        from .utils import get_distinct_colors
        colors = get_distinct_colors(num_objects)
        
        # Save YOLO visualization
        yolo_viz = result['yolo_result'].plot()
        yolo_viz_rgb = cv2.cvtColor(yolo_viz, cv2.COLOR_BGR2RGB)
        yolo_path = f"{image_output_dir}/yolo_detections/{base_name}_yolo.png"
        Image.fromarray(yolo_viz_rgb).save(yolo_path)
        
        # Create matplotlib visualization
        viz_path = f"{image_output_dir}/visualizations/{base_name}_detailed.png"
        create_visualization(
            image, masks, labels, scores,
            f"{img_name} - {num_objects} objects",
            viz_path
        )
        
        # Create outlined objects image
        from .utils import create_outlined_objects_image
        outlined_path = f"{image_output_dir}/visualizations/{base_name}_outlined.png"
        create_outlined_objects_image(image, masks, labels, colors, outlined_path, thickness=4)
        
        if verbose:
            print(f"  ✓ Outlined visualization saved")
        
        # Process each object
        if verbose:
            print(f"  Extracting objects:")
        
        for obj_idx, (mask, label, score) in enumerate(zip(masks, labels, scores), 1):
            # Save binary mask
            mask_path = f"{image_output_dir}/masks/{base_name}_mask_{obj_idx:03d}_{label}.png"
            save_mask(mask, mask_path)
            
            # Extract object with transparent background
            rgba_object, bbox = extract_object_with_mask(image, mask, padding=15)
            
            if rgba_object is not None:
                obj_path = f"{image_output_dir}/objects/{base_name}_obj{obj_idx:03d}_{label}_conf{score:.2f}.png"
                Image.fromarray(rgba_object, 'RGBA').save(obj_path)
                
                if verbose and obj_idx <= 5:
                    area = np.sum(mask)
                    print(f"    ✓ [{obj_idx}/{num_objects}] {label} (area: {area}px)")
        
        if verbose and num_objects > 5:
            print(f"    ... and {num_objects - 5} more objects")
        
        # Create YOLO format JSON
        from .utils import create_yolo_format_json
        yolo_json = create_yolo_format_json(
            img_name, 
            image.shape, 
            masks, 
            labels, 
            scores
        )
        
        yolo_json_path = f"{image_output_dir}/yolo_format.json"
        with open(yolo_json_path, 'w', encoding='utf-8') as f:
            json.dump(yolo_json, f, indent=2)
        
        if verbose:
            print(f"   YOLO JSON: {yolo_json_path}")
        
        # Create summary JSON
        summary_path = create_summary_json(image_output_dir, img_name, result)
        
        if verbose:
            print(f"   Summary: {summary_path}")
            print(f"   All outputs in: {image_output_dir}/\n")
        
        return num_objects
    
    def process_batch(self, input_dir: str, output_dir: str, skip_processed: bool = True, verbose: bool = True):
        """
        Process multiple images with skip logic
        """
        # Get all images
        image_files = get_image_files(input_dir)
        
        if not image_files:
            print(f"No images found in {input_dir}/")
            return
        
        # Get already processed images
        processed = get_processed_images(output_dir) if skip_processed else set()
        
        # Filter images to process
        to_process = []
        skipped = []
        
        for img_name in image_files:
            base_name = os.path.splitext(img_name)[0]
            if base_name in processed:
                skipped.append(img_name)
            else:
                to_process.append(img_name)
        
        # Summary
        print(f"{'='*70}")
        print(f"  Batch Processing Summary")
        print(f"{'='*70}")
        print(f"  Total images in inputs/: {len(image_files)}")
        print(f"  Already processed: {len(skipped)}")
        print(f"  To process: {len(to_process)}")
        print(f"{'='*70}\n")
        
        if skipped and verbose:
            print(f"Skipping {len(skipped)} already processed image(s):")
            for img in skipped:
                print(f"  ⊘ {img}")
            print()
        
        if not to_process:
            print(" All images already processed!")
            return
        
        # Process new images
        total_objects = 0
        successful = 0
        
        for idx, img_name in enumerate(to_process, 1):
            img_path = os.path.join(input_dir, img_name)
            
            print(f"{'='*70}")
            print(f"[{idx}/{len(to_process)}] Processing: {img_name}")
            print(f"{'='*70}")
            
            try:
                num_objects = self.process_image(img_path, output_dir, verbose=verbose)
                total_objects += num_objects
                successful += 1
            except Exception as e:
                print(f"  ❌ Error: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Final summary
        print(f"\n{'='*70}")
        print(f"   Batch Processing Complete!")
        print(f"{'='*70}")
        print(f"  Successfully processed: {successful}/{len(to_process)}")
        print(f"  Total new objects: {total_objects}")
        print(f"  Outputs in: {output_dir}/")
        print(f"{'='*70}\n")