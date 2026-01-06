"""
Main segmentation logic combining YOLO and SAM

"""

import os
import numpy as np
from PIL import Image
from .sam_model import SAMModel
from .yolo_detector import YOLODetector
from .utils import *
import json

class ObjectSegmenter:
    def __init__(self, sam_model_path: str, sam_model_type: str = "vit_b",
                 yolo_model: str = "yolov8n.pt", yolo_confidence: float = 0.25,
                 device: str = "cuda"):
        """Initialize SAM + YOLO segmenter"""
        self.sam = SAMModel(sam_model_path, sam_model_type, device)
        self.yolo = YOLODetector(yolo_model, yolo_confidence)
        print("\n All models loaded successfully\n")
    
    def segment_image(self, image: np.ndarray, verbose: bool = True):
        """Detect and segment all objects in image"""
        h, w = image.shape[:2]
        
        if verbose:
            print(f"  Image size: {w}x{h}")
            print(f"  [1/2] Detecting objects with YOLO...")
        
        try:
            # Step 1: YOLO Detection
            detections, yolo_result = self.yolo.detect(image, verbose=False)
            
            if verbose:
                print(f"   YOLO detected {len(detections)} objects")
            
            if len(detections) == 0:
                return {'masks': [], 'labels': [], 'scores': []}
            
            if verbose:
                print(f"  [2/2] Refining with SAM segmentation...")
            
            # Step 2: SAM Segmentation
            try:
                self.sam.set_image(image)
            except Exception as e:
                print(f"   Error setting SAM image: {e}")
                raise
            
            masks, labels, scores = [], [], []
            
            for i, det in enumerate(detections):
                try:
                    if verbose:
                        print(f"    [{i+1}/{len(detections)}] Processing {det['label']}...", end='')
                    
                    mask, sam_score = self.sam.predict_from_box(det['box'])
                    
                    if mask is not None:
                        masks.append(mask)
                        labels.append(det['label'])
                        scores.append(det['confidence'])
                        
                        if verbose:
                            print(f" mask")
                    else:
                        if verbose:
                            print(f"  (no mask)")
                
                except Exception as e:
                    print(f"\n      Error processing object {i+1}: {e}")
                    continue
            
            if verbose:
                print(f"   Generated {len(masks)} precise masks")
            
            return {'masks': masks, 'labels': labels, 'scores': scores}
        
        except Exception as e:
            print(f"   Error in segment_image: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def process_image(self, image_path: str, output_dir: str, verbose: bool = True, 
                  on_progress: callable = None):
   
        try:
            image = load_image(image_path)
            img_name = os.path.basename(image_path)
            base_name = os.path.splitext(img_name)[0]
            
            if verbose:
                print(f"Processing: {img_name}")
            
            image_output_dir = create_output_directories_for_image(output_dir, img_name)
            
            try:
                result = self.segment_image(image, verbose=verbose)
            except Exception as e:
                print(f"   Error during segmentation: {e}")
                import traceback
                traceback.print_exc()
                return {"num_objects": 0, "objects": [], "output_dir": image_output_dir}
            
            masks = result['masks']
            labels = result['labels']
            scores = result['scores']
            num_objects = len(masks)
            
            if num_objects == 0:
                if verbose:
                    print(f"  No objects detected\n")
                return {"num_objects": 0, "objects": [], "output_dir": image_output_dir}
            
            if verbose:
                print(f"  Processing {num_objects} objects...")
            
            colors = get_distinct_colors(num_objects)
            
            try:
                from .utils import create_outlined_objects_image
                os.makedirs(f"{image_output_dir}/visualizations", exist_ok=True)
                outlined_path = f"{image_output_dir}/visualizations/{base_name}_outlined.png"
                create_outlined_objects_image(image, masks, labels, colors, outlined_path, thickness=4)
                if verbose:
                    print(f"   Visualization saved")
            except Exception as e:
                print(f"   Warning: Could not create visualization: {e}")

            try:
                from .utils import create_individual_outlines, create_combined_outlines
                create_individual_outlines(image, masks, colors, image_output_dir, base_name, thickness=3)
                create_combined_outlines(image, masks, colors, image_output_dir, base_name, thickness=3)
                if verbose:
                    print(f"   Individual and combined outlines saved")
            except Exception as e:
                print(f"   Warning: Could not create outlines: {e}")
            
            if verbose:
                print(f"  Extracting objects:")
            
            objects_data = []
            
            for obj_idx, (mask, label, score) in enumerate(zip(masks, labels, scores), 1):
                y_indices, x_indices = np.where(mask)
                if len(y_indices) == 0:
                    continue
                
                x_min, x_max = int(x_indices.min()), int(x_indices.max())
                y_min, y_max = int(y_indices.min()), int(y_indices.max())
                area = int(np.sum(mask))
                
                mask_path = f"{image_output_dir}/masks/{base_name}_mask_{obj_idx:03d}_{label}.png"
                save_mask(mask, mask_path)

                rgba_object, bbox = extract_object_with_mask(image, mask, padding=15)
                obj_path = None
                if rgba_object is not None:
                    obj_path = f"{image_output_dir}/objects/{base_name}_obj{obj_idx:03d}_{label}_conf{score:.2f}.png"
                    Image.fromarray(rgba_object, 'RGBA').save(obj_path)
                
                h, w = image.shape[:2]
                obj_data = {
                    "id": obj_idx,
                    "class": label,
                    "confidence": float(score),
                    "bbox": {
                        "x": x_min,
                        "y": y_min,
                        "width": x_max - x_min,
                        "height": y_max - y_min
                    },
                    "area_pixels": area,
                    "area_percentage": round((area / (w * h)) * 100, 2),
                    "mask_path": mask_path,
                    "object_path": obj_path
                }
                objects_data.append(obj_data)
                
                if on_progress:
                    on_progress(obj_idx, num_objects, label)
                
                if verbose and obj_idx <= 5:
                    print(f"     [{obj_idx}/{num_objects}] {label} (area: {area}px)")

            if verbose and num_objects > 5:
                print(f"    ... and {num_objects - 5} more objects")

            try:
                json_path = f"{image_output_dir}/segmentation_data.json"
                create_segmentation_json(img_name, image.shape, masks, labels, scores, json_path)
                if verbose:
                    print(f"   JSON saved: {json_path}")
            except Exception as e:
                print(f"   Warning: Could not create JSON: {e}")
                import traceback
                traceback.print_exc()
            
            if verbose:
                print(f"   All outputs in: {image_output_dir}/\n")
            
            return {
                "num_objects": num_objects,
                "objects": objects_data,
                "output_dir": image_output_dir
            }
        
        except Exception as e:
            print(f"   Fatal error processing image: {e}")
            import traceback
            traceback.print_exc()
            return {"num_objects": 0, "objects": [], "output_dir": output_dir}
    
    def process_batch(self, input_dir: str, output_dir: str, skip_processed: bool = True, verbose: bool = True):
        """Process multiple images with skip logic"""
        image_files = get_image_files(input_dir)
        
        if not image_files:
            print(f"No images found in {input_dir}/")
            return
        
        # Get already processed images
        processed = get_processed_images(output_dir) if skip_processed else set()
        
        # Filter
        to_process = [img for img in image_files 
                     if os.path.splitext(img)[0] not in processed]
        skipped = [img for img in image_files 
                  if os.path.splitext(img)[0] in processed]
        
        # Summary
        print(f"{'='*70}")
        print(f"  Batch Processing Summary")
        print(f"{'='*70}")
        print(f"  Total images: {len(image_files)}")
        print(f"  Already processed: {len(skipped)}")
        print(f"  To process: {len(to_process)}")
        print(f"{'='*70}\n")
        
        if skipped and verbose:
            print(f"Skipping {len(skipped)} processed image(s)")
            print()
        
        if not to_process:
            print(" All images already processed!")
            return
        
        # Process
        total_objects = 0
        successful = 0
        
        for idx, img_name in enumerate(to_process, 1):
            img_path = os.path.join(input_dir, img_name)
            
            print(f"{'='*70}")
            print(f"[{idx}/{len(to_process)}] {img_name}")
            print(f"{'='*70}")
            
            try:
                num_objects = self.process_image(img_path, output_dir, verbose=verbose)
                total_objects += num_objects
                successful += 1
            except Exception as e:
                print(f"   Error: {e}")
                continue
        
        # Final summary
        print(f"\n{'='*70}")
        print(f"   Batch Processing Complete!")
        print(f"{'='*70}")
        print(f"  Successfully processed: {successful}/{len(to_process)}")
        print(f"  Total objects detected: {total_objects}")
        print(f"  Outputs in: {output_dir}/")
        print(f"{'='*70}\n")