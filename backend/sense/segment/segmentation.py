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
        try:
            from simple_lama_inpainting import SimpleLama
            self.lama = SimpleLama()
            print("   LaMa model loaded successfully")
        except Exception as e:
            print(f"   Warning: LaMa not available ({e}), background inpainting disabled")
            self.lama = None
        print("\n All models loaded successfully\n")
    
    def segment_image(self, image: np.ndarray, verbose: bool = True):
        """Detect and segment all objects using a two-pass approach.

        Pass 1: segment small objects on the original image.
        Pass 2: inpaint small objects out of the image, then segment large
                objects on the cleaned image so SAM sees complete surfaces.
        """
        h, w = image.shape[:2]

        if verbose:
            print(f"  Image size: {w}x{h}")
            print(f"  [1/3] Detecting objects with YOLO...")

        try:
            detections, yolo_result = self.yolo.detect(image, verbose=False)

            if verbose:
                print(f"   YOLO detected {len(detections)} objects")

            if len(detections) == 0:
                return {'masks': [], 'labels': [], 'scores': [],
                        'small_count': 0, 'large_count': 0, 'cleaned_image': None}

            # Annotate each detection with its bbox area
            for det in detections:
                box = det['box']
                det['bbox_area'] = (box[2] - box[0]) * (box[3] - box[1])

            # Split into small vs large:
            # "large" = top 30% by bbox area AND at least 15% of image area
            areas = [det['bbox_area'] for det in detections]
            area_threshold = np.percentile(areas, 70)
            min_large_area = h * w * 0.15

            small_detections, large_detections = [], []
            for det in detections:
                if det['bbox_area'] >= area_threshold and det['bbox_area'] >= min_large_area:
                    large_detections.append(det)
                else:
                    small_detections.append(det)

            if verbose:
                print(f"  [2/3] Pass 1: Segmenting {len(small_detections)} small objects...")

            # ── Pass 1: small objects on original image ───────────────────────
            self.sam.set_image(image)

            small_masks, small_labels, small_scores = [], [], []

            for i, det in enumerate(small_detections):
                try:
                    original_box = det['box']
                    expanded_box = expand_bbox(original_box, image.shape, expand_ratio=0.25)
                    cx = (original_box[0] + original_box[2]) / 2
                    cy = (original_box[1] + original_box[3]) / 2
                    point_coords = np.array([[cx, cy]], dtype=float)
                    point_labels = np.array([1])

                    mask, sam_score = self.sam.predict_from_box(
                        expanded_box,
                        point_coords=point_coords,
                        point_labels=point_labels,
                    )

                    if mask is not None:
                        small_masks.append(mask)
                        small_labels.append(det['label'])
                        small_scores.append(det['confidence'])
                        if verbose:
                            print(f"    [{i+1}/{len(small_detections)}] {det['label']} ✓")
                except Exception as e:
                    print(f"      Error processing small object {i+1}: {e}")
                    continue

            # ── Pass 2: large objects on cleaned image ────────────────────────
            cleaned_image = None

            if len(large_detections) > 0:
                if verbose:
                    print(f"  [3/3] Pass 2: Cleaning image for {len(large_detections)} large objects...")

                # Build combined mask of all small objects
                combined_small_mask = np.zeros((h, w), dtype=np.uint8)
                for m in small_masks:
                    combined_small_mask = np.bitwise_or(combined_small_mask, m.astype(np.uint8))

                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                dilated_small_mask = cv2.dilate(combined_small_mask, kernel, iterations=1)
                total_mask_pixels = int(dilated_small_mask.sum())

                if hasattr(self, 'lama') and self.lama is not None and total_mask_pixels > 5000:
                    if verbose:
                        print(f"    Using LaMa to clean {total_mask_pixels} pixels...")
                    from PIL import Image as PILImage
                    pil_image = PILImage.fromarray(image)
                    pil_mask = PILImage.fromarray((dilated_small_mask * 255).astype(np.uint8))
                    cleaned_image = np.array(self.lama(pil_image, pil_mask))
                else:
                    if verbose:
                        print(f"    Using TELEA to clean {total_mask_pixels} pixels...")
                    inpaint_mask_255 = (dilated_small_mask * 255).astype(np.uint8)
                    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    cleaned_bgr = cv2.inpaint(bgr, inpaint_mask_255, 7, cv2.INPAINT_TELEA)
                    cleaned_image = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)

                if verbose:
                    print(f"    Image cleaned. Segmenting large objects...")

                self.sam.set_image(cleaned_image)

                large_masks, large_labels, large_scores = [], [], []

                for i, det in enumerate(large_detections):
                    try:
                        original_box = det['box']
                        expanded_box = expand_bbox(original_box, image.shape, expand_ratio=0.10)
                        cx = (original_box[0] + original_box[2]) / 2
                        cy = (original_box[1] + original_box[3]) / 2
                        point_coords = np.array([[cx, cy]], dtype=float)
                        point_labels = np.array([1])

                        mask, sam_score = self.sam.predict_from_box(
                            expanded_box,
                            point_coords=point_coords,
                            point_labels=point_labels,
                        )

                        if mask is not None:
                            large_masks.append(mask)
                            large_labels.append(det['label'])
                            large_scores.append(det['confidence'])
                            if verbose:
                                print(f"    [{i+1}/{len(large_detections)}] {det['label']} ✓ (on cleaned image)")
                    except Exception as e:
                        print(f"      Error processing large object {i+1}: {e}")
                        continue
            else:
                large_masks, large_labels, large_scores = [], [], []
                if verbose:
                    print(f"  [3/3] No large objects to process")

            all_masks = small_masks + large_masks
            all_labels = small_labels + large_labels
            all_scores = small_scores + large_scores

            if verbose:
                print(f"   Total: {len(all_masks)} masks "
                      f"({len(small_masks)} small + {len(large_masks)} large)")

            return {
                'masks': all_masks,
                'labels': all_labels,
                'scores': all_scores,
                'small_count': len(small_masks),
                'large_count': len(large_masks),
                'cleaned_image': cleaned_image,
            }

        except Exception as e:
            print(f"   Error in segment_image: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def process_image(self, image_path: str, output_dir: str, verbose: bool = True):
   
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
            small_count = result.get('small_count', len(masks))
            cleaned_image = result.get('cleaned_image', None)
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
            filled_masks = []

            for obj_idx, (mask, label, score) in enumerate(zip(masks, labels, scores), 1):
                y_indices, x_indices = np.where(mask)
                if len(y_indices) == 0:
                    filled_masks.append(mask)
                    continue

                x_min, x_max = int(x_indices.min()), int(x_indices.max())
                y_min, y_max = int(y_indices.min()), int(y_indices.max())

                # Small objects use original image; large objects use cleaned image
                is_large = obj_idx > small_count
                source_image = (cleaned_image if cleaned_image is not None else image) if is_large else image

                smoothed_mask = smooth_mask_edges(mask.astype(np.uint8), kernel_size=5)

                # Fill any remaining internal holes
                from scipy import ndimage as _ndimage
                filled_mask = _ndimage.binary_fill_holes(smoothed_mask).astype(np.uint8)

                internal_holes = (filled_mask - smoothed_mask).astype(np.uint8)
                if internal_holes.sum() > 0:
                    hole_mask_255 = (cv2.dilate(
                        internal_holes,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                    ) * 255).astype(np.uint8)
                    bgr = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR)
                    inpainted_bgr = cv2.inpaint(bgr, hole_mask_255, 7, cv2.INPAINT_TELEA)
                    source_image_final = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
                else:
                    source_image_final = source_image

                filled_masks.append(filled_mask)
                area = int(np.sum(filled_mask))

                mask_path = f"{image_output_dir}/masks/{base_name}_mask_{obj_idx:03d}_{label}.png"
                save_mask(filled_mask, mask_path)

                rgba_object, bbox = extract_object_with_mask(source_image_final, filled_mask, padding=15)
                obj_path = None
                if rgba_object is not None:
                    obj_path = f"{image_output_dir}/objects/{base_name}_obj{obj_idx:03d}_{label}_conf{score:.2f}.png"
                    Image.fromarray(rgba_object, 'RGBA').save(obj_path)

                h, w = image.shape[:2]
                hole_pixels = int(internal_holes.sum())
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
                    "object_path": obj_path,
                    "holes_filled": int(hole_pixels > 0),
                    "hole_pixels_filled": hole_pixels,
                    "overlapping_objects": 0,
                }
                objects_data.append(obj_data)

                if verbose and obj_idx <= 5:
                    pass_tag = "large/cleaned" if is_large else "small"
                    holes_info = f", {hole_pixels}px holes filled" if hole_pixels > 0 else ""
                    print(f"     [{obj_idx}/{num_objects}] {label} ({pass_tag}, area: {area}px{holes_info})")

            if verbose and num_objects > 5:
                print(f"    ... and {num_objects - 5} more objects")

            # Compute layer_order per object (y_max heuristic: lower in image = higher z-index)
            layer_orders = [0] * len(masks)
            y_max_per_mask = []
            for mask in masks:
                y_idx, _ = np.where(mask)
                y_max_per_mask.append(int(y_idx.max()) if len(y_idx) > 0 else 0)
            sorted_mask_indices = sorted(range(len(masks)), key=lambda i: y_max_per_mask[i])
            for layer_idx, mask_idx in enumerate(sorted_mask_indices, 1):
                layer_orders[mask_idx] = layer_idx
            for i, obj_data in enumerate(objects_data):
                obj_data["layer_order"] = layer_orders[i]

            # LaMa background inpainting — remove all objects from the scene
            clean_background_path = None
            if self.lama is not None:
                try:
                    import cv2 as _cv2
                    from PIL import Image as PILImage

                    combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)
                    for mask in filled_masks:
                        combined_mask = np.logical_or(combined_mask, mask).astype(np.uint8)
                    combined_mask = (combined_mask * 255).astype(np.uint8)

                    kernel = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (20, 20))
                    dilated_mask = _cv2.dilate(combined_mask, kernel)

                    image_pil = PILImage.fromarray(image)   # already RGB
                    mask_pil = PILImage.fromarray(dilated_mask)

                    result_pil = self.lama(image_pil, mask_pil)

                    bg_path = f"{image_output_dir}/background/{base_name}_clean_bg.jpg"
                    result_pil.save(bg_path, quality=95)
                    clean_background_path = f"background/{base_name}_clean_bg.jpg"

                    if verbose:
                        print(f"   Background saved: {bg_path}")
                except Exception as e:
                    print(f"   Warning: LaMa inpainting failed: {e}")
                    import traceback
                    traceback.print_exc()

            try:
                json_path = f"{image_output_dir}/segmentation_data.json"
                create_segmentation_json(
                    img_name, image.shape, masks, labels, scores, json_path,
                    clean_background_path=clean_background_path,
                    layer_orders=layer_orders,
                )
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
                "output_dir": image_output_dir,
                "clean_background_path": clean_background_path,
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