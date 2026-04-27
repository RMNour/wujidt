"""
SAM Model Wrapper
Handles loading and using Segment Anything Model
"""
import cv2
import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor

class SAMModel:
    def __init__(self, model_path: str, model_type: str = "vit_b", device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_type = model_type
        self.model_path = model_path
        print(f"Loading SAM ({model_type}) on {self.device}...")
        try:
            self.sam = sam_model_registry[model_type](checkpoint=model_path)
            print("checkpoint loaded")
            self.sam.to(device=self.device)
            print("model moved to device")
            self.predictor = SamPredictor(self.sam)
            print("predictor created")
        except Exception as e:
            print(f"ERROR in SAM init: {e}")
            import traceback
            traceback.print_exc()
            raise

    def set_image(self, image: np.ndarray):
        self.predictor.set_image(image)
    
    def smooth_mask(self, mask: np.ndarray, image: np.ndarray = None) -> np.ndarray:
        """
        - Binary mask: morphological smoothing للـ outline
        - Soft mask: rembg alpha matting للـ object
        """
        mask_uint8 = (mask * 255).astype(np.uint8)

        y_indices, x_indices = np.where(mask_uint8)
        if len(y_indices) == 0:
            self.last_soft_mask = mask.astype(np.float32)
            return (mask_uint8 > 0)

        obj_h = int(y_indices.max() - y_indices.min())
        obj_w = int(x_indices.max() - x_indices.min())
        obj_diag = np.sqrt(obj_w**2 + obj_h**2)

        # ── Binary mask للـ outline ──────────────────────────────
        k = max(3, round(obj_diag * 0.015))
        k = k if k % 2 == 1 else k + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel, iterations=2)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
        blur_k = k if k % 2 == 1 else k + 1
        m = cv2.GaussianBlur(m, (blur_k, blur_k), blur_k / 3.0)
        _, binary = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)

        # ── Soft mask للـ object ─────────────────────────────────
        if image is not None:
            try:
                from rembg import remove
                from PIL import Image as PILImage
                import io

                # crop الـ object بس عشان يكون أسرع
                y1, y2 = max(0, y_indices.min()-10), min(image.shape[0], y_indices.max()+10)
                x1, x2 = max(0, x_indices.min()-10), min(image.shape[1], x_indices.max()+10)
            
                crop_rgb  = image[y1:y2, x1:x2]
                crop_mask = mask_uint8[y1:y2, x1:x2]

                # حول لـ RGBA مع الـ mask كـ alpha hint
                crop_rgba = np.zeros((*crop_rgb.shape[:2], 4), dtype=np.uint8)
                crop_rgba[:, :, :3] = crop_rgb
                crop_rgba[:, :, 3]  = crop_mask

                pil_img = PILImage.fromarray(crop_rgba, 'RGBA')
                result  = remove(pil_img)
                result_np = np.array(result)

                # استخرج الـ alpha channel
                soft_full = np.zeros(mask_uint8.shape, dtype=np.float32)
                soft_full[y1:y2, x1:x2] = result_np[:, :, 3].astype(np.float32) / 255.0
                self.last_soft_mask = soft_full

            except Exception as e:
                print(f"rembg failed: {e}, falling back to binary")
                self.last_soft_mask = (binary > 0).astype(np.float32)
        else:
            self.last_soft_mask = (binary > 0).astype(np.float32)

        return (binary > 0)
    
    def predict_from_box(self, box: np.ndarray, image: np.ndarray = None):
        masks, scores, logits = self.predictor.predict(
            box=box,
            multimask_output=False
        )
    
        if len(masks) > 0:
            smooth = self.smooth_mask(masks[0], image=image)
            return smooth, scores[0]
        return None, 0.0
    
    def predict_from_points(self, points: np.ndarray, labels: np.ndarray):
        masks, scores, logits = self.predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True
        )
        best_idx = np.argmax(scores)
        return masks[best_idx], scores[best_idx]