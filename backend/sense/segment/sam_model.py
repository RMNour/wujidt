"""
SAM Model Wrapper
Handles loading and using Segment Anything Model
"""

import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor

class SAMModel:
    def __init__(self, model_path: str, model_type: str = "vit_b", device: str = "cuda"):
        """
        Initialize SAM model
        
        Args:
            model_path: Path to SAM checkpoint
            model_type: Model variant (vit_b, vit_l, vit_h)
            device: Device to run on (cuda/cpu)
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_type = model_type
        self.model_path = model_path
        
        print(f"Loading SAM ({model_type}) on {self.device}...")
        
        # Load SAM model
        self.sam = sam_model_registry[model_type](checkpoint=model_path)
        self.sam.to(device=self.device)
        
        # Initialize predictor
        self.predictor = SamPredictor(self.sam)
        
        print(" SAM model loaded successfully")
        
        if self.device == "cuda":
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    def set_image(self, image: np.ndarray):
        """Set image for segmentation"""
        self.predictor.set_image(image)
    
    def predict_from_box(self, box: np.ndarray, point_coords: np.ndarray = None, point_labels: np.ndarray = None):
        """
        Generate mask from bounding box + optional point prompts.
        Uses multimask_output=True and returns the best mask by IoU score.

        Args:
            box: Bounding box [x1, y1, x2, y2]
            point_coords: Optional point prompts, shape (N, 2)
            point_labels: Optional point labels, shape (N,) — 1=positive, 0=negative

        Returns:
            (mask, score) — best mask by SAM IoU confidence
        """
        masks, scores, logits = self.predictor.predict(
            box=np.array(box),
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True
        )

        if len(masks) > 0:
            best_idx = np.argmax(scores)
            return masks[best_idx], float(scores[best_idx])
        return None, 0.0
    
    def predict_from_points(self, points: np.ndarray, labels: np.ndarray):
        """
        Generate mask from point prompts
        
        Args:
            points: Point coordinates [[x, y], ...]
            labels: Point labels (1=foreground, 0=background)
            
        Returns:
            Binary mask array
        """
        masks, scores, logits = self.predictor.predict(
            point_coords=points,
            point_labels=labels,
            multimask_output=True
        )
        
        # Return best mask
        best_idx = np.argmax(scores)
        return masks[best_idx], scores[best_idx]