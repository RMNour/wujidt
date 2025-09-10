# Sample Dataset

This folder contains a **tiny dataset** (20–40 images) prepared for quick local training and evaluation.  
It is only meant as an example / demo dataset, not for full-scale training.

---

## File Details

### 1. `samples/images/`
- Contains the raw images used for detection.
- Example: `1071.png`.

### 2. `labels.jsonl`
- Contains bounding box annotations in JSONL format (one JSON object per line).
- Each entry links an image to its bounding boxes and categories.
- Example: 
  - ```json 
  {"image": "1071.png", "objects": [{"class_id": 3, "bbox": [0.043911, 0.152217, 0.087823, 0.274696]}, {"class_id": 6, "bbox": [0.916895, 0.549391, 0.16621, 0.249043]}]}

### 3. `samples/masks/`
  - Each mask has the same filename as its source image (e.g. `12.png` → `12_mask.png` inside `masks/`).  
  - Masks are black everywhere, with white (or colored) regions corresponding to objects of interest.  
  - Purpose:  
    - Provide a pixel-level visualization of bounding boxes.  
    - Useful for segmentation models or quick visual checks of labels.  
    - Example:  
      - Original image: `images/12.png`  
      - Mask: `masks/12_mask.png` (white rectangle showing the bounding box area)  


