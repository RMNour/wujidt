# Models

## Used Models

| Model | Variant | Version | Size | Purpose |
|---|---|---|---|---|
| **YOLO** | YOLOv8n | `ultralytics==8.3.248` | ~7 MB | Object detection |
| **SAM** | ViT-B | `segment-anything==1.0` | 358 MB | Object segmentation |
| **CLIP** | ViT-B-32 (OpenAI weights) | `open-clip-torch` | ~360 MB | Image embeddings |
| **LaMa** | simple-lama-inpainting | unpinned | ~200 MB | Background inpainting |

**Total disk: ~925 MB**

> Disk size = compressed checkpoint file on storage.
> RAM size at runtime is larger — see [04-memory.md](04-memory.md).

## Weights & Sources

| Model | Checkpoint | Source |
|---|---|---|
| YOLO | `yolov8n.pt` | Auto-downloaded via Ultralytics hub |
| SAM | `sense/models/sam_vit_b_01ec64.pth` | [dl.fbaipublicfiles.com](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) |
| CLIP | Auto-cached by `open_clip` | OpenAI via `open_clip.create_model_and_transforms` |
| LaMa | Auto-downloaded by `simple-lama-inpainting` | HuggingFace |

## Notes

- CLIP and LaMa are pre-downloaded at Docker build time (see `backend/Dockerfile`)
- LaMa falls back to OpenCV TELEA inpainting if unavailable
- `configs/config.yaml` references SAM ViT-H — but ViT-B is what's actually loaded in `backend/app/tasks.py`
