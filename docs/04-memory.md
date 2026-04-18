# Memory Requirements

## Why RAM > Disk Size

Checkpoint files on disk are serialized, sometimes compressed weight blobs.
When PyTorch loads them it:
- Deserializes weights into full **float32 tensors** (4 bytes per parameter)
- Allocates **runtime buffers** (attention maps, intermediate activations)
- Holds **gradient + optimizer state structures** even in inference mode

This typically makes RAM usage **1.5–2× the checkpoint size** per model.

## Runtime RAM Breakdown

| Component | Disk (checkpoint) | RAM (runtime) |
|---|---|---|
| SAM ViT-B | 358 MB | ~700 MB |
| CLIP ViT-B-32 | ~360 MB | ~600 MB |
| LaMa | ~200 MB | ~400 MB |
| YOLO YOLOv8n | ~7 MB | ~100 MB |
| PyTorch framework | — | ~300–500 MB |
| FastAPI + Celery workers | — | ~200 MB |
| Redis | — | ~50 MB |
| OS + Python runtime | — | ~200 MB |
| **Total** | **~925 MB** | **~2.5–3 GB** |

## Minimum Server Requirements

| Use case | RAM |
|---|---|
| Bare minimum (will be tight) | 4 GB |
| Comfortable single-user | 8 GB |
| Production / concurrent requests | 16 GB+ |

> A free-tier server (512 MB–1 GB) will crash on startup — CLIP + SAM alone exceed 1 GB combined RAM.

## Notes

- All 4 models are loaded simultaneously at startup (not lazily) — see `backend/app/main.py` and `backend/app/tasks.py`
- Each Celery worker process loads its own copy of the models — multiple workers multiply RAM usage
- GPU inference (if available) offloads model weights to VRAM, freeing system RAM significantly
