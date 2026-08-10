# Wujidt (وجدت)

**An AI-powered multimodal lost-and-found platform for Hajj & Umrah pilgrims**

Wujidt lets pilgrims report and search for lost items using a photo — no text description required, no shared language needed between the person who lost an item and the staff who found it. The system automatically detects, segments, and semantically matches items using computer vision, cutting through the language barrier that makes traditional lost-and-found forms unusable in a 180+ nationality environment like Hajj.

## Overview

Every year, over 2 million pilgrims from more than 180 countries gather for Hajj. Lost belongings — passports, medication, personal items — are a daily reality, and the existing infrastructure is a basic text-form portal with no matching mechanism. Wujidt replaces that with an end-to-end AI pipeline: submit a photo, get ranked visual matches in under 200ms.

**Pipeline:** Image ingestion → YOLO11x (fine-tuned) + YOLO26 ensemble object detection → SAM segmentation → LaMa background inpainting → CLIP embedding → Gemini-based description → pgvector similarity search

**Results (held-out evaluation):**
- **137ms** median end-to-end search latency (160ms p95)
- **462** indexed object crops from 71 real-world photos
- Full asynchronous pipeline (FastAPI + Celery + Redis + PostgreSQL/pgvector)

## My Contribution — AI Detection & Segmentation

This was a 5-person team project. I was responsible for the **entire object detection and segmentation stage** of the pipeline:

- Fine-tuned **YOLO11x** on a ~80,000-image dataset, and combined it in an ensemble with **YOLO26** (an off-the-shelf 80-class detector), merging both models' detections for improved coverage and accuracy
- Implemented the **SAM (Segment Anything)**-based instance segmentation stage, using YOLO's bounding boxes as spatial prompts to generate precise object masks
- Handled object outlining/isolation so that downstream CLIP embeddings represent clean, background-free objects rather than full cluttered scenes

The rest of the pipeline (CLIP embedding, Gemini descriptions, FastAPI/Celery backend, pgvector search, Flutter app) was built by the rest of the team.

## Tech Stack

`YOLO11x` `YOLO26` `SAM (Segment Anything)` `CLIP` `Google Gemini API` `FastAPI` `Celery + Redis` `PostgreSQL + pgvector` `Docker` `Flutter`

## Links

- [ [Full Documentation](#)](https://docs.google.com/document/d/1tuXXsKTbhA_VSoWjkJQB5lgahR9F5H45apRE3ZEeVXQ/edit?usp=sharing)
- [ [Figma Design](#)](https://www.figma.com/design/TklRr16XWQaDClV95NIqrG/isense?node-id=436-5856&p=f&t=Cf138ylZI8474TA3-0)
- [ [Presentation](#)](https://www.figma.com/slides/DKVy21cuHrhJm1IQ7Upuc3)

## License

Apache License — see [LICENSE](./LICENSE) for details.
