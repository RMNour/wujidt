import logging
import os
import urllib.request
from datetime import datetime

from app.celery_app import celery_app
from app.database import SessionLocal
from app.enum import JobStatus
from app.models.detected_objects import DetectedObject
from app.models.images import Image
from app.models.job import Job
from app.models.user import User  
from app.services.processing import ImageProcessor
from app.services.embedding import get_embedding
from sense.segment.segmentation import ObjectSegmenter

logger = logging.getLogger(__name__)

sam_checkpoint = "sense/models/sam_vit_b_01ec64.pth"

if not os.path.exists(sam_checkpoint):
    os.makedirs(os.path.dirname(sam_checkpoint), exist_ok=True)
    url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    logger.info("Downloading SAM checkpoint...")
    urllib.request.urlretrieve(url, sam_checkpoint)
    logger.info("SAM download complete.")

segmenter = ObjectSegmenter(sam_model_path=sam_checkpoint)


_MAX_ATTEMPTS = 4  # max_retries=3 means 4 total attempts


@celery_app.task(bind=True, max_retries=3)
def process_image_task(self, job_id: int):
    last_step = "init"
    processor = None
    db = SessionLocal()

    try:
        last_step = "loading_job"
        job = db.query(Job).filter(Job.id == job_id).first()
        if not job:
            logger.error(f"[job:{job_id}] Job record not found in database")
            return {"error": f"Job {job_id} not found"}

        # Increment attempt counter in DB so OOM-killed restarts don't reset it
        job.attempt_count = (job.attempt_count or 0) + 1
        if job.attempt_count > 1:
            job.error_msg = None  # clear previous error on retry
        job.status = JobStatus.PROCESSING
        db.commit()

        logger.info(f"[job:{job_id}] Starting (attempt {job.attempt_count}/{_MAX_ATTEMPTS})")

        last_step = "loading_image"
        image = db.query(Image).filter(Image.id == job.image_id).first()
        if not image:
            raise ValueError(f"Image record {job.image_id} not found in database")

        image_path = "." + image.original_url
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file missing on disk: {image_path}")

        output_dir = f"./outputs/job_{job.id}"

        last_step = "building_processor"
        processor = ImageProcessor(
            segmenter=segmenter,
            db=db,
            job=job,
            image_path=image_path,
            output_dir=output_dir,
        )

        last_step = "processing"
        logger.info(f"[job:{job_id}] Launching pipeline: {image_path} → {output_dir}")
        result = processor.process()
        last_step = result.get("last_step", "processing")

        # Verify output directory was created before declaring success
        image_output_dir = result.get("output_dir", "")
        if not image_output_dir or not os.path.isdir(image_output_dir):
            raise RuntimeError(
                f"Output directory not found after processing: '{image_output_dir}'"
            )

        # Verify background file if the pipeline claimed to produce one
        clean_bg_relative = result.get("clean_background_path")
        if clean_bg_relative:
            full_bg_path = os.path.join(image_output_dir, clean_bg_relative)
            if not os.path.exists(full_bg_path):
                logger.warning(
                    f"[job:{job_id}] Background file missing despite pipeline reporting it: {full_bg_path}"
                )

        last_step = "completed"
        job.status = JobStatus.COMPLETED
        job.processed_count = result["num_objects"]
        job.total_count = result["num_objects"]
        job.completed_at = datetime.utcnow()
        job.last_step = last_step
        db.commit()

        logger.info(f"[job:{job_id}] SUCCESS — {result['num_objects']} objects")

        return {
            "job_id": job_id,
            "status": "completed",
            "num_objects": result["num_objects"],
            "last_step": last_step,
        }

    except Exception as e:
        # Use the processor's finer-grained last_step if available
        if processor is not None and hasattr(processor, "last_step"):
            last_step = processor.last_step

        # Use DB-persisted attempt_count so OOM-killed restarts don't reset the counter
        try:
            job_for_update = db.query(Job).filter(Job.id == job_id).first()
            current_attempt = job_for_update.attempt_count if job_for_update else _MAX_ATTEMPTS
        except Exception:
            current_attempt = _MAX_ATTEMPTS  # assume final if DB unreachable

        is_final_attempt = current_attempt >= _MAX_ATTEMPTS
        logger.error(
            f"[job:{job_id}] FAILED at step '{last_step}' "
            f"(attempt {current_attempt}/{_MAX_ATTEMPTS}, final={is_final_attempt}): {e}",
            exc_info=True,
        )

        try:
            job_for_update = db.query(Job).filter(Job.id == job_id).first()
            if job_for_update:
                job_for_update.error_msg = f"[{last_step}] {e}"
                job_for_update.last_step = last_step
                if is_final_attempt:
                    job_for_update.status = JobStatus.FAILED
                    job_for_update.completed_at = datetime.utcnow()
                db.commit()
        except Exception as db_err:
            logger.error(f"[job:{job_id}] Could not persist failure state: {db_err}")

        if is_final_attempt:
            ImageProcessor.cleanup_progress(job_id)
            raise e  # ack the message; don't re-queue

        raise self.retry(exc=e, countdown=5 * (2 ** (current_attempt - 1)))

    finally:
        db.close()


@celery_app.task(bind=True, max_retries=3)
def generate_object_embedding(self, object_id: int, image_path: str, bbox: dict = None):
    db = SessionLocal()

    try:
        if image_path.startswith("/"):
            image_path = "." + image_path

        if bbox:
            from PIL import Image as PILImage
            import io
            img = PILImage.open(image_path).convert("RGB")
            x, y, w, h = int(bbox["x"]), int(bbox["y"]), int(bbox["width"]), int(bbox["height"])
            crop = img.crop((x, y, x + w, y + h))
            buf = io.BytesIO()
            crop.save(buf, format="JPEG")
            from app.services.embedding import get_embedding_from_bytes
            embedding = get_embedding_from_bytes(buf.getvalue())
        else:
            embedding = get_embedding(image_path)

        db.query(DetectedObject).filter(
            DetectedObject.object_id == object_id
        ).update({"embedding": embedding})
        db.commit()

        logger.info(f"[embedding] object {object_id} done")
        return {"status": "success", "object_id": object_id}

    except Exception as e:
        logger.error(f"[embedding] object {object_id} failed: {e}", exc_info=True)
        raise self.retry(exc=e, countdown=2 ** self.request.retries)

    finally:
        db.close()
