from app.celery_app import celery_app
from app.database import SessionLocal
from app.models.user import User
from app.models.job import Job
from app.models.images import Image
from app.enum import JobStatus
from datetime import datetime
import os
import urllib.request
from sense.segment.segmentation import ObjectSegmenter
from app.models.detected_objects import DetectedObject
from app.services.processing import ImageProcessor
from app.services.embedding import get_embedding


sam_checkpoint = "sense/models/sam_vit_b_01ec64.pth"

if not os.path.exists(sam_checkpoint):
    os.makedirs(os.path.dirname(sam_checkpoint), exist_ok=True)
    url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    print("Downloading SAM checkpoint...")
    urllib.request.urlretrieve(url, sam_checkpoint)
    print("Download complete.")    

segmenter = ObjectSegmenter(
    sam_model_path=sam_checkpoint,
)

@celery_app.task(bind=True)
def process_image_task(self,job_id: int):
    
    db = SessionLocal()
    
    try:
        job = db.query(Job).filter(Job.id == job_id).first()
        
        if not job : 
            return {"error" : f"Job {job_id} not found"}
        
        job.status = JobStatus.PROCESSING
        db.commit()
        
        image = db.query(Image).filter(Image.id == job.image_id).first()
        if not image :
            job.status = JobStatus.FAILED
            job.error_msg = "Image not found"
            db.commit()
            return {"error" : "Image not found"}
        
        image_path = "." + image.original_url
        output_dir = f"./outputs/job_{job.id}"
        
        processor = ImageProcessor(
            segmenter=segmenter,
            db=db,
            job=job,
            image_path=image_path,
            output_dir=output_dir
        )
        
        result = processor.process()
        
        job.status = JobStatus.COMPLETED
        job.processed_count = result["num_objects"]
        job.total_count = result["num_objects"]
        job.completed_at = datetime.utcnow()
        
        db.commit()
                
        return {
            "job_id": job_id,
            "status": "completed",
            "num_objects": result["num_objects"],
            "output_dir": result["output_dir"],
            "message": "Image processed successfully"
        }
        
        
    except Exception as e:
        job = db.query(Job).filter(Job.id == job_id).first()
        if job:
            job.status = JobStatus.FAILED
            job.error_msg = str(e)
            job.completed_at = datetime.utcnow()
            db.commit()
            
        ImageProcessor.cleanup_progress(job_id)
        
        return {"error": str(e)}
    
    finally:
        db.close()
        
@celery_app.task(bind=True, max_retries=3)
def generate_object_embedding(self, object_id: int, image_path: str, bbox: dict = None):

    db = SessionLocal()

    try:
        if image_path.startswith("/"):
            image_path = "." + image_path

        if bbox:
            # Crop original image using YOLO/SAM bbox — keeps stored embeddings
            # consistent with search query embeddings (both are bbox crops)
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
        
        print(f"Embedding generated for object {object_id}")
        return {"status": "success", "object_id": object_id}
        
    except Exception as e:
        print(f"Failed to generate embedding for object {object_id}: {e}")
        raise self.retry(exc=e, countdown=2 ** self.request.retries)
        
    finally:
        db.close()