from app.celery_app import celery_app
from app.database import SessionLocal
from app.models.user import User
from app.models.job import Job
from app.models.images import Image
from app.enum import JobStatus
from datetime import datetime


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
        
        
        import time
        time.sleep(5)
        
        
        job.status = JobStatus.COMPLETED
        job.processed_count = 0
        job.completed_at = datetime.utcnow()
        db.commit()
        
        return {
            "job_id":job_id,
            "status":"completed",
            "message":"Image processed successfully"
        }
        
    except Exception as e:
        job = db.query(Job).filter(Job.id == job_id).first()
        if job:
            job.status = JobStatus.FAILED
            job.error_msg = str(e)
            job.completed_at = datetime.utcnow()
            db.commit()
        
        return {"error": str(e)}
    
    finally:
        db.close()