from fastapi import APIRouter, HTTPException, Depends
from app.database import get_db, Session
from app.models.job import Job
from app.schemas.job import JobResponse
from app.services.processing import ImageProcessor

router = APIRouter()


@router.get("/{job_id}", response_model=JobResponse)
def get_job_status(job_id: int, db: Session = Depends(get_db)):
    job_db = db.query(Job).filter(Job.id == job_id).first()
    if not job_db:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResponse.model_validate(job_db)


@router.get("/{job_id}/progress")
def get_job_progress(job_id: int, db: Session = Depends(get_db)):
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    progress = ImageProcessor.get_progress(job_id)
    if not progress:
        return {
            "job_id": job_id,
            "status": job.status.value,
            "current": job.processed_count or 0,
            "total": job.total_count or 0,
            "current_label": "Waiting...",
            "last_step": job.last_step,
            "percentage": 0,
        }

    percentage = (
        round(progress["current"] / progress["total"] * 100, 2)
        if progress["total"] > 0
        else 0
    )
    return {
        "job_id": job_id,
        "status": progress["status"],
        "current": progress["current"],
        "total": progress["total"],
        "current_label": progress["current_label"],
        "last_step": progress.get("last_step"),
        "percentage": percentage,
    }