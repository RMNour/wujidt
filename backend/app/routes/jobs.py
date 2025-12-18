from fastapi import APIRouter , HTTPException, Depends
from app.database import get_db , Session
from app.models.job import Job
from app.models.user import User
from app.schemas.job import JobResponse
from app.services.auth import get_current_user
import os
router = APIRouter()


@router.get("/{job_id}",response_model=JobResponse)
def get_job_status(job_id:int,db:Session=Depends(get_db)):
    
    job_db = db.query(Job).filter(Job.id==job_id).first()
    
    if not job_db :
        raise HTTPException(status_code=404,detail="Job not found")
    
    job = JobResponse.model_validate(job_db)
    return job



        
        
    