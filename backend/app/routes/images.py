from fastapi import APIRouter , HTTPException, Depends , File , Form , UploadFile
from app.database import get_db , Session
from app.models.user import User
from app.models.images import Image
from app.models.job import Job
from app.enum import JobStatus
from app.schemas.image import ImageUploadResponse , ImageListResponse , ImageResponse
from app.schemas.user import TokenResponse
from app.services.storage import validate_image , store_file , delete_file
from app.services.auth import get_current_user
from app.services.storage import UPLOAD_DIR
from app.models.detected_objects import DetectedObject
from app.schemas.detected_objects import DetectedObjectsListResponse
import os
from app.tasks import process_image_task
router = APIRouter()

@router.post("/upload-image", response_model = ImageUploadResponse)
async def upload(
    file: UploadFile = File(...),
    latitude: float | None = Form(None),
    longitude: float | None = Form(None),
    location_name: str | None = Form(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    validate_image(file)

    original_url = await store_file(file)
    image_db = Image(
        user_id=current_user.id,
        original_url=original_url,
        annotated_url=None,
        total_cost=None,
        latitude=latitude,
        longitude=longitude,
        location_name=location_name,
    )
    db.add(image_db)
    db.commit()
    db.refresh(image_db)
    
    job = Job(
        image_id = image_db.id,
        status = JobStatus.QUEUED
    )

    db.add(job)
    db.commit()
    db.refresh(job)
    
    
    process_image_task.delay(job.id)
    
    return ImageUploadResponse(
        id = current_user.id,
        job_id=job.id,
        image_id = image_db.id,
        file_name = original_url,
        message = "Image uploaded successfully"
    )

@router.get("/",response_model=ImageListResponse)
def get_images(current_user:User = Depends(get_current_user)):
    
    images_list = ImageListResponse(
        images = current_user.images,
        total = len(current_user.images)
    )
    return images_list
    

@router.get("/{image_id}",response_model=ImageResponse)
def get_image(image_id:int,current_user:User = Depends(get_current_user),db:Session=Depends(get_db)):
    image = db.query(Image).filter(Image.id==image_id,Image.user_id==current_user.id).first()
    if not image:
        raise HTTPException(status_code=404,detail="Image not found")

    image_response = ImageResponse.model_validate(image)
    return image_response
    
   
 
@router.delete("/{image_id}")
def delete_image(image_id:int,current_user:User = Depends(get_current_user),db:Session=Depends(get_db)):
    image = db.query(Image).filter(Image.id==image_id,Image.user_id==current_user.id).first()
    
    if not image:
        raise HTTPException(status_code=404,detail="Image not found")
    delete_file(image.original_url)
    
    db.delete(image)
    db.commit()
    return {"Image Deleted Successfully"}



@router.get("/{image_id}/objects", response_model=DetectedObjectsListResponse)
def get_image_objects(
    image_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    image = db.query(Image).filter(
        Image.id == image_id,
        Image.user_id == current_user.id
    ).first()
    
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
    
    objects = db.query(DetectedObject).filter(
        DetectedObject.image_id == image_id
    ).all()
    
    return DetectedObjectsListResponse(
        image_id=image_id,
        objects=objects,
        total=len(objects)
    )


        
        
    