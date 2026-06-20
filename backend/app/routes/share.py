from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from datetime import datetime
from app.database import get_db
from app.models.images import Image
from app.models.user import User
from app.schemas.image import ImagePublish, ImageResponse, ImageListResponse, ImageWithObjectsResponse, ImageWithObjectsListResponse
from app.schemas.detected_objects import DetectedObjectsListResponse
from app.services.auth import get_current_user

router = APIRouter()

# Publish: mark image as public + attach location
@router.post("/{image_id}/publish", response_model=ImageResponse)
def publish_image(image_id: int,
                  current_user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    image = db.query(Image).filter(
        Image.id == image_id,
        Image.user_id == current_user.id
    ).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
    if not image.annotated_url:
        raise HTTPException(status_code=400, detail="Image processing not complete")

    image.is_public = True
    image.shared_at = datetime.utcnow()
    db.commit()
    db.refresh(image)
    return image

# Unpublish: flip is_public back to False
@router.post("/{image_id}/unpublish")
def unpublish_image(image_id: int,
                    current_user: User = Depends(get_current_user),
                    db: Session = Depends(get_db)):
    image = db.query(Image).filter(
        Image.id == image_id,
        Image.user_id == current_user.id
    ).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
    image.is_public = False
    db.commit()
    return {"message": "Image unpublished successfully"}

# Public feed: all public images, newest first, paginated
@router.get("/feed", response_model=ImageWithObjectsListResponse)
def get_public_feed(page: int = 1, limit: int = 20,
                    db: Session = Depends(get_db)):
    offset = (page - 1) * limit
    images = db.query(Image).filter(
        Image.is_public == True
    ).order_by(Image.shared_at.desc()).offset(offset).limit(limit).all()
    items = [
        ImageWithObjectsResponse(
            **ImageResponse.model_validate(img).model_dump(),
            objects=img.objects,
            objects_total=len(img.objects),
            publisher_username=img.user.user_name if img.user else None,
            publisher_phone=img.user.phone_number if img.user else None,
            publisher_profile_picture=img.user.profile_picture if img.user else None,
        )
        for img in images
    ]
    return ImageWithObjectsListResponse(images=items, total=len(items))

# Single public image detail
@router.get("/{image_id}/public", response_model=DetectedObjectsListResponse)
def get_public_image(image_id: int, db: Session = Depends(get_db)):
    image = db.query(Image).filter(
        Image.id == image_id, Image.is_public == True
    ).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
    return DetectedObjectsListResponse(
        image_id=image.id,
        objects=image.objects,
        total=len(image.objects),
    )

# My shared images
@router.get("/my-shared", response_model=ImageWithObjectsListResponse)
def get_my_shared(current_user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    images = db.query(Image).filter(
        Image.user_id == current_user.id,
        Image.is_public == True
    ).order_by(Image.shared_at.desc()).all()
    items = [
        ImageWithObjectsResponse(
            **ImageResponse.model_validate(img).model_dump(),
            objects=img.objects,
            objects_total=len(img.objects),
        )
        for img in images
    ]
    return ImageWithObjectsListResponse(images=items, total=len(items))