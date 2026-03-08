from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from datetime import datetime
from app.database import get_db
from app.models.images import Image
from app.models.user import User
from app.schemas.image import ImagePublish, ImageResponse, PublicImageResponse
from app.services.auth import get_current_user

router = APIRouter()

# Publish: mark image as public + attach location
@router.post("/{image_id}/publish", response_model=ImageResponse)
def publish_image(image_id: int, data: ImagePublish,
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
    image.latitude = data.latitude
    image.longitude = data.longitude
    image.location_name = data.location_name
    image.description = data.description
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
@router.get("/feed", response_model=List[PublicImageResponse])
def get_public_feed(page: int = 1, limit: int = 20,
                    db: Session = Depends(get_db)):
    offset = (page - 1) * limit
    images = db.query(Image).filter(
        Image.is_public == True
    ).order_by(Image.shared_at.desc()).offset(offset).limit(limit).all()

    return [{
        "id": img.id,
        "user_id": img.user_id,
        "user_name": img.user.user_name,
        "original_url": img.original_url,
        "annotated_url": img.annotated_url,
        "latitude": img.latitude,
        "longitude": img.longitude,
        "location_name": img.location_name,
        "description": img.description,
        "shared_at": img.shared_at,
        "objects_count": len(img.objects),
        "detected_objects": [
            {"object_id": o.object_id, "object_label": o.object_label,
             "confidence_score": float(o.confidence_score)}
            for o in img.objects
        ]
    } for img in images]

# Single public image detail
@router.get("/{image_id}/public", response_model=PublicImageResponse)
def get_public_image(image_id: int, db: Session = Depends(get_db)):
    image = db.query(Image).filter(
        Image.id == image_id, Image.is_public == True
    ).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
    return {
        "id": image.id, "user_id": image.user_id,
        "user_name": image.user.user_name,
        "original_url": image.original_url,
        "annotated_url": image.annotated_url,
        "latitude": image.latitude, "longitude": image.longitude,
        "location_name": image.location_name,
        "description": image.description, "shared_at": image.shared_at,
        "objects_count": len(image.objects),
        "detected_objects": [
            {"object_id": o.object_id, "object_label": o.object_label,
             "segmented_image_url": o.segmented_image_url,
             "confidence_score": float(o.confidence_score),
             "object_metadata": o.object_metadata}
            for o in image.objects
        ]
    }

# My shared images
@router.get("/my-shared", response_model=List[ImageResponse])
def get_my_shared(current_user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    return db.query(Image).filter(
        Image.user_id == current_user.id,
        Image.is_public == True
    ).order_by(Image.shared_at.desc()).all()