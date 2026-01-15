from fastapi import APIRouter , HTTPException, Depends , File , UploadFile
from app.database import get_db , Session
from app.models.user import User
from app.models.images import Image
from app.models.detected_objects import DetectedObject
from app.schemas.user import TokenResponse
from app.schemas.similar_products import SimilarProductsResponseList
from app.services.auth import get_current_user
from sense.search.visual_search import find_similar_products
import os
router = APIRouter()


@router.get("/{image_id}/{obj_id}/similar-products",response_model=SimilarProductsResponseList)
def get_similar_products(image_id:int,obj_id:int,current_user:User=Depends(get_current_user),db:Session=Depends(get_db)):
    
    image = db.query(Image).filter(
        Image.id == image_id,
        Image.user_id == current_user.id
    ).first()
    
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")
    
    detected_object = db.query(DetectedObject).filter(DetectedObject.object_id==obj_id,DetectedObject.image_id==image_id).first()
    
    if not detected_object:
        raise HTTPException(status_code=404, detail="Object not found")
    
    metadata = detected_object.object_metadata or {}
    if metadata.get("similar_products"):
        return SimilarProductsResponseList(
            object_id=obj_id,
            label=detected_object.object_label,
            products=metadata["similar_products"],
            cached=True
        )
        
    object_path = detected_object.segmented_image_url
    if not object_path:
        raise HTTPException(status_code=400, detail="Object image not available")
    
    file_path = "." + object_path  
    
    try:
        products = find_similar_products(file_path, max_results=10)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Object image file not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")
    
    metadata["similar_products"] = products
    detected_object.object_metadata = metadata
    db.commit()
    
    return SimilarProductsResponseList(
        object_id=obj_id,
        label=detected_object.object_label,
        products=products,
        cached=False
    )