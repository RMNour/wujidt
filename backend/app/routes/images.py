from fastapi import APIRouter , HTTPException, Depends , File , UploadFile
from app.database import get_db , Session
from app.models.user import User
from app.models.images import Image
from app.schemas.image import ImageUploadResponse , ImageListResponse , ImageResponse
from app.schemas.user import TokenResponse
from app.services.storage import validate_image , store_file
from app.services.auth import get_current_user
from app.services.storage import UPLOAD_DESTINATION
import os
router = APIRouter()

@router.post("/upload-image", response_model = ImageUploadResponse)
async def upload(file: UploadFile = File(...),current_user: User = Depends(get_current_user),db: Session = Depends(get_db)):
    validate_image(file)

    original_url = await store_file(file)
    image_db = Image(
        user_id=current_user.id,
        original_url=original_url,
        annotated_url=None,
        total_cost=None,
        #image_metadata=extract_image_metadata(file)
    )
    db.add(image_db)
    db.commit()
    db.refresh(image_db)

    return ImageUploadResponse(
        id = current_user.id,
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
    try:
        file_name = image.original_url.split("/")[-1]
        file_path = os.join(UPLOAD_DESTINATION,file_name)
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e :
        print(f"Error deleting file: {e}")
    
    db.delete(image)
    db.commit()
    return {"Image Deleted Successfully"}


        
        
    