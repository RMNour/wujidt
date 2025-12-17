from fastapi import APIRouter , HTTPException, Depends , File , UploadFile
from app.database import get_db , Session
from app.models.user import User
from app.models.images import Image
from app.schemas.image import ImageUploadResponse
from app.schemas.user import TokenResponse
from app.services.storage import validate_image , store_file
from app.services.auth import get_current_user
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
        file_name = original_url,
        message = "Image uploaded successfully"
    )
