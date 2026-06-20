from fastapi import APIRouter , HTTPException, Depends, UploadFile, File, Form
from typing import Optional
from app.schemas.user import UserCreate , UserLogin , UserResponse, TokenResponse, ChangePasswordRequest, UserProfileResponse
from app.schemas.image import ImageResponse
from app.models.images import Image
from app.database import get_db , Session
from app.models.user import User
from app.services.auth import hash_password , verify_password , generate_token, get_current_user
from app.services.storage import validate_image, store_file, delete_file
router = APIRouter()

@router.post("/signup" , response_model= TokenResponse)
def signup(user : UserCreate , db : Session =  Depends(get_db)):
   if db.query(User).filter(User.email==user.email).first():
       raise HTTPException(status_code=400,detail="Email Already Exists")
   
   hashed_password = hash_password(user.password)


   db_user = User(
       email = user.email,
       password = hashed_password,
       user_name = user.user_name,
       phone_number = user.phone_number)
   
   db.add(db_user)
   db.commit()
   db.refresh(db_user)
   token = generate_token(user.email , db_user.id)
   
   return TokenResponse(
        access_token=token,
        token_type="bearer",
        user = UserResponse.model_validate(db_user)
    )


@router.post("/login" , response_model= TokenResponse)
def login(user: UserLogin , db:Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email==user.email).first()
    if not db_user or not verify_password(user.password,db_user.password) :
        raise HTTPException(status_code=401,detail="Invalid Credentials")

    token = generate_token(db_user.email , db_user.id)
    
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        user = UserResponse.model_validate(db_user)
    )


@router.get("/profile", response_model=UserProfileResponse)
def get_profile(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    public_images = db.query(Image).filter(
        Image.user_id == current_user.id,
        Image.is_public == True
    ).order_by(Image.shared_at.desc()).all()
    return UserProfileResponse(
        user_name=current_user.user_name,
        phone_number=current_user.phone_number,
        profile_picture=current_user.profile_picture,
        public_images=[ImageResponse.model_validate(img) for img in public_images]
    )


@router.put("/profile/update", response_model=UserResponse)
async def update_profile(
    user_name: Optional[str] = Form(None),
    phone_number: Optional[str] = Form(None),
    profile_picture: Optional[UploadFile] = File(None),
    remove_profile_picture: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if user_name is not None:
        current_user.user_name = user_name
    if phone_number is not None:
        current_user.phone_number = phone_number
    if remove_profile_picture == "null":
        if current_user.profile_picture:
            delete_file(current_user.profile_picture)
        current_user.profile_picture = None
    elif profile_picture is not None:
        validate_image(profile_picture)
        if current_user.profile_picture:
            delete_file(current_user.profile_picture)
        current_user.profile_picture = await store_file(profile_picture)
    db.commit()
    db.refresh(current_user)
    return UserResponse.model_validate(current_user)


@router.put("/password")
def change_password(
    body: ChangePasswordRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not verify_password(body.current_password, current_user.password):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    current_user.password = hash_password(body.new_password)
    db.commit()
    return {"message": "Password updated successfully"}

