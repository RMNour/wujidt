from fastapi import APIRouter , HTTPException, Depends
from app.schemas.user import UserCreate , UserLogin , UserResponse, TokenResponse
from app.database import get_db , Session
from app.models.user import User
from app.services.auth import hash_password , verify_password , generate_token
from app.services.storage import validate_image
router = APIRouter()

@router.post("/signup" , response_model= TokenResponse)
def signup(user : UserCreate , db : Session =  Depends(get_db)):
   if db.query(User).filter(User.email==user.email).first():
       raise HTTPException(status_code=400,detail="Email Already Exists")
   
   hashed_password = hash_password(user.password)


   db_user = User(
       email = user.email,
       password = hashed_password,
       user_name = user.user_name)
   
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
    
       
