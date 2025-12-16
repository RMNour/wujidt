from fastapi import APIRouter , HTTPException, Depends
from app.schemas.user import UserCreate , UserLogin , UserResponse, TokenResponse
from app.database import get_db , Session
from app.models.user import User

router = APIRouter()

@router.post("/signup" , response_model= TokenResponse)
def signup(user : UserCreate , db : Session =  Depends(get_db)):
   if db.query(User).filter(User.email==user.email).first():
       raise HTTPException(status_code=400,detail="Email Already Exists")
   
   db_user = User(**user.dict())
   db.add(db_user)
   db.commit()
   db.refresh(db_user)
   return TokenResponse(
        access_token="placeholder_token_12345",
        token_type="bearer",
        user = UserResponse.model_validate(db_user)
    )

  
       
        
    
    