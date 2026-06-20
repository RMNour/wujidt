from pydantic import BaseModel, EmailStr
from typing import Optional, List, Any


class UserCreate(BaseModel):
    user_name : str
    email : EmailStr
    password : str
    phone_number: Optional[str] = None
    
class UserResponse(BaseModel):
    id : int
    user_name:str
    email : str
    phone_number: Optional[str] = None
    profile_picture: Optional[str] = None
    class Config:
        from_attributes = True
    
class UserLogin(BaseModel):
    email : EmailStr
    password : str

class TokenResponse(BaseModel):
    access_token :str
    token_type : str
    user: UserResponse

class UpdateProfileRequest(BaseModel):
    user_name: Optional[str] = None
    phone_number: Optional[str] = None

class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

class UserProfileResponse(BaseModel):
    user_name: str
    phone_number: Optional[str] = None
    profile_picture: Optional[str] = None
    public_images: List[Any] = []
    class Config:
        from_attributes = True
