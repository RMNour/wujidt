from pydantic import BaseModel, EmailStr
from typing import List


class UserCreate(BaseModel):
    user_name : str
    email : EmailStr
    password : str
    
class UserResponse(BaseModel):
    id : int
    user_name:str
    email : str
    class Config:
        from_attributes = True
    
class UserLogin(BaseModel):
    email : EmailStr
    password : str

class TokenResponse(BaseModel):
    access_token :str
    token_type : str
    user: UserResponse