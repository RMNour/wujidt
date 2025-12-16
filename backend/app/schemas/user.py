from pydantic import BaseModel, EmailStr
from typing import List


class UserCreate(BaseModel):
    id : int
    user_name : str
    email : EmailStr
    password : str
    
class UserResponse(BaseModel):
    id : int
    user_name:str
    email : str
    
class UserLogin(BaseModel):
    email : EmailStr
    password : str
