from pydantic import BaseModel
from typing import Optional , List
from datetime import datetime

class ImageUploadResponse(BaseModel):
    id:int
    image_id:int
    job_id:int
    file_name:str
    message:str

class ImageResponse(BaseModel):
    id : int
    user_id:int
    original_url:str
    annotated_url:Optional[str]
    total_cost:Optional[float]
    created_at:datetime
    
    class Config:
        from_attributes = True
    

class ImageListResponse(BaseModel):
    images : List[ImageResponse]
    total:int