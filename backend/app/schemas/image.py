from pydantic import BaseModel
from typing import Optional , List
from datetime import datetime
from app.schemas.detected_objects import DetectedObjectResponse

class ImageUploadResponse(BaseModel):
    id:int
    image_id:int
    job_id:int
    file_name:str
    message:str

#Input schema for publishing
# Only needs location data — image_id comes from the URL
class ImagePublish(BaseModel):
    latitude: float
    longitude: float
    location_name: Optional[str] = None
    description: Optional[str] = None

class ImageResponse(BaseModel):
    id : int
    user_id:int
    original_url:str
    annotated_url:Optional[str]
    background:Optional[str]
    total_cost:Optional[float]
    created_at:datetime
    is_public: bool
    latitude: Optional[float]
    longitude: Optional[float]
    location_name: Optional[str]
    description: Optional[str]
    shared_at: Optional[datetime]
    
    class Config:
        from_attributes = True
    

class ImageListResponse(BaseModel):
    images : List[ImageResponse]
    total:int

class ImageWithObjectsResponse(ImageResponse):
    objects: List[DetectedObjectResponse] = []
    objects_total: int = 0
    publisher_username: Optional[str] = None
    publisher_phone: Optional[str] = None
    publisher_profile_picture: Optional[str] = None

class ImageWithObjectsListResponse(BaseModel):
    images: List[ImageWithObjectsResponse]
    total: int

# 4. Lightweight map pin — used for map rendering (no heavy data)
class MapMarkerResponse(BaseModel):
    id: int
    latitude: float
    longitude: float
    thumbnail_url: str
    objects_count: int
    user_name: str

# 5. Bounding box for map viewport queries
class LocationBoundsRequest(BaseModel):
    north: float  # max latitude
    south: float  # min latitude
    east: float   # max longitude
    west: float   # min longitude

