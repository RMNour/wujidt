from pydantic import BaseModel
from typing import Optional , List , Dict
from datetime import datetime


class DetectedObjectCreate(BaseModel):
    image_id: int
    segmented_image_url: Optional[str] = None
    bounding_box: Optional[dict] = None
    confidence_score: float
    object_category: Optional[str] = None
    object_label: str
    object_metadata: Optional[dict] = None


class DetectedObjectResponse(BaseModel):
    object_id: int
    image_id: int
    segmented_image_url: Optional[str]
    bounding_box: Optional[Dict]
    confidence_score: float
    object_category: Optional[str]
    object_label: str
    detection_timestamp: datetime
    object_metadata: Optional[Dict]
    class Config:
        from_attributes = True

class DetectedObjectsListResponse(BaseModel):
    image_id: int
    objects: List[DetectedObjectResponse]
    total: int
    
    class Config:
        from_attributes = True

class SearchResultItem(BaseModel):
    object: DetectedObjectResponse
    similarity: float
    original_image_url: str
    publisher_username: str
    publisher_phone: Optional[str] = None
    location_name: Optional[str] = None
    
    class Config:
        from_attributes = True


class SearchResponse(BaseModel):
    results: List[SearchResultItem]
    total_found: int
    detected_label: Optional[str] = None