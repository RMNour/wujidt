from pydantic import BaseModel
from typing import Optional , List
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
    bounding_box: Optional[Any]
    confidence_score: float
    object_category: Optional[str]
    object_label: str
    detection_timestamp: datetime
    object_metadata: Optional[Any]
    
    class Config:
        from_attributes = True