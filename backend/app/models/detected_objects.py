from sqlalchemy import create_engine, Column, Integer, String , DateTime ,ForeignKey , Numeric, Enum,Json
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.database import Base
from app.enum import JobStatus

class DetectedObject(Base):
    __table_name__ = "detected_object"
    
    object_id = Column(Integer , primary_key = True, index = True)
    image_id = Column(Integer, ForeignKey("images.image_id"), index = True)
    segmented_image_url = Column(String , nullable = True)
    bounding_box = Column(Json)
    confidence_score = Column(Numeric)
    object_category = Column(String)
    object_label = Column(String)
    detection_timestamp = Column(DateTime, server_default=func.now())
    object_metadata = Column(Json , nullable = True)
