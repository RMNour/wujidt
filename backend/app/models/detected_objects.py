from sqlalchemy import Column, Integer, String , DateTime ,ForeignKey , Numeric, Enum,JSON
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.database import Base
from app.enum import JobStatus
from pgvector.sqlalchemy import Vector

class DetectedObject(Base):
    __tablename__ = "detected_object"
    
    object_id = Column(Integer , primary_key = True, index = True)
    image_id = Column(Integer, ForeignKey("images.id",ondelete="CASCADE"), index = True)
    segmented_image_url = Column(String , nullable = True)
    bounding_box = Column(JSON)
    confidence_score = Column(Numeric)
    object_category = Column(String)
    object_label = Column(String)
    detection_timestamp = Column(DateTime, server_default=func.now())
    object_metadata = Column(JSON , nullable = True)
    embedding = Column(Vector(512),nullable=True)
    image = relationship("Image", back_populates="objects")