from sqlalchemy import Column, Integer, String , DateTime ,ForeignKey , Numeric,JSON , Float, Boolean ,Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base

class Image(Base):
    __tablename__ = "images"
    id = Column(Integer,primary_key=True,index=True)
    user_id = Column(Integer,ForeignKey("users.id"),nullable=False)
    original_url= Column(String,nullable=False)
    annotated_url = Column(String)
    background = Column(String, nullable=True)
    total_cost = Column(Numeric(10,2))
    created_at = Column(DateTime, server_default=func.now())
    image_metadata = Column(JSON , nullable = True)
    
    #Shared images attributes
    is_public = Column(Boolean, default=False)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    location_name = Column(String, nullable=True)
    description = Column(Text, nullable=True)
    shared_at = Column(DateTime, nullable=True)
    
    user = relationship("User",back_populates="images")
    job = relationship("Job",back_populates="image" , cascade="all, delete-orphan")
    objects = relationship("DetectedObject", back_populates="image", cascade="all, delete-orphan")
