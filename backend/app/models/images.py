from sqlalchemy import create_engine, Column, Integer, String , DateTime ,ForeignKey , Numeric,Json
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base

class Image(Base):
    __tablename__ = "images"
    image_id = Column(Integer,primary_key=True,index=True)
    user_id = Column(Integer,ForeignKey("users.id"),nullable=False)
    original_url= Column(String,nullable=False)
    annotated_url = Column(String)
    total_cost = Column(Numeric(10,2))
    created_at = Column(DateTime, server_default=func.now())
    image_metadata = Column(Json , nullable = True)
    
    #realtion ships
    user = relationship("user",back_populates="images")
    objects = relationship("DetectedObjects",back_populates="image")
