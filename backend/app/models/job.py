from sqlalchemy import create_engine, Column, Integer, String , DateTime ,ForeignKey , Numeric, Enum
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.database import Base
from app.enum import JobStatus



class job(Base):
    __tablename__ = "jobs"
    id = Column(Integer, primary_key = True, index =True)
    image_id = Column (Integer, ForeignKey("images.image_id"), nullable = False )
    status = Column (Enum(JobStatus), default=JobStatus.QUEUED, nullable=False)
    processed_count = Column(Integer, nullable = True)
    total_count = Column(Integer, nullable = True)
    error_msg = Column(String, nullable = True)
    created_at = Column(DateTime, server_default=func.now())
    completed_at = Column(DateTime, nullable = True)


#RelationShips

image = relationship("images",back_populates="job")