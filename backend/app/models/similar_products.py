from sqlalchemy import create_engine, Column, Integer, String , DateTime ,ForeignKey , Numeric,Json, Enum
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base
from app.enum import SourceEnum

class SimilarProduts(Base):
    __tablename__ = "similar_products"
    product_id = Column(Integer , primary_key = True , index = True)
    object_id = Column(Integer, ForeignKey("detected_object.object_id"))
    product_name  =Column(String , nullable = False)
    product_description =Column(String , nullable = True)
    product_image_url =Column(String , nullable = True)
    similarity_score  =Column(Numeric , nullable = True)
    source = Column(Enum(SourceEnum) ,nullable = False)
    price =Column(Numeric , nullable = True)
    currency =Column(String)
    vendor_name =Column(String , nullable= True)
    vendor_url =Column(String , nullable= True)
    product_url =Column(String , nullable= True)
    additional_info =Column(Json)







