from pydantic import BaseModel
from typing import Optional, List


class SimilarProductsResponse(BaseModel):
    vendor_name: Optional[str] = None
    price: Optional[str] = None  
    product_url: Optional[str] = None
    thumbnail: Optional[str] = None
    
    class Config:
        from_attributes = True


class SimilarProductsResponseList(BaseModel):
    object_id: int
    label: str
    products: List[SimilarProductsResponse]
    cached: bool = False
    
    class Config:
        from_attributes = True