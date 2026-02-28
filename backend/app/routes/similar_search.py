from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session
from app.database import get_db
from app.services.embedding import get_embedding_from_bytes
from app.services.image_search import search_similar_objects
from app.schemas.detected_objects import SearchResponse, DetectedObjectResponse

router = APIRouter()

@router.post("/by-image", response_model=SearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    limit: int = 10,
    threshold: float = 0.5,
    db: Session = Depends(get_db)
):

    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    image_bytes = await file.read()
    
    try:
        query_embedding = get_embedding_from_bytes(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")
    
    results = search_similar_objects(
        db=db,
        query_embedding=query_embedding,
        limit=limit,
        threshold=threshold
    )
    
    return SearchResponse(
        results=results,
        total_found=len(results)
    )