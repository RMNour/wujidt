from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from sqlalchemy.orm import Session
from app.database import get_db
from app.services.embedding import get_embedding_from_bytes, get_text_embedding
from app.services.image_search import search_similar_objects, is_valid_search_image
from app.services.object_detector import detect_objects_in_bytes
from app.schemas.detected_objects import SearchResponse

router = APIRouter()

@router.post("/by-image", response_model=SearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    limit: int = 10,
    threshold: float = 0.5,
    filter_by_label: bool = Query(default=True, description="Filter by detected object type"),
    db: Session = Depends(get_db)
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    image_bytes = await file.read()
    
    # Step 1: Quality check
    is_valid, message = is_valid_search_image(image_bytes)
    if not is_valid:
        raise HTTPException(status_code=400, detail=message)
    
    # Step 2: YOLO detection
    object_label = None
    embedding_bytes = image_bytes  # Default: use whole image
    
    if filter_by_label:
        detected_objects = detect_objects_in_bytes(image_bytes)
        
        if detected_objects:
            # YOLO found something - use label filter + cropped embedding
            object_label = detected_objects[0]["label"]
            embedding_bytes = detected_objects[0]["cropped_bytes"]
        else:
            # YOLO missed, but image passed quality check - search without filter
            # Raise threshold to reduce false positives
            threshold = max(threshold, 0.7)
    
    # Step 3: Generate embedding
    try:
        query_embedding = get_embedding_from_bytes(embedding_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")
    
    # Step 4: Search
    results = search_similar_objects(
        db=db,
        query_embedding=query_embedding,
        limit=limit,
        threshold=threshold,
        object_label=object_label,
    )
    
    return SearchResponse(
        results=results,
        total_found=len(results),
        detected_label=object_label
    )


@router.get("/text", response_model=SearchResponse)
def search_by_text(
    q: str = Query(..., description="Text query to search for matching objects"),
    limit: int = 10,
    threshold: float = Query(default=0.2, description="Minimum similarity score (cross-modal scores are lower than image-to-image)"),
    db: Session = Depends(get_db)
):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        query_embedding = get_text_embedding(q)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to encode text: {str(e)}")

    results = search_similar_objects(
        db=db,
        query_embedding=query_embedding,
        limit=limit,
        threshold=threshold,
    )

    return SearchResponse(
        results=results,
        total_found=len(results),
        detected_label=None
    )