from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from sqlalchemy.orm import Session
from app.database import get_db
from app.services.embedding import get_embedding_from_bytes
from app.services.image_search import search_similar_objects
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
    
    # Detect primary object with YOLO: use crop for embedding + label for filtering
    object_label = None
    embedding_bytes = image_bytes  # Default: use whole image
    if filter_by_label:
        detected_objects = detect_objects_in_bytes(image_bytes)
        if detected_objects:
            object_label = detected_objects[0]["label"]
            embedding_bytes = detected_objects[0]["cropped_bytes"]

    try:
        query_embedding = get_embedding_from_bytes(embedding_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {str(e)}")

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
        detected_label=object_label  # Optional: return what was detected
    )