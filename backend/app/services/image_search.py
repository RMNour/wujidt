from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import List
from app.models.detected_objects import DetectedObject
from app.schemas.detected_objects import SearchResultItem, DetectedObjectResponse


def search_similar_objects(
    db: Session,
    query_embedding: List[float],
    limit: int = 10,
    threshold: float = 0.5
) -> List[SearchResultItem]:

    embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"
    
    query = text("""
        SELECT 
            de_obj.object_id,
            1 - (de_obj.embedding <=> :embedding) as similarity
        FROM detected_object de_obj
        JOIN images i ON de_obj.image_id = i.id
        WHERE de_obj.embedding IS NOT NULL
        AND 1 - (de_obj.embedding <=> :embedding) >= :threshold
        ORDER BY de_obj.embedding <=> :embedding
        LIMIT :limit
    """)
    # AND i.is_public = true
    rows = db.execute(query, {
        "embedding": embedding_str,
        "threshold": threshold,
        "limit": limit
    }).fetchall()
    
    results = []
    for row in rows:
        detected_obj = db.query(DetectedObject).filter(
            DetectedObject.object_id == row.object_id
        ).first()
        
        if detected_obj:
            results.append(SearchResultItem(
                object=DetectedObjectResponse.model_validate(detected_obj),
                similarity=round(float(row.similarity), 4),
                original_image_url=detected_obj.image.original_url,
                user_name=detected_obj.image.user.user_name
                # location_name=detected_obj.image.location_name
            ))
    
    return results