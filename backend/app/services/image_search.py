from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import List, Optional

from app.models.detected_objects import DetectedObject
from app.schemas.detected_objects import SearchResultItem, DetectedObjectResponse

from PIL import Image, ImageFilter
import numpy as np
import io

def is_valid_search_image(image_bytes: bytes) -> tuple[bool, str]:
    """Check if image has enough content to search."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = np.array(image)
    
    # Check 1: Variance - reject near-solid colors
    variance = np.var(arr)
    if variance < 100:  # Tune this threshold
        return False, "Image appears to be solid color"
    
    # Check 2: Edge detection - reject images with no features
    from PIL import ImageFilter
    edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
    edge_mean = np.mean(np.array(edges))
    if edge_mean < 5:  # Tune this threshold
        return False, "Image has no detectable features"
    
    return True, "OK"


def search_similar_objects(
    db: Session,
    query_embedding: List[float],
    limit: int = 10,
    threshold: float = 0.5,
    object_label: Optional[str] = None,
    confidence_weight: float = 0.3  # How much to weight YOLO confidence
) -> List[SearchResultItem]:
    """
    Combined score = (1 - confidence_weight) * similarity + confidence_weight * confidence
    Default: 70% similarity, 30% confidence
    """
    embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"
    
    label_filter = ""
    if object_label:
        label_filter = "AND LOWER(de_obj.object_label) = LOWER(:object_label)"
        
    query = text(f"""
        SELECT 
            de_obj.object_id,
            1 - (de_obj.embedding <=> :embedding) as similarity,
            de_obj.confidence_score,
            (1 - :conf_weight) * (1 - (de_obj.embedding <=> :embedding)) 
                + :conf_weight * COALESCE(de_obj.confidence_score, 0) as combined_score
        FROM detected_object de_obj
        JOIN images i ON de_obj.image_id = i.id
        WHERE de_obj.embedding IS NOT NULL
        {label_filter}
        AND 1 - (de_obj.embedding <=> :embedding) >= :threshold
        ORDER BY combined_score DESC
        LIMIT :limit
    """)
    
    params = {
        "embedding": embedding_str,
        "threshold": threshold,
        "limit": limit,
        "conf_weight": confidence_weight
    }
    
    if object_label:
        params["object_label"] = object_label
    
    rows = db.execute(query, params).fetchall()
    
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
                publisher_username=detected_obj.image.user.user_name,
                publisher_phone=detected_obj.image.user.phone_number,
                location_name=detected_obj.image.location_name
            ))

    return results