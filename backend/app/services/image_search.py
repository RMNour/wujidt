from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import List, Optional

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
    confidence_weight: float = 0.3
) -> List[SearchResultItem]:
    embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

    label_filter = ""
    if object_label:
        label_filter = "AND LOWER(de_obj.object_label) = LOWER(:object_label)"

    query = text(f"""
        SELECT
            de_obj.object_id,
            de_obj.image_id,
            de_obj.segmented_image_url,
            de_obj.bounding_box,
            de_obj.confidence_score,
            de_obj.object_category,
            de_obj.object_label,
            de_obj.detection_timestamp,
            de_obj.object_metadata,
            1 - (de_obj.embedding <=> :embedding) as similarity,
            (1 - :conf_weight) * (1 - (de_obj.embedding <=> :embedding))
                + :conf_weight * COALESCE(de_obj.confidence_score, 0) as combined_score,
            i.original_url,
            i.location_name,
            u.user_name,
            u.phone_number
        FROM detected_object de_obj
        JOIN images i ON de_obj.image_id = i.id
        JOIN users u ON i.user_id = u.id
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
        "conf_weight": confidence_weight,
    }
    if object_label:
        params["object_label"] = object_label

    rows = db.execute(query, params).fetchall()

    results = []
    for row in rows:
        results.append(SearchResultItem(
            object=DetectedObjectResponse(
                object_id=row.object_id,
                image_id=row.image_id,
                segmented_image_url=row.segmented_image_url,
                bounding_box=row.bounding_box,
                confidence_score=row.confidence_score,
                object_category=row.object_category,
                object_label=row.object_label,
                detection_timestamp=row.detection_timestamp,
                object_metadata=row.object_metadata,
            ),
            similarity=round(float(row.similarity), 4),
            original_image_url=row.original_url,
            publisher_username=row.user_name,
            publisher_phone=row.phone_number,
            location_name=row.location_name,
        ))

    return results