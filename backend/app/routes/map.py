from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session, joinedload
from sqlalchemy import text
from typing import List
from app.database import get_db
from app.models.images import Image
from app.schemas.image import MapMarkerResponse, LocationBoundsRequest

router = APIRouter()


@router.post("/markers", response_model=List[MapMarkerResponse])
def get_map_markers(bounds: LocationBoundsRequest, db: Session = Depends(get_db)):
    images = (
        db.query(Image)
        .options(joinedload(Image.user), joinedload(Image.objects))
        .filter(
            Image.is_public == True,
            Image.latitude != None,
            Image.longitude != None,
            Image.latitude.between(bounds.south, bounds.north),
            Image.longitude.between(bounds.west, bounds.east),
        )
        .all()
    )
    return [
        MapMarkerResponse(
            id=img.id,
            latitude=img.latitude,
            longitude=img.longitude,
            thumbnail_url=img.original_url,
            objects_count=len(img.objects),
            user_name=img.user.user_name,
        )
        for img in images
    ]


@router.get("/nearby", response_model=List[MapMarkerResponse])
def get_nearby_images(
    lat: float,
    lng: float,
    radius_km: float = 5.0,
    limit: int = 50,
    db: Session = Depends(get_db),
):
    rows = db.execute(
        text("""
            SELECT
                i.id,
                i.latitude,
                i.longitude,
                i.original_url                                                    AS thumbnail_url,
                COUNT(o.object_id)                                                AS objects_count,
                u.user_name,
                ST_Distance(i.location, ST_MakePoint(:lng, :lat)::geography) / 1000.0 AS distance_km
            FROM images i
            JOIN users u ON i.user_id = u.id
            LEFT JOIN detected_object o ON o.image_id = i.id
            WHERE i.is_public = TRUE
              AND i.location IS NOT NULL
              AND ST_DWithin(i.location, ST_MakePoint(:lng, :lat)::geography, :radius_meters)
            GROUP BY i.id, i.latitude, i.longitude, i.original_url, u.user_name, i.location
            ORDER BY distance_km ASC
            LIMIT :limit
        """),
        {
            "lat": lat,
            "lng": lng,
            "radius_meters": radius_km * 1000,
            "limit": limit,
        },
    ).fetchall()

    return [
        MapMarkerResponse(
            id=row.id,
            latitude=row.latitude,
            longitude=row.longitude,
            thumbnail_url=row.thumbnail_url,
            objects_count=row.objects_count,
            user_name=row.user_name,
        )
        for row in rows
    ]
