from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import List
from math import radians, cos, sin, sqrt, atan2
from app.database import get_db
from app.models.images import Image
from app.schemas.image import MapMarkerResponse, LocationBoundsRequest

router = APIRouter()

def haversine_distance(lat1, lon1, lat2, lon2):
    """Accurate distance in km between two coordinates"""
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

@router.post("/markers", response_model=List[MapMarkerResponse])
def get_map_markers(bounds: LocationBoundsRequest,
                    db: Session = Depends(get_db)):
    images = db.query(Image).filter(
        Image.is_public == True,
        Image.latitude != None,
        Image.longitude != None,
        Image.latitude.between(bounds.south, bounds.north),
        Image.longitude.between(bounds.west, bounds.east)
    ).all()
    return [{"id": img.id, "latitude": img.latitude, "longitude": img.longitude,
             "thumbnail_url": img.original_url,
             "objects_count": len(img.objects),
             "user_name": img.user.user_name} for img in images]

@router.get("/nearby", response_model=List[MapMarkerResponse])
def get_nearby_images(lat: float, lng: float, radius_km: float = 5.0,
                      limit: int = 50, db: Session = Depends(get_db)):
    lat_delta = radius_km / 111
    lng_delta = radius_km / (111 * cos(radians(lat)))
    images = db.query(Image).filter(
        Image.is_public == True,
        Image.latitude.between(lat - lat_delta, lat + lat_delta),
        Image.longitude.between(lng - lng_delta, lng + lng_delta)
    ).all()
    nearby = [{"id": img.id, "latitude": img.latitude, "longitude": img.longitude,
               "thumbnail_url": img.original_url, "objects_count": len(img.objects),
               "user_name": img.user.user_name}
              for img in images
              if haversine_distance(lat, lng, img.latitude, img.longitude) <= radius_km]
    nearby.sort(key=lambda x: haversine_distance(lat, lng, x["latitude"], x["longitude"]))
    return nearby[:limit]