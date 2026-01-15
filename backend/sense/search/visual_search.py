import os
import base64
import requests
from typing import List
from dotenv import load_dotenv

load_dotenv()

IMGBB_API_KEY = os.getenv("IMGBB_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

EXCLUDED_DOMAINS = ["tiktok.com", "youtube.com", "facebook.com", "m.facebook.com", "pinterest.com"]


def upload_to_imgbb(file_path: str) -> str:
    if not IMGBB_API_KEY:
        raise ValueError("IMGBB_API_KEY not set")
    
    with open(file_path, "rb") as f:
        payload = {
            "key": IMGBB_API_KEY,
            "image": base64.b64encode(f.read()).decode("utf-8"),
            "name": os.path.splitext(os.path.basename(file_path))[0]
        }
    
    resp = requests.post("https://api.imgbb.com/1/upload", data=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    
    if not data.get("success"):
        raise RuntimeError(f"ImgBB upload failed: {data}")
    
    return data["data"].get("url") or data["data"].get("display_url")


def search_google_lens(image_url: str, max_results: int = 10, country: str = "eg", lang: str = "ar") -> List[dict]:
    if not SERPAPI_API_KEY:
        raise ValueError("SERPAPI_API_KEY not set")
    
    params = {
        "engine": "google_lens",
        "api_key": SERPAPI_API_KEY,
        "url": image_url,
        "country": country,
        "hl": lang,
    }
    
    resp = requests.get("https://serpapi.com/search", params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    
    results = []
    visual_matches = data.get("visual_matches", []) + data.get("image_results", [])
    
    for item in visual_matches:
        title = item.get("title") or item.get("name") or item.get("snippet")
        link = item.get("link") or item.get("source") or item.get("url")
        price_info = item.get("price", {})
        price = price_info.get("value") if isinstance(price_info, dict) else None
        thumbnail = item.get("thumbnail")
        source = item.get("source")
        
        if title and link:
            if any(ex in link.lower() for ex in EXCLUDED_DOMAINS):
                continue
            
            results.append({
                "vendor_name": source or title,
                "price": price,
                "product_url": link,
                "thumbnail": thumbnail
            })
        
        if len(results) >= max_results:
            break
    
    return results


def find_similar_products(object_image_path: str, max_results: int = 10) -> List[dict]:
    
    if object_image_path.startswith("./"):
        object_image_path = object_image_path[2:]
    
    if not os.path.exists(object_image_path):
        raise FileNotFoundError(f"Image not found: {object_image_path}")
    
    uploaded_url = upload_to_imgbb(object_image_path)
    
    products = search_google_lens(uploaded_url, max_results=max_results)
    
    return products