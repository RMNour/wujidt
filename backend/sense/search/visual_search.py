import os
import base64
import requests
import json
import time
from tqdm import tqdm
from dotenv import load_dotenv

# ----------------- CONFIG -----------------
load_dotenv()
IMGBB_API_KEY = os.getenv("IMGBB_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

INPUT_DIR = "inputs"
OUTPUT_DIR = "outputs"
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "SerpAPI_results.json")
MAX_RESULTS_PER_IMAGE = 10

EXCLUDED_DOMAINS = ["tiktok.com", "youtube.com", "facebook.com", "m.facebook.com", "pinterest.com"]

WAIT_BETWEEN_UPLOADS = 0.8
WAIT_BETWEEN_SEARCHES = 0.6
SERPAPI_COUNTRY = "eg"
# ------------------------------------------

def upload_to_imgbb(file_path, api_key):
    with open(file_path, "rb") as f:
        payload = {
            "key": api_key,
            "image": base64.b64encode(f.read()).decode("utf-8"),
            "name": os.path.splitext(os.path.basename(file_path))[0]
        }
    resp = requests.post("https://api.imgbb.com/1/upload", data=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("success"):
        raise RuntimeError(f"ImgBB upload failed: {data}")
    return data["data"].get("url") or data["data"].get("display_url")


def serpapi_google_lens_search(image_url, serpapi_key, country="eg", max_results=10, lang="ar"):
    base_url = "https://serpapi.com/search"
    params = {
        "engine": "google_lens",
        "api_key": serpapi_key,
        "url": image_url,
        "country": country,
        "hl": lang,
    }
    resp = requests.get(base_url, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    results = []
    visual_matches = data.get("visual_matches", []) + data.get("image_results", [])

    for item in visual_matches:
        title = item.get("title") or item.get("name") or item.get("snippet")
        link = item.get("link") or item.get("source") or item.get("url")
        price_info = item.get("price", {})
        price = price_info.get("value") if isinstance(price_info, dict) else None

        if title and link:
            if any(ex in link.lower() for ex in EXCLUDED_DOMAINS):
                continue
            results.append({
                "title": title,
                "link": link,
                "price": price
            })
        if len(results) >= max_results:
            break

    return results


def load_existing_json(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            backup = path + ".bak"
            os.rename(path, backup)
            print(f"Warning: could not read existing {path}. Backed up to {backup}. Starting fresh.")
    return {}


def save_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def main():
    if IMGBB_API_KEY.startswith("YOUR") or SERPAPI_API_KEY.startswith("YOUR"):
        print("Please set your IMGBB_API_KEY and SERPAPI_API_KEY before running.")
        return

    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    existing = load_existing_json(OUTPUT_JSON)
    images_db = existing.get("images", {}) if isinstance(existing, dict) else {}

    files = [f for f in os.listdir(INPUT_DIR) if os.path.isfile(os.path.join(INPUT_DIR, f))]
    if not files:
        print(f"No files found in '{INPUT_DIR}'. Place images there and re-run.")
        return

    for fname in tqdm(files, desc="Processing images"):
        path = os.path.join(INPUT_DIR, fname)
        if not any(fname.lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"]):
            print(f"Skipping non-image file: {fname}")
            continue

        existing_entry = images_db.get(fname, {})
        uploaded_url = existing_entry.get("uploaded_url")

        try:
            if not uploaded_url:
                uploaded_url = upload_to_imgbb(path, IMGBB_API_KEY)
                time.sleep(WAIT_BETWEEN_UPLOADS)

            results = serpapi_google_lens_search(
                image_url=uploaded_url,
                serpapi_key=SERPAPI_API_KEY,
                country=SERPAPI_COUNTRY,
                max_results=MAX_RESULTS_PER_IMAGE,
                lang="ar"
            )
            time.sleep(WAIT_BETWEEN_SEARCHES)

            prev_results = existing_entry.get("results", [])
            prev_links = {r.get("link") for r in prev_results if r.get("link")}
            merged = list(prev_results)
            added = 0
            for r in results:
                if r["link"] not in prev_links:
                    merged.append(r)
                    prev_links.add(r["link"])
                    added += 1

            images_db[fname] = {
                "uploaded_url": uploaded_url,
                "results": merged,
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if added:
                print(f"Added {added} new results for {fname}")
            else:
                print(f"No new results for {fname}")

        except Exception as e:
            print(f"Error processing {fname}: {e}")

    final = existing if isinstance(existing, dict) else {}
    final["images"] = images_db
    final["meta"] = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "serpapi_country": SERPAPI_COUNTRY,
        "max_results_per_image": MAX_RESULTS_PER_IMAGE
    }
    save_json_atomic(OUTPUT_JSON, final)
    print(f"\n✅ Saved results to {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
