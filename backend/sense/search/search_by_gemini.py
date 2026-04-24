import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = genai.GenerativeModel("gemini-2.5-flash")

PROMPT = """
    Analyze the main objects in this image. 
    Return ONLY a JSON list of objects. Each object must have these exact keys:
    "category": (e.g., 'chair', 'table', 'lamp'),
    "name": (a specific descriptive name in English),
    "price": (a single integer representing the average market price in Egypt in EGP).

    Rules:
    - NO currency symbols (EGP/LE).
    - NO price ranges (e.g., 500-700), return one estimated average number.
    - Output MUST be valid JSON and nothing else.

    Example Format:
    [
    {"category": "chair", "name": "Modern Wooden Chair", "price": 1200},
    {"category": "lamp", "name": "Desk LED Lamp", "price": 450}
    ]
"""

def analyze_object_image(image_path: str) -> dict:
    if not image_path or not os.path.exists(image_path):
        return {"error": "image_not_found"}

    with open(image_path, "rb") as img:
        image_bytes = img.read()

    try:
        response = MODEL.generate_content(
            [PROMPT, {"mime_type": "image/png", "data": image_bytes}],
            generation_config=genai.types.GenerationConfig(
                temperature=1,
                top_p=1,
                top_k=64,
                candidate_count=1
            ),
        )

        text = response.text.strip()

        # strict JSON extraction
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            clean = text[text.find("{"): text.rfind("}") + 1]
            return json.loads(clean)

    except Exception as e:
        return {"error": str(e)}
