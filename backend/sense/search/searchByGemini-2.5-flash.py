import google.generativeai as genai
import base64
import os
import json
import time 
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

input_dir = "inputs"
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "Gemini-results.json")

if os.path.exists(output_path):
    with open(output_path, "r", encoding="utf-8") as f:
        try:
            all_data = json.load(f)
        except json.JSONDecodeError:
            all_data = {}
else:
    all_data = {}

prompt_text = """
Analyze this image and return only two fields in JSON format:
{
  "product_name": "...",
  "average_price_EGP": "..."
}
Do not include explanations, ranges, or extra text.
Estimate the average market price in Egypt (EGP).
"""

model = genai.GenerativeModel("gemini-2.5-flash")

# load all images from inputs folder
files = os.listdir(input_dir) 
for i, filename in enumerate(files):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        print(f"Processing image {i+1}/{len(files)}: {filename}...") 
        
        image_path = os.path.join(input_dir, filename)

        with open(image_path, "rb") as img:
            image_bytes = img.read()

        try:
            response = model.generate_content(
                [prompt_text, {"mime_type": "image/jpeg", "data": image_bytes}],
                generation_config=genai.types.GenerationConfig(
                    temperature=1,
                    top_p=1,
                    top_k=64,
                    candidate_count=1
                ),
            )
            
            result_text = response.text.strip()

            try:
                product_data = json.loads(result_text)
            except json.JSONDecodeError:
                try:
                    clean_text = result_text[result_text.find("{"): result_text.rfind("}") + 1]
                    product_data = json.loads(clean_text)
                except:
                    product_data = {"raw_response": result_text}

            if filename not in all_data:
                all_data[filename] = {"results": []}

            all_data[filename]["results"].append(product_data)
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(all_data, f, indent=2, ensure_ascii=False)

        except Exception as e:
            print(f"Error processing {filename}: {e}")
            time.sleep(30) 
            continue

        print("Waiting 15 seconds...")
        time.sleep(15) 

print("All image results saved locally in:", output_path)