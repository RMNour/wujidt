from fastapi import HTTPException, UploadFile
from PIL import Image
from dotenv import load_dotenv
import io
import uuid
import os
ALLOWED_CONTENT_TYPE = {
    "image/jpeg",
    "image/png",
    "image/webp"
}


load_dotenv()

# Get absolute path to uploads folder
UPLOAD_DIR = os.path.abspath(os.getenv("UPLOAD_DESTINATION", "./uploads"))

# Create folder if it doesn't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)

def validate_image(file: UploadFile):
    if file.content_type not in ALLOWED_CONTENT_TYPE:
        raise HTTPException (
            status_code=400,
            detail="Invalid image type. Allowed: JPEG, PNG, WEBP")
    try:
        file_bytes = file.file.read()

        image = Image.open(io.BytesIO(file_bytes))
        image.verify() 

        file.file.seek(0)

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        )
    
async def store_file(file : UploadFile):

    extension = file.filename.split(".")[-1]
    unique_name = f"{uuid.uuid4()}.{extension}"

    file_path  = os.path.join(UPLOAD_DIR , unique_name)

    with open(file_path, "wb") as out_file:
        content = await file.read()
        out_file.write(content)

    return f"/uploads/{unique_name}"


def delete_file(url : str):
    try:
        file_name = url.split("/")[-1]
        file_path = os.path.join(UPLOAD_DIR,file_name)
        if os.path.exists(file_path):
            os.remove(file_path)
    except Exception as e :
        print(f"Error deleting file: {e}")
