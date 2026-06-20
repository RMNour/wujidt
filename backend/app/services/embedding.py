import open_clip
import torch
from PIL import Image
from typing import List

_model = None
_preprocess = None

def _load_model():
    global _model, _preprocess
    if _model is None:
        print("Loading CLIP model...")
        _model, _, _preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
        _model.eval()
        print("CLIP model loaded!")
    return _model, _preprocess


def get_embedding(image_path: str) -> List[float]:
    model, preprocess = _load_model()
    
    image = Image.open(image_path).convert("RGB")
    image_tensor = preprocess(image).unsqueeze(0)
    
    with torch.no_grad():
        embedding = model.encode_image(image_tensor)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    
    return embedding.squeeze().tolist()


def get_embedding_from_bytes(image_bytes: bytes) -> List[float]:
    import io

    model, preprocess = _load_model()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_tensor = preprocess(image).unsqueeze(0)

    with torch.no_grad():
        embedding = model.encode_image(image_tensor)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)

    return embedding.squeeze().tolist()


def get_text_embedding(text: str) -> List[float]:
    model, _ = _load_model()
    tokens = open_clip.tokenize([text])
    with torch.no_grad():
        embedding = model.encode_text(tokens)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.squeeze().tolist()