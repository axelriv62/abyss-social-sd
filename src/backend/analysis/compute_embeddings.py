import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import io
import numpy as np

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.eval()


def compute_embedding_from_blob(blob: bytes) -> list:
    image = Image.open(io.BytesIO(blob)).convert("RGB")

    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        features = model.get_image_features(**inputs)

    embedding = features[0].cpu().numpy()
    embedding = embedding / np.linalg.norm(embedding)

    return embedding.tolist()