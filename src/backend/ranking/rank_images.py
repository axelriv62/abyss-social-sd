import base64
import os
import tempfile
from io import BytesIO
from typing import Any
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF
import torch
import open_clip
import imageio
import numpy as np

from backend.ranking.simulacra_fit_linear_model import AestheticMeanPredictionLinearModel
from backend.utils import mongo

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

clip_model_name = 'ViT-B-16'
clip_model, preprocess, tokenizer = open_clip.create_model_and_transforms(
    clip_model_name,
    pretrained='openai',
    device=device
)
clip_model.eval().requires_grad_(False)

normalize = transforms.Normalize(
    mean=[0.48145466, 0.4578275, 0.40821073],
    std=[0.26862954, 0.26130258, 0.27577711]
)

_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.join(_DIR, "models", "sac_public_2022_06_29_vit_b_16_linear.pth")

model = AestheticMeanPredictionLinearModel(512)
model.load_state_dict(
    torch.load(_MODEL_PATH, map_location=device)
)
model = model.to(device)


def _extract_first_frame(mp4_bytes: bytes) -> Image.Image | None:
    """
    Extract the first frame of an MP4 blob as a PIL Image.
    It is used for scoring videos based on their first frame since the model is designed for images.

    :param mp4_bytes: The MP4 video data as bytes
    :return: The first frame as a PIL Image, or None if extraction fails
    """
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(mp4_bytes)
            tmp_path = tmp.name
        reader = imageio.get_reader(tmp_path, format='mp4')
        frame = reader.get_data(0)  # First frame as numpy array
        reader.close()
        return Image.fromarray(frame).convert('RGB')
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _compute_score(img: Image.Image) -> float:
    """
    Preprocess the image for CLIP and compute the aesthetic score using the linear model
    """
    img_tensor = TF.resize(img, 224, transforms.InterpolationMode.LANCZOS)
    img_tensor = TF.center_crop(img_tensor, (224, 224))
    img_tensor = TF.to_tensor(img_tensor).to(device)
    img_tensor = normalize(img_tensor)

    clip_image_embed = F.normalize(
        clip_model.encode_image(img_tensor[None, ...]).float(),
        dim=-1
    )
    return model(clip_image_embed).item()


def rank_images(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Rank the images (and videos) in the MongoDB collection based on their aesthetic scores.
    Videos are scored using their first frame because the model is designed for images.

    :param top_n: The number of top-ranked items to return (default is 50)
    :return: A list of documents from MongoDB sorted by ranking.
    """
    for image in images:
        img_blob_bytes = base64.b64decode(image['image']['blob'])

        if image['image']['type'] == 'video':
            # Extract the first frame and score it
            first_frame = _extract_first_frame(img_blob_bytes)
            score = _compute_score(first_frame) if first_frame is not None else 0.0
        else:
            try:
                img = Image.open(BytesIO(img_blob_bytes)).convert('RGB')
                score = _compute_score(img)
            except Exception:
                score = 0.0

        mongo.update_image_analysis(image_id=image["_id"], score=score)

    # After updating all scores, we need to retrieve the images again to compute their rankings based on the scores
    all_images = mongo.get_all_images()
    sorted_images = sorted(all_images, key=lambda x: x.get("analysis", {}).get("score", 0), reverse=True)
    for rank, image in enumerate(sorted_images, start=1):
        mongo.update_image_analysis(image_id=image["_id"], ranking=rank)


def get_top_ranked_images(top_n: int = 50) -> list[dict[str, Any]]:
    """
    Get the top-ranked images from MongoDB based on their aesthetic scores.
    This function retrieves the top N images sorted by their ranking.

    :param top_n: The number of top-ranked items to return (default is 50)
    :return: A list of documents from MongoDB sorted by ranking.
    """

    # Get all images from MongoDB, compute their scores and update their rankings
    list_images = mongo.get_all_images()

    # If there are no images in the database, return an empty list
    if not list_images:
        return []

    # Return the top_n images sorted by ranking order in the MongoDB collection
    rank_images(list_images)
    ranked_images = mongo.get_all_images(by_rank=True, rank=top_n)
    return ranked_images
