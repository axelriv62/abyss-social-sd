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


def extract_first_frame(mp4_bytes: bytes) -> Image.Image | None:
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


def compute_score(img: Image.Image) -> float:
    """
    Preprocess the image for CLIP and compute the aesthetic score using the linear model.

    :param img: PIL Image object
    :return: Aesthetic score as a float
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


def rank_images(images_b64: list[str]) -> list[str]:
    """
    Score a list of base64-encoded images (PNG/JPEG or MP4) and return them
    sorted from best to worst aesthetic score.
    Videos are scored using their first frame because the model is designed for images.
    Scores and rankings are also persisted to MongoDB for all currently stored images.

    :param images_b64: List of base64-encoded image/video strings.
    :return: The same list re-ordered from highest to lowest aesthetic score.
    """
    scored = []
    for img_b64 in images_b64:
        # Strip data URI prefix if present (e.g. "data:video/mp4;base64,..." or "data:image/png;base64,...")
        raw_b64 = img_b64.split(",", 1)[1] if img_b64.startswith("data:") else img_b64
        img_bytes = base64.b64decode(raw_b64)
        # Detect MP4 by magic bytes (ftyp box)
        is_video = img_bytes[4:8] == b'ftyp' or img_bytes[:4] == b'\x00\x00\x00\x18'
        if is_video:
            first_frame = extract_first_frame(img_bytes)
            score = compute_score(first_frame) if first_frame is not None else 0.0
        else:
            try:
                img = Image.open(BytesIO(img_bytes)).convert('RGB')
                score = compute_score(img)
            except Exception:
                score = 0.0
        scored.append((img_b64, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    # Create a mapping blob -> score to find the score of each MongoDB image
    score_map = {img_b64: score for img_b64, score in scored}

    # Persist score AND ranking for all images in MongoDB
    all_images = mongo.get_all_images()
    for image in all_images:
        blob = image.get("image", {}).get("blob")
        if blob and blob in score_map:
            mongo.update_image_analysis(image_id=image["_id"], score=score_map[blob])

    all_sorted = sorted(all_images, key=lambda x: score_map.get(x.get("image", {}).get("blob"), 0), reverse=True)
    for rank, image in enumerate(all_sorted, start=1):
        mongo.update_image_analysis(image_id=image["_id"], ranking=rank)

    return [img_b64 for img_b64, _ in scored]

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

    # Extract base64 blobs and pass them to rank_images
    images_b64 = [img["image"]["blob"] for img in list_images]
    rank_images(images_b64)
    ranked_images = mongo.get_all_images(by_rank=True, rank=top_n)
    return ranked_images
