import base64
import os
from io import BytesIO
from typing import Any
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF
import torch
import open_clip
from src.backend.ranking.simulacra_fit_linear_model import AestheticMeanPredictionLinearModel
from src.backend.utils import mongo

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


def rank_images(top_n: int = 50) -> list[dict[str, Any]]:
    """
    Rank the images in the MongoDB collection based on their aesthetic scores.

    The function retrieves all images from MongoDB, computes their scores, updates the database with
    the scores and rankings, and returns the top_n images sorted by ranking.

    :param top_n: The number of top-ranked images to return (default is 50)
    :return: A list of image documents from MongoDB containing the image data and its computed score and ranking.
    """
    list_images = mongo.get_all_images()

    for image in list_images:
        # Get the image blob (already base64 string from mongo.get_all_images())
        img_blob_base64 = image['image']['blob']
        # Decode base64 string to bytes
        img_blob_bytes = base64.b64decode(img_blob_base64)
        img = Image.open(BytesIO(img_blob_bytes)).convert('RGB')

        # Preprocess the image for CLIP and compute the aesthetic score using the linear model
        img_tensor = TF.resize(img, 224, transforms.InterpolationMode.LANCZOS)
        img_tensor = TF.center_crop(img_tensor, (224, 224))
        img_tensor = TF.to_tensor(img_tensor).to(device)
        img_tensor = normalize(img_tensor)

        clip_image_embed = F.normalize(
            clip_model.encode_image(img_tensor[None, ...]).float(),
            dim=-1
        )
        score = model(clip_image_embed).item()

        # Update the image document in MongoDB with the computed score
        mongo.update_image_analysis(image_id=image["_id"], score=score)

    # After updating all scores, we need to retrieve the images again to compute their rankings based on the scores
    all_images = mongo.get_all_images()
    sorted_images = sorted(all_images, key=lambda x: x.get("analysis", {}).get("score", 0), reverse=True)
    for rank, image in enumerate(sorted_images, start=1):
        mongo.update_image_analysis(image_id=image["_id"], ranking=rank)

    # Return the top_n images sorted by ranking order in the MongoDB collection
    ranked_images = mongo.get_all_images(by_rank=True, rank=top_n)
    return ranked_images

