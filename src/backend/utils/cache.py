import base64
from typing import Optional, Tuple
from backend.utils import mongo
from bson import Binary


def get_cached_image(prompt: str, style: Optional[str], model: str, pipeline: str, **kwargs) -> Optional[str]:
    """
    Retrieve a cached image from the database based on prompt, style, model and pipeline parameters.

    :param prompt: The text prompt used for image generation
    :param style: Optional style applied to the image
    :param model: The model used for generation
    :param pipeline: The pipeline used for generation (e.g., 'text2img', 'img2img')
    :param kwargs: Additional generation parameters to match
    :return: Base64 encoded image string if found, None otherwise
    """
    query_filter = {
        "generation.model": model,
        "generation.pipeline": pipeline,
        "$and": [
            {"prompt.prompts": {"$elemMatch": {"type": "original", "text": prompt}}},
        ]
    }

    if style:
        query_filter["$and"].append(
            {"prompt.prompts": {"$elemMatch": {"type": "style", "text": style}}}
        )
    else:
        query_filter["$and"].append(
            {"prompt.prompts": {"$not": {"$elemMatch": {"type": "style"}}}}
        )

    for key, value in kwargs.items():
        if value is not None:
            query_filter[f"generation.{key}"] = value

    cached = mongo.collection.find_one(query_filter)

    if cached and "image" in cached and "blob" in cached["image"]:
        return base64.b64encode(cached["image"]["blob"]).decode()

    return None

def get_cached_inpainting(
    prompt: str,
    style_text: Optional[str],
    model: str,
    mask_prompt: Optional[str] = None,
    mask_data_base64: Optional[str] = None,
    **kwargs
) -> Optional[Tuple[str, str]]:
    """
    Retrieve cached inpainting results (image and mask) from the database.

    :param prompt: The text prompt used for inpainting
    :param style_text: Optional style applied to the image
    :param model: The model used for generation
    :param mask_prompt: Optional text prompt describing the mask
    :param mask_data_base64: Optional base64 encoded mask image
    :param kwargs: Additional generation parameters to match
    :return: Tuple of (image_b64, mask_b64) if found, None otherwise
    """
    query_filter = {
        "generation.pipeline": "inpainting",
        "generation.model": model,
        "$and": [
            {"prompt.prompts": {"$elemMatch": {"type": "original", "text": prompt}}},
        ]
    }

    if style_text:
        query_filter["$and"].append(
            {"prompt.prompts": {"$elemMatch": {"type": "style", "text": style_text}}}
        )
    else:
        query_filter["$and"].append(
            {"prompt.prompts": {"$not": {"$elemMatch": {"type": "style"}}}}
        )

    if mask_prompt:
        query_filter["generation.mask.mask_type"] = "prompt"
        query_filter["generation.mask.mask_prompt"] = mask_prompt

    elif mask_data_base64:
        query_filter["generation.mask.mask_type"] = "image"
        mask_bytes = base64.b64decode(mask_data_base64)
        query_filter["generation.mask.mask_image"] = Binary(mask_bytes)

    else:
        return None

    for key, value in kwargs.items():
        if value is not None:
            query_filter[f"generation.{key}"] = value

    cached = mongo.collection.find_one(query_filter)
    if not cached:
        return None

    if "image" not in cached or "blob" not in cached["image"]:
        return None

    if "generation" not in cached or "mask" not in cached["generation"]:
        return None
    if "mask_image" not in cached["generation"]["mask"]:
        return None

    img_b64 = base64.b64encode(cached["image"]["blob"]).decode()
    mask_b64 = base64.b64encode(cached["generation"]["mask"]["mask_image"]).decode()
    return img_b64, mask_b64

def get_cached_interpolation(
    prompt: str,
    style_text: Optional[str],
    model: str = "lcm",
    fps: Optional[int] = None
) -> Optional[str]:
    """
    Retrieve a cached interpolation video from the database.

    :param prompt: The text prompt used for video generation
    :param style_text: Optional style applied to the video
    :param model: The model used for generation (default: 'lcm')
    :param fps: Optional frames per second value to match
    :return: Base64 encoded video string if found, None otherwise
    """

    query = {
        "generation.pipeline": "text2img-interpolation",
        "generation.model": model,
        "image.type": "video",
        "$and": []
    }

    if fps is not None:
        query["generation.fps"] = fps

    if style_text:
        query["$and"].append({"prompt.prompts": {"$elemMatch": {"type": "style", "text": style_text}}})
    else:
        query["$and"].append({"prompt.prompts": {"$not": {"$elemMatch": {"type": "style"}}}})

    query["$and"].append({"prompt.prompts": {"$elemMatch": {"type": "original", "text": prompt}}})

    cached = mongo.collection.find_one(query)
    if not cached or "image" not in cached or "blob" not in cached["image"]:
        return None

    return base64.b64encode(cached["image"]["blob"]).decode()