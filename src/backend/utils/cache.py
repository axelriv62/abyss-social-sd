import base64
from typing import Optional
from src.backend.utils import mongo


def get_cached_image(prompt: str, style: Optional[str], model: str, pipeline: str, **kwargs) -> Optional[str]:
    query_filter = {
        "generation.model": model,
        "generation.pipeline": pipeline,
        "prompt.prompts": {"$elemMatch": {"text": prompt, "type": "original"}}
    }

    if style:
        query_filter["prompt.prompts"]["$all"] = [
            {"$elemMatch": {"text": prompt, "type": "original"}},
            {"$elemMatch": {"text": style, "type": "style"}}
        ]
        query_filter.pop("prompt.prompts")

    for key, value in kwargs.items():
        if value is not None:
            query_filter[f"generation.{key}"] = value

    cached = mongo.collection.find_one(query_filter)

    if cached and "image" in cached and "blob" in cached["image"]:
        return base64.b64encode(cached["image"]["blob"]).decode()

    return None
