import base64
from bson import Binary, ObjectId
from pymongo import MongoClient
from typing import List, Dict, Any
from datetime import datetime
from backend.analysis.compute_embeddings import compute_embedding_from_blob
from backend.analysis.clustering import compute_clusters
import user_consts as consts


client = MongoClient(consts.MONGO_URI)
db = client[consts.MONGO_DB]
collection = db[consts.MONGO_COLLECTION]


def add_image(image_blob: Binary,
        prompts: List[Dict[str, str]],
        pipeline: str,
        model: str = None,
        num_inference_steps: int = None,
        guidance_scale: float = None,
        strength: float = None,
        num_frames: int = None,
        fps: int = None,
        lora: Dict[str, Any] = None,
        mask: Dict[str, Any] = None,
        embedding: List[float] = None,
        score: float = None,
        ranking: int = None,
        cluster: int = None
) -> str:
    """
    Add an image document to the database matching the validator schema.

    :param image_blob: Binary data of the image (required)
    :param prompts: List of dicts with 'type' and 'text' keys describing the prompts used for generation
    :param pipeline: Name of the pipeline used for generation (e.g., 'text2img', 'img2img', 'inpainting')
    :param model: (Optional) Name of the model used for generation
    :param num_inference_steps: (Optional) Number of inference steps used in generation
    :param guidance_scale: (Optional) Guidance scale value used in generation
    :param strength: (Optional) Strength parameter for img2img generation
    :param num_frames: (Optional) Number of frames for interpolation (if applicable)
    :param fps: (Optional) Frames per second for interpolation (if applicable)
    :param lora: (Optional) Dict with 'name' and 'strength' keys describing the LoRA used for generation
    :param mask: (Optional) Dict with mask information used for inpainting generation
    :param embedding: (Optional) List of floats representing the image embedding or fingerprint
    :param score: (Optional) Aesthetic score assigned to the image
    :param ranking: (Optional) Ranking of the image among a set of generated images
    :param cluster: (Optional) Cluster assignment for the image based on similarity analysis

    :return: The ID of the inserted document as a string
    """

    # Build image dict with blob and type (video or image based on pipeline)
    generated_at = datetime.now()
    image = {
        "blob": image_blob,
        "name": f"{pipeline}_{generated_at.strftime('%Y%m%d-%H%M%S')}"
    }
    image["type"] = "video" if pipeline == "text2img-interpolation" else "image"

    # Build generation dict, only include pipeline (required) and non-None values
    generation = {
        "pipeline": pipeline,
    }
    if model is not None:
        generation["model"] = model
    if num_inference_steps is not None:
        generation["num_inference_steps"] = num_inference_steps
    if guidance_scale is not None:
        generation["guidance_scale"] = guidance_scale
    if strength is not None:
        generation["strength"] = strength
    if num_frames is not None:
        generation["num_frames"] = num_frames
    if fps is not None:
        generation["fps"] = fps
    if lora is not None:
        generation["lora"] = lora
    if mask is not None:
        generation["mask"] = mask

    # Build analysis dict, excluding None values
    analysis = {}
    if score is not None:
        analysis["score"] = score
    if ranking is not None:
        analysis["ranking"] = ranking
    if cluster is not None:
        analysis["cluster"] = cluster

    # Auto-compute embedding only if not provided
    if embedding is not None:
        computed_embedding = embedding
    else:
        computed_embedding = compute_embedding_from_blob(image_blob)

    # Construct the document to be inserted
    document = {
        "image": image,
        "prompt": {
            "prompts": prompts
        },
        "generation": generation,
        "embedding": computed_embedding,
        "analysis": analysis,
        "generated_at": generated_at
    }

    # Insert the document into the collection and return the inserted ID
    result = collection.insert_one(document)

    # Recalculate clustering for all images
    docs = list(collection.find({"embedding": {"$exists": True}}))

    labels = compute_clusters(docs, n_clusters=3)

    if labels is not None:
        for doc, label in zip(docs, labels):
            collection.update_one(
                {"_id": doc["_id"]},
                {"$set": {"analysis.cluster": int(label)}}
            )
    return str(result.inserted_id)


def get_all_images(by_rank: bool = False, rank: int = None) -> List[Dict[str, Any]]:
    """
    Retrieve all images from the database, optionally filtered by ranking.

    :param by_rank: If True, filter images by ranking range (1 to rank value)
    :param rank: Maximum ranking value to retrieve (only used if by_rank is True)
    :return: List of image documents with blob converted to base64 for API responses
    """

    # Build query filter
    query_filter = {}
    if by_rank and rank is not None:
        query_filter["analysis.ranking"] = {"$lte": rank, "$gte": 1}

    # Retrieve documents from the collection sorted by ranking ascending when filtering by rank, otherwise by insertion order
    sort_order = [("analysis.ranking", 1)] if by_rank else [("generated_at", -1)]

    # Exclude the 'generation.mask' field from the results to reduce payload size
    images = list(collection.find(query_filter, {"generation.mask": 0}, sort=sort_order))

    # Convert data for API response: ObjectId to string, datetime to ISO format, and blob to base64
    for image in images:
        image["_id"] = str(image["_id"])
        image["generated_at"] = image["generated_at"].strftime('%Y%m%d-%H%M%S')
        if "image" in image and "blob" in image["image"]:
            image["image"]["blob"] = base64.b64encode(image["image"]["blob"]).decode()

    return images


def update_image_analysis(image_id: str, score: float = None, ranking: int = None, cluster: int = None) -> bool:
    """
    Update the analysis fields of an image document.

    :param image_id: The ID of the image document to update
    :param score: Aesthetic score to update (optional)
    :param ranking: Ranking to update (optional)
    :param cluster: Cluster assignment to update (optional)

    :return: True if the update was successful, False otherwise
    """

    update_fields = {}
    if score is not None:
        update_fields["analysis.score"] = score
    if ranking is not None:
        update_fields["analysis.ranking"] = ranking
    if cluster is not None:
        update_fields["analysis.cluster"] = cluster

    if not update_fields:
        return False  # No fields to update

    result = collection.update_one(
        {"_id": ObjectId(image_id)},
        {"$set": update_fields}
    )
    return result.modified_count > 0
