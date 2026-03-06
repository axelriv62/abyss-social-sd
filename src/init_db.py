from pymongo import MongoClient, ASCENDING, DESCENDING
import user_consts as consts

client = MongoClient(consts.MONGO_URI)
db = client[consts.MONGO_DB]

validator = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["image", "prompt", "generation", "embedding", "analysis", "generated_at"],
        "properties": {
            "image": {
                "bsonType": "object",
                "required": ["blob", "name", "type"],
                "properties": {
                    "blob": {"bsonType": "binData"},
                    "name": {"bsonType": "string"},
                    "type": {"bsonType": "string"} # e.g., "image" or "video"
                }
            },
            "prompt": {
                "bsonType": "object",
                "required": ["prompts"],
                "properties": {
                     "prompts": {
                         "bsonType": "array",
                         "items": {
                             "bsonType": "object",
                             "required": ["type", "text"],
                             "properties": {
                                 "type": {"bsonType": "string"}, # e.g., "main", "negative", "style"
                                 "text": {"bsonType": "string"}
                             }
                         }
                     }
                }
            },
            "generation": {
                "bsonType": "object",
                "required": ["pipeline"],
                "properties": {
                    "pipeline": {"bsonType": "string"},
                    "model": {"bsonType": "string"},
                    "num_inference_steps": {"bsonType": "int"},
                    "guidance_scale": {"bsonType": "double"},
                    "strength": {"bsonType": "double"},
                    "seed": {"bsonType": "int"},
                    # used for txt2img with interpolation
                    "num_frames": {"bsonType": "int"},
                    "fps": {"bsonType": "int"},
                    # used for txt2img with lora
                    "lora": {
                        "bsonType": "object",
                        "required": ["name", "strength"],
                        "properties": {
                            "name": {"bsonType": "string"},
                            "strength": {"bsonType": "double"}
                        }
                    },
                    # used for inpainting
                    "mask": {
                        "bsonType": "object",
                        "required": ["mask_type", "mask_image"],
                        "properties": {
                            "mask_type": {"bsonType": "string"},
                            "mask_prompt": {"bsonType": "string"},
                            "mask_image": {"bsonType": "binData"},
                        }
                    }
                }
            },
            "embedding": {
                "bsonType": "array",
                "items": {"bsonType": "double"} # todo: issue #8
            },
            "analysis": {
                "bsonType": "object",
                "properties": {
                    "score": {"bsonType": "double"},
                    "ranking": {"bsonType": "int"},
                    "cluster": {"bsonType": "int"}
                }
            },
            "generated_at": {"bsonType": "date"}
        }
    }
}


def check_if_collection_exists_or_create():
    """
    Check if the "images" collection exists in the MongoDB database, and if not, create it with the validator and index.
    """
    if consts.MONGO_COLLECTION not in db.list_collection_names():
        db.create_collection(consts.MONGO_COLLECTION, validator=validator)
        db.images.create_index([("analysis.score", ASCENDING)])
        db.images.create_index([("analysis.ranking", ASCENDING)])
        db.images.create_index([("analysis.cluster", ASCENDING)])
        db.images.create_index([("generated_at", DESCENDING)])
        print(f"Collection '{consts.MONGO_COLLECTION}' created with validation and indexes!")

    if consts.MONGO_COLLECTION_POSTS not in db.list_collection_names():
        posts_validator = {
            "$jsonSchema": {
                "bsonType": "object",
                "required": ["session_id", "image_url", "caption", "published_at"],
                "properties": {
                    "session_id": {"bsonType": "string"},
                    "image_url":  {"bsonType": "string"},
                    "caption":    {"bsonType": "string"},
                    "published_at": {"bsonType": "date"}
                }
            }
        }
        db.create_collection(consts.MONGO_COLLECTION_POSTS, validator=posts_validator)
        db[consts.MONGO_COLLECTION_POSTS].create_index([("published_at", DESCENDING)])
        print(f"Collection '{consts.MONGO_COLLECTION_POSTS}' created with validation and indexes!")

