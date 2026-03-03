from pymongo import MongoClient, ASCENDING, DESCENDING

client = MongoClient("mongodb://localhost:27017/")
db = client["sae25"]

if "images" in db.list_collection_names():
    db.drop_collection("images")

validator = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["image", "prompt", "generation", "embedding", "analysis", "generated_at"],
        "properties": {
            "image": {
                "bsonType": "object",
                "required": ["blob"],
                "properties": {
                    "blob": {"bsonType": "binData"},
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
                                 "type": {"bsonType": "string"},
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

db.create_collection("images", validator=validator)

db.images.create_index([("analysis.aestheticScore", DESCENDING)])
db.images.create_index([("analysis.cluster", ASCENDING)])
db.images.create_index([("createdAt", DESCENDING)])
db.images.create_index([("generation.seed", ASCENDING)])

print("Collection 'images' créée avec validation et index !")
