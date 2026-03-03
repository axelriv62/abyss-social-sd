from pymongo import MongoClient, ASCENDING, DESCENDING
client = MongoClient("mongodb://localhost:27017/")
db = client["sae25"]

if "images" in db.list_collection_names():
    db.drop_collection("images")

validator = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": ["imageData", "promptData", "generation", "embedding", "analysis", "createdAt"],
        "properties": {
            "imageData": {
                "bsonType": "object",
                "required": ["blob", "format", "width", "height"],
                "properties": {
                    "blob": {"bsonType": "binData"},
                    "format": {"bsonType": "string"},
                    "width": {"bsonType": "int"},
                    "height": {"bsonType": "int"}
                }
            },
            "promptData": {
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
                "required": ["model", "steps", "guidanceScale", "seed"],
                "properties": {
                    "model": {"bsonType": "string"},
                    "steps": {"bsonType": "int"},
                    "guidanceScale": {"bsonType": "double"},
                    "seed": {"bsonType": "int"},
                    "sampler": {"bsonType": "string"},
                    "pipeline": {"bsonType": "string"},
                    "loraUsed": {"bsonType": ["string", "null"]},
                    "generationTime": {"bsonType": "double"}
                }
            },
            "embedding": {
                "bsonType": "array",
                "items": {"bsonType": "double"}
            },
            "analysis": {
                "bsonType": "object",
                "properties": {
                    "aestheticScore": {"bsonType": "double"},
                    "ranking": {"bsonType": "int"},
                    "cluster": {"bsonType": "int"}
                }
            },
            "watermark": {"bsonType": "bool"},
            "createdAt": {"bsonType": "date"}
        }
    }
}

db.create_collection("images", validator=validator)

db.images.create_index([("analysis.aestheticScore", DESCENDING)])
db.images.create_index([("analysis.cluster", ASCENDING)])
db.images.create_index([("createdAt", DESCENDING)])
db.images.create_index([("generation.seed", ASCENDING)])

print("Collection 'images' créée avec validation et index !")
