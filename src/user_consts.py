import os

# Get the absolute path of this file's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(SCRIPT_DIR)

# Input directory for LoRA weights and other resources
IN_FOLDER = os.path.join(APP_ROOT, "in")
WATERMARK_PATH = os.path.join(IN_FOLDER, "watermark.png")

# Mock mode for testing without torch/heavy ML libraries
MOCK_MODE_ENV = os.getenv("MOCK_MODE", "false").lower()
MOCK_MODE = MOCK_MODE_ENV in ("true", "mock", "1", "yes")
PLACEHOLDER_IMAGE_PATH = os.path.join(IN_FOLDER, "placeholder.png")

# MongoDB connection details for storing generated images and videos
MONGO_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
MONGO_DB = os.getenv("MONGO_DB", "abyss-social")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "Images")
MONGO_COLLECTION_POSTS = os.getenv("MONGO_COLLECTION_POSTS", "Posts-SD")

# Style descriptions for different artistic styles, which can be used as prompts or references for image generation
STYLES = {
    "anime": "anime, vibrant colors, big eyes, dynamic poses, energetic",
    "pixel_art": "pixelated, retro, 8-bit, blocky, video game style",
    "watercolor": "soft colors, fluid, light strokes, blended, artistic",
    "cyberpunk": "neon lights, futuristic, dystopian, dark, high-tech",
    "fantasy": "mythical, magical, creatures, enchanted, medieval",
    "surrealism": "dreamlike, bizarre, abstract, distorted, symbolic",
    "steampunk": "victorian, steam-powered, gears, mechanical, brass",
    "comic_book": "bold lines, bright colors, dynamic action, heavy ink",
    "impressionism": "soft brushstrokes, light, mood, atmospheric, color play",
    "minimalism": "simple, clean, few colors, abstract, geometric shapes"
}
