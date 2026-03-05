import os

# Source directory of the project
PROJECT_PATH = ".."

# Input directory for LoRA weights and other resources
IN_FOLDER = os.path.join(PROJECT_PATH, "in")
WATERMARK_PATH = "/home/axel/Projects/sae/stable-diffusion/in/watermark.png"

# MongoDB connection details for storing generated images and videos
MONGO_URI = "mongodb://localhost:27017/"
MONGO_DB = "abyss-social-sd"
MONGO_COLLECTION = "images"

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
