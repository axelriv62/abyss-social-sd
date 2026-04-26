import base64
import os
from io import BytesIO
from PIL import Image
import user_consts as consts

def get_placeholder_image() -> str:
    """
    Returns a base64-encoded placeholder image for mock mode.
    Generates a simple gradient image if placeholder.png doesn't exist.
    """

    if os.path.exists(consts.PLACEHOLDER_IMAGE_PATH):
        with open(consts.PLACEHOLDER_IMAGE_PATH, 'rb') as f:
            return base64.b64encode(f.read()).decode()

    # Fallback: generate a simple placeholder image (512x512 gradient)
    image = Image.new('RGB', (512, 512))
    pixels = image.load()

    for y in range(512):
        for x in range(512):
            r = int(255 * (x / 512))
            g = int(255 * (y / 512))
            b = 128
            pixels[x, y] = (r, g, b)

    buf = BytesIO()
    image.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()

def get_placeholder_video() -> str:
    """
    Returns a base64-encoded placeholder video (actually just the image repeated).
    For now, returns the same as get_placeholder_image with a video data URI.
    """
    return f"data:video/mp4;base64,{get_placeholder_image()}"
