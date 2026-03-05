from PIL import Image as PILImage, Image
from PIL.PngImagePlugin import PngInfo
import time

import user_consts as consts

OPACITY = 128  # Default opacity for watermark (0-255, where 255 is fully opaque)
PADDING = 10  # Padding from the edges for the watermark

def add_watermark(image: PILImage) -> PILImage:
    """
    Add a watermark (watermark) to the bottom right of an image with transparency.

    Args:
        image: PIL Image object
        opacity: Opacity level (0-255, where 255 is fully opaque)

    Returns:
        Image with watermark applied
    """
    watermark = Image.open(consts.WATERMARK_PATH).convert('RGBA')

    # Resize watermark to 20% of image width (maintains aspect ratio)
    scale_factor = 0.4
    new_width = int(image.width * scale_factor)
    watermark.thumbnail((new_width, new_width), Image.Resampling.LANCZOS)

    # Adjust opacity
    alpha = watermark.split()[3]
    alpha = alpha.point(lambda p: int(p * OPACITY / 255))
    watermark.putalpha(alpha)

    # Convert original image to RGBA if needed
    image = image.convert('RGBA')

    # Calculate position for bottom right
    position = (
        image.width - watermark.width - PADDING * 5,
        image.height - watermark.height - PADDING
    )

    # Paste watermark at bottom right
    image.paste(watermark, position, watermark)

    return image.convert('RGB')


def add_metadata(image: PILImage, metadata: dict) -> tuple[PILImage, PngInfo]:
    """
    Add metadata to an image (stored in PNG info).

    Args:
        image: PIL Image object
        metadata: Dictionary of metadata (key-value pairs)

    Returns:
        Tuple of (Image, PngInfo) with metadata embedded
    """
    pnginfo = PngInfo()

    for key, value in metadata.items():
        pnginfo.add_text(str(key), str(value))

    pnginfo.add_text("time", time.strftime("%Y-%m-%d-%H:%M:%S"))
    pnginfo.add_text("name", time.strftime("%Y-%m-%d-%H:%M:%S"))

    return image, pnginfo


def tag_image(image: PILImage, metadata: dict) -> PILImage:
    """
    Add a watermark and metadata to an image.

    Args:
        image: PIL Image object
        metadata: Dictionary of metadata (key-value pairs)
    Returns:
        Image with watermark and metadata embedded
    """
    image_with_watermark = add_watermark(image)
    tagged_image, pnginfo = add_metadata(image_with_watermark, metadata)

    return tagged_image, pnginfo
