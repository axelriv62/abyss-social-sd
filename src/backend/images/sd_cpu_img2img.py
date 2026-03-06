import base64
from io import BytesIO
from bson import Binary
from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline
from PIL import Image


from user_consts import STYLES
from backend.utils import mongo
from backend.utils.tagger import tag_image
from backend.utils.progressbar import make_callback


def generate(init_image: "Image.Image", prompt: str, originalprompt : str, style: str = None, num_inference_steps: int = 4,
             guidance_scale: float = 1.0, strength: float = 0.5) -> str:
    """
    Generate an image based on the given prompt and initial image using an img2img pipeline.
    The generated image is tagged with watermark and metadata before being stored in MongoDB.

    :param init_image: PIL Image object (required)
    :param prompt: the prompt to guide the image generation (required)
    :param originalprompt: original prompt before enhancement
    :param style: the style to apply to the generated image (optional)
    :param num_inference_steps: the number of inference steps to perform (default is 4)
    :param guidance_scale: the scale for classifier-free guidance (default is 1)
    :param strength: the strength of the transformation applied to the initial image (default is 0.5)

    :return: Base64 encoded PNG image
    """

    # Get the LCM model pipeline and the img2img pipeline
    pipeline = get_lcm_model_pipeline()
    img_to_img_pipeline = get_image_to_image_pipeline(pipeline)

    # Store the original prompt for MongoDB storage before appending the style
    input_prompt = prompt
    if style: prompt = f"{prompt}, style: {STYLES[style]}"

    callback = make_callback(num_inference_steps)

    # Generate the image using the img2img pipeline
    result = img_to_img_pipeline(
        image=init_image,
        prompt=prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        strength=strength,
        callback_on_step_end=callback
    ).images[0]

    # Tag the generated image with watermark and metadata
    metadata = {
        "pipeline": "img2img",
        "prompt": input_prompt,
        "model": "lcm",
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "strength": strength,
    }
    if style: metadata["style"] = STYLES[style]
    result, pnginfo = tag_image(result, metadata)

    # Prepare prompts for MongoDB storage, including both the main prompt and the style if provided
    prompts = [{"type": "enhanced", "text": input_prompt}]
    prompts.append({"type": "original", "text": originalprompt})
    if style: prompts.append({"type": "style", "text": STYLES[style]})

    # Convert PIL Image
    buffered = BytesIO()
    result.save(buffered, format="PNG", pnginfo=pnginfo)
    result_blob = Binary(buffered.getvalue()) # to bytes for MongoDB storage
    result_base64 = base64.b64encode(buffered.getvalue()).decode() # to base64 for the frontend

    # Store the generated image and its metadata in MongoDB
    mongo.add_image(
        image_blob=result_blob,
        prompts=prompts,
        pipeline="img2img",
        model="lcm",
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        strength=strength,
    )

    return result_base64
