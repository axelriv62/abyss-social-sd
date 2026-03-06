from .pipeline_rf import RectifiedFlowPipeline
import torch
from torchvision import transforms
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline
from .scheduler_perflow import PeRFlowScheduler
from bson import Binary
import base64
from io import BytesIO

from user_consts import STYLES
from backend.utils import mongo
from backend.utils.tagger import tag_image
from backend.utils.progressbar import make_callback

INSTAFLOW_MODEL = "XCLIU/instaflow_0_9B_from_sd_1_5"
PERFLOW_MODEL = "hansyan/perflow-sd15-dreamshaper"

def generate_instaflow(prompt: str, originalprompt : str, style: str = None):
    """
    Generates an image based on the given prompt and style using the RectifiedFlowPipeline.

    :param prompt: Text prompt to guide the image generation
    :param originalprompt: Original prompt before enhancement
    :param style: Style to apply to the generated image (optional)
    :return: Base64 encoded PNG image
    """
    pipe = RectifiedFlowPipeline.from_pretrained(INSTAFLOW_MODEL, torch_dtype=torch.float32)
    pipe.to("cpu")

    if style:
        prompt = f"{prompt}, style: {style}"

    interence_steps = 1
    guidance_scale = 0.0

    result = pipe(prompt=prompt,
                  num_inference_steps=interence_steps,
                  guidance_scale=guidance_scale).images[0]

    # Tag the generated image with watermark and metadata
    metadata = {
        "pipeline": "txt2img",
        "prompt": prompt,
        "model": "instaflow",
        "num_inference_steps": interence_steps,
        "guidance_scale": guidance_scale
    }

    if style: metadata["style"] = STYLES[style]
    result, pnginfo = tag_image(result, metadata)

    # Prepare prompts for MongoDB storage, including both the main prompt and the style if provided
    prompts = [{"type": "enhanced", "text": prompt}]
    prompts.append({"type": "original", "text": originalprompt})
    if style: prompts.append({"type": "style", "text": STYLES[style]})

    # Convert PIL Image
    buffered = BytesIO()
    result.save(buffered, format="PNG", pnginfo=pnginfo)
    result_blob = Binary(buffered.getvalue())  # to bytes for MongoDB storage
    result_base64 = base64.b64encode(buffered.getvalue()).decode()  # to base64 for the frontend

    # Store the generated image and its metadata in MongoDB
    mongo.add_image(
        image_blob=result_blob,
        prompts=prompts,
        pipeline="txt2img",
        model="instaflow",
        num_inference_steps=interence_steps,
        guidance_scale=guidance_scale
    )

    return result_base64


def generate_perflow(prompt: str, originalprompt : str, style: str = None):
    """
    Generates an image based on the given prompt and style using the StableDiffusionPipeline with PeRFlowScheduler.

    :param prompt: Text prompt to guide the image generation
    :param originalprompt: Original prompt before enhancement
    :param style: Style to apply to the generated image (optional)
    :return: Base64 encoded PNG image
    """

    pipe = StableDiffusionPipeline.from_pretrained(PERFLOW_MODEL, torch_dtype=torch.float32)
    pipe.scheduler = PeRFlowScheduler.from_config(pipe.scheduler.config, prediction_type="diff_eps", num_time_windows=4)
    pipe.to("cpu", torch.float32)

    generator = torch.Generator("cpu").manual_seed(1024)

    if style:
        prompt = f"{prompt}, style: {style}"

    num_inference_steps = 8
    guidance_scale = 7.5

    callback = make_callback(num_inference_steps)

    samples = pipe(
        prompt=[prompt],
        height=512,
        width=512,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        output_type='pt',
        callback_on_step_end=callback
    ).images

    to_pil = transforms.ToPILImage()
    result = to_pil(samples[0])

    # Tag the generated image with watermark and metadata
    metadata = {
        "pipeline": "txt2img",
        "prompt": prompt,
        "model": "perflow",
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale
    }

    if style: metadata["style"] = STYLES[style]
    result, pnginfo = tag_image(result, metadata)

    # Prepare prompts for MongoDB storage, including both the main prompt and the style if provided
    prompts = [{"type": "enhanced", "text": prompt}]
    prompts.append({"type": "original", "text": originalprompt})
    if style: prompts.append({"type": "style", "text": STYLES[style]})

    # Convert PIL Image
    buffered = BytesIO()
    result.save(buffered, format="PNG", pnginfo=pnginfo)
    result_blob = Binary(buffered.getvalue())  # to bytes for MongoDB storage
    result_base64 = base64.b64encode(buffered.getvalue()).decode()  # to base64 for the frontend

    # Store the generated image and its metadata in MongoDB
    mongo.add_image(
        image_blob=result_blob,
        prompts=prompts,
        pipeline="txt2img",
        model="perflow",
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale
    )

    return result_base64
