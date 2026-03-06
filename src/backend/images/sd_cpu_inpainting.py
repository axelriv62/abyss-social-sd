import base64
from io import BytesIO
from PIL import Image
from bson import Binary
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from diffusers import StableDiffusionInpaintPipeline
import torch


from user_consts import STYLES
from backend.utils import mongo
from backend.utils.tagger import tag_image
from backend.utils.progressbar import make_callback


MODEL_NAME = "CIDAS/clipseg-rd64-refined"
processor = CLIPSegProcessor.from_pretrained(MODEL_NAME)
model = CLIPSegForImageSegmentation.from_pretrained(MODEL_NAME)


def generate(init_image: "Image.Image", mask, prompt: str, originalprompt : str, style: str = None, num_inference_steps: int = 4, guidance_scale: float = 1.0) -> tuple[str, str]:
    """
    Generate an image based on the given prompt and initial image using an inpainting pipeline.
    The generated image is tagged with watermark and metadata before being stored in MongoDB.

    :param init_image: PIL Image object (required)
    :param mask: PIL Image object or prompt for the mask (required) - can be a text prompt describing what to mask or a PIL Image mask
    :param prompt: the prompt to guide the image generation (required)
    :param originalprompt: original prompt before enhancement
    :param style: the style to apply to the generated image (optional)
    :param num_inference_steps: the number of inference steps to perform (default is 4)
    :param guidance_scale: the scale for classifier-free guidance (default is 1)

    :return: Tuple of (result_base64, mask_base64) - Base64 encoded PNG images
    """

    # Prepare mask information for metadata and storage in MongoDB
    mask_infos = {}

    # Get the LCM model pipeline and the inpainting pipeline
    pipeline = get_lcm_model_pipeline()
    components = pipeline.components
    inpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    # Handle two cases: mask prompt (text) or mask image (drawing)
    if isinstance(mask, str):
        # Generate a mask image from the text prompt
        mask_image = generate_mask_from_prompt(init_image, mask)

        mask_infos["mask_type"] = "prompt"
        mask_infos["mask_prompt"] = mask
    else:
        # mask is already a PIL Image
        mask_infos["mask_type"] = "image"
        mask_image = mask
        # Ensure mask is in correct format (grayscale)
        if mask_image.mode != 'L':
            mask_image = mask_image.convert('L')

    # Store the original prompt for MongoDB storage before appending the style
    input_prompt = prompt
    if style:
        prompt = f"{prompt}, style: {STYLES[style]}"

    callback = make_callback(num_inference_steps)

    # Generate the inpainted image using the inpainting pipeline
    result = inpainting_pipeline(
        image=init_image,
        mask_image=mask_image,
        prompt=prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        callback_on_step_end=callback
    ).images[0]

    # Tag the generated image with watermark and metadata
    metadata = {
        "pipeline": "inpainting",
        "prompt": input_prompt,
        "mask_type": mask_infos,
        "model": MODEL_NAME,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
    }
    if style: metadata["style"] = STYLES[style]
    if isinstance(mask, str):
        metadata["mask_prompt"] = mask_infos.get("mask_prompt")
    result, pnginfo = tag_image(result, metadata)

    # Prepare prompts for MongoDB storage, including both the main prompt and the style if provided
    prompts = [{"type": "enhanced", "text": input_prompt}]
    prompts.append({"type": "original", "text": originalprompt})
    if style: prompts.append({"type": "style", "text": STYLES[style]})

    # Convert PIL Image
    buffered_image = BytesIO()
    result.save(buffered_image, format="PNG", pnginfo=pnginfo)
    result_blob = Binary(buffered_image.getvalue()) # to bytes for MongoDB storage
    result_base64 = base64.b64encode(buffered_image.getvalue()).decode() # to base64 for the frontend

    # Convert mask image to binary data for MongoDB storage
    buffered_mask = BytesIO()
    mask_image.save(buffered_mask, format='PNG')
    mask_infos["mask_image"] = Binary(buffered_mask.getvalue()) # to bytes for MongoDB storage
    mask_base64 = base64.b64encode(buffered_mask.getvalue()).decode()  # to base64 for the frontend

    # Store the generated image and its metadata in MongoDB
    mongo.add_image(
        image_blob=result_blob,
        prompts=prompts,
        pipeline="inpainting",
        model=MODEL_NAME,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        mask=mask_infos
    )

    return result_base64, mask_base64


def generate_mask_from_prompt(init_image, mask_prompt):
    """
    Generate a mask image from a text prompt describing what to inpaint.

    :param init_image: PIL Image object
    :param mask_prompt: string describing what to mask

    :return: PIL Image (grayscale mask)
    """

    # Use CLIPSeg to generate a mask from the text prompt
    inputs = processor(text=[mask_prompt], images=[init_image], padding="max_length", return_tensors="pt")

    # Generate the mask without computing gradients
    with torch.no_grad():
        outputs = model(**inputs)

    # Convert sigmoid output to numpy array
    preds = outputs.logits.unsqueeze(1)
    mask_array = torch.sigmoid(preds[0][0]).cpu().numpy()

    # Normalize to 0-255 range
    mask_array = (mask_array * 255).astype('uint8')

    # Apply threshold to create binary mask
    thresh = 100
    bw_image = (mask_array > thresh).astype('uint8') * 255

    # Convert to PIL Image
    mask_image = Image.fromarray(bw_image)
    return mask_image
