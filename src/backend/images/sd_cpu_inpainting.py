import PIL
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from diffusers import StableDiffusionInpaintPipeline
import torch
import cv2

processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")


def generate(init_image, mask, prompt, num_inference_steps=4, guidance_scale=1, num_images_per_prompt=1):
    """
    Generate an image based on the given prompt and initial image using an img2img pipeline.
    :param init_image: PIL Image object
    :param mask: PIL Image object or prompt for the mask
    :param prompt: the prompt to guide the image generation
    :param num_inference_steps: the number of inference steps to perform (default is 4)
    :param guidance_scale: the scale for classifier-free guidance (default is 1)
    :param num_images_per_prompt: the number of images to generate for each prompt (default is 1)
    :return: PIL Image
    """

    pipeline = get_lcm_model_pipeline()
    components = pipeline.components
    intpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    # Handle text-based mask prompt
    if isinstance(mask, str):
        # Generate a mask image from the text prompt
        mask_image = generate_mask_from_prompt(init_image, mask)
    else:
        # mask is already a PIL Image
        mask_image = mask
        # Ensure mask is in correct format (grayscale)
        if mask_image.mode != 'L':
            mask_image = mask_image.convert('L')

    result_images = intpainting_pipeline(
        image=init_image,
        mask_image=mask_image,
        prompt=prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        num_images_per_prompt=num_images_per_prompt,
    ).images

    return result_images[0], mask_image


def generate_mask_from_prompt(init_image, mask_prompt):
    """
    Generate a mask image from a text prompt describing what to inpaint.
    :param init_image: PIL Image object
    :param mask_prompt: string describing what to mask
    :return: PIL Image (grayscale mask)
    """
    inputs = processor(text=[mask_prompt], images=[init_image], padding="max_length", return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    preds = outputs.logits.unsqueeze(1)

    # Convert sigmoid output to numpy array
    mask_array = torch.sigmoid(preds[0][0]).cpu().numpy()

    # Normalize to 0-255 range
    mask_array = (mask_array * 255).astype('uint8')

    # Apply threshold to create binary mask
    thresh = 100
    bw_image = (mask_array > thresh).astype('uint8') * 255

    # Convert to PIL Image
    mask_image = PIL.Image.fromarray(bw_image)
    return mask_image
