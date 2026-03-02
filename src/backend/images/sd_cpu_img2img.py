from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline

def generate(init_image, prompt, num_inference_steps=4, guidance_scale=1, strength=0.5, num_images_per_prompt=1):
    """
    Generate an image based on the given prompt and initial image using an img2img pipeline.
    :param init_image: PIL Image object or file path
    :param prompt: the prompt to guide the image generation
    :param num_inference_steps: the number of inference steps to perform (default is 4)
    :param guidance_scale: the scale for classifier-free guidance (default is 1)
    :param strength: the strength of the transformation applied to the initial image (default is 0.5)
    :param num_images_per_prompt: the number of images to generate for each prompt (default is 1)
    :return: PIL Image
    """

    if isinstance(init_image, str):
        from diffusers.utils import load_image
        init_image = load_image(init_image)

    pipeline = get_lcm_model_pipeline()
    img_to_img_pipeline = get_image_to_image_pipeline(pipeline)

    result_images = img_to_img_pipeline(
        image=init_image,
        prompt=prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        strength=strength,
        num_images_per_prompt=num_images_per_prompt,
    ).images

    return result_images[0]
