from .pipeline_rf import RectifiedFlowPipeline
import torch
from torchvision import transforms
from diffusers.pipelines.stable_diffusion import StableDiffusionPipeline
from .scheduler_perflow import PeRFlowScheduler

INSTAFLOW_MODEL = "XCLIU/instaflow_0_9B_from_sd_1_5"
PERFLOW_MODEL = "hansyan/perflow-sd15-dreamshaper"

def generate_instaflow(prompt: str, style: str = None):
    """Generates an image based on the given prompt and style using the RectifiedFlowPipeline."""
    pipe = RectifiedFlowPipeline.from_pretrained(INSTAFLOW_MODEL, torch_dtype=torch.float32)
    pipe.to("cpu")

    if style:
        prompt = f"{prompt}, style: {style}"

    image = pipe(prompt=prompt,
                  num_inference_steps=1,
                  guidance_scale=0.0).images[0]

    return image


def generate_perflow(prompt: str, style: str = None):
    """Generates an image based on the given prompt and style using the StableDiffusionPipeline with PeRFlowScheduler."""

    pipe = StableDiffusionPipeline.from_pretrained(PERFLOW_MODEL, torch_dtype=torch.float32)
    pipe.scheduler = PeRFlowScheduler.from_config(pipe.scheduler.config, prediction_type="diff_eps", num_time_windows=4)
    pipe.to("cpu", torch.float32)

    generator = torch.Generator("cpu").manual_seed(1024)

    if style:
        prompt = f"{prompt}, style: {style}"

    samples = pipe(
        prompt=[prompt],
        height=512,
        width=512,
        num_inference_steps=8,
        guidance_scale=7.5,
        generator=generator,
        output_type='pt',
    ).images

    to_pil = transforms.ToPILImage()
    image = to_pil(samples[0])

    image.save("./image_perflow.png")

    return image