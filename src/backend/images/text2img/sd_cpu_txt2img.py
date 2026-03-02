from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from .pipeline_rf import RectifiedFlowPipeline
import torch

def generate(prompt, style=None):
    pipe = RectifiedFlowPipeline.from_pretrained("XCLIU/instaflow_0_9B_from_sd_1_5", torch_dtype=torch.float32)

    pipe.to("cpu")

    if style:
        prompt = f"{prompt}, style: {style}"

    images = pipe(prompt=prompt,
                  num_inference_steps=1,
                  guidance_scale=0.0).images

    images[0].save("./image_instaflow.png")

    return images[0]