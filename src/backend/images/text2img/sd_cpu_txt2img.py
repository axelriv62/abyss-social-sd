from fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from fastsdcpu.pipelines.lcm.text_to_image import LCMTextToImage


def generate(prompt, style=None, inference_steps=4):
    lcm_diffusion_setting = LCMDiffusionSetting()
    lcm_diffusion_setting.prompt = prompt
    lcm_diffusion_setting.inference_steps = inference_steps

    if style:
        lcm_diffusion_setting.style = style

    model = LCMTextToImage()
    model.init(lcm_diffusion_setting=lcm_diffusion_setting)
    result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
    return result