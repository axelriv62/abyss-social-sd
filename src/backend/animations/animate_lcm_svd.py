import torch
from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif
from lib.fastsdcpu.lcm_text_to_image import get_lcm_model_pipeline
from diffusers import (
    DiffusionPipeline,
    AutoencoderTiny,
    UNet2DConditionModel,
    LCMScheduler,
    StableDiffusionPipeline,
)

adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM-SVD-xt").to("cpu")


pipe = AnimateDiffPipeline.from_pretrained("emilianJR/epiCRealism", motion_adapter=adapter).to("cpu")
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, beta_schedule="linear")

pipe.load_lora_weights("wangfuyun/AnimateLCM-SVD-xt", weight_name="AnimateLCM-SVD-xt-1.1.safetensors", adapter_name="lcm-lora")
pipe.set_adapters(["lcm-lora"], [0.8])

pipe.enable_vae_slicing()
#pipe.enable_model_cpu_offload()
pipe = pipe.to("cpu")

output = pipe(
    prompt="A space rocket with trails of smoke behind it launching into space from the desert, 4k, high resolution",
    negative_prompt="bad quality, worse quality, low resolution",
    num_frames=25,
    #guidance_scale=2.0,
    num_inference_steps=3,
    generator=torch.Generator("cpu").manual_seed(0),
)
frames = output.frames[0]
export_to_gif(frames, "animatelcm.gif")