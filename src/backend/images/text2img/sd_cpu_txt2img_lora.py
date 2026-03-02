from lib.fastsdcpu.models.lcmdiffusion_setting import (
    DiffusionTask,
    LCMDiffusionSetting,
    LCMLora,
)

from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
import src.user_consts as consts
import os

from lib.fastsdcpu.lora import (
    get_lora_models,
    get_active_lora_weights,
    update_lora_weights,
    load_lora_weight,
)




# -------------------------------------------------------
# 1) Example with 3D rendering (STYLE)
# -------------------------------------------------------
lcm_diffusion_setting = LCMDiffusionSetting()
lcm_diffusion_setting.prompt = "3D Render Style, 3DRenderAF, An astronaut, colorful,"
lcm_diffusion_setting.inference_steps = 4
lcm_diffusion_setting.use_lcm_lora = True
lcm_diffusion_setting.lora.enabled = True
lcm_diffusion_setting.lora.weight = 1.0
lcm_diffusion_setting.lora.path = os.path.join(consts.IN_FOLDER, 'LoRA', 'style', '3DRedmond15V-LiberteRedmond-3DRenderStyle-3DRenderAF.safetensors')

model = LCMTextToImage()
model.init(lcm_diffusion_setting=lcm_diffusion_setting)
load_lora_weight(
         model.pipeline,
         lcm_diffusion_setting,
     )
model.pipeline.set_adapters(["lcm", "3DRedmond15V-LiberteRedmond-3DRenderStyle-3DRenderAF"], adapter_weights=[0.55, 1.2])
print(model.pipeline.get_active_adapters())
print(model.pipeline.get_list_adapters())
result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
image = result[0]
image.save("test_style_3DRenderAF.png")
# # -------------------------------------------------------



# -------------------------------------------------------
# 2) Example with pixel art (STYLE)
# -------------------------------------------------------
lcm_diffusion_setting = LCMDiffusionSetting()
lcm_diffusion_setting.prompt = "Beautiful blonde girl, stunning, detailed, portrait, pixel art, PixArFK,"
lcm_diffusion_setting.inference_steps = 8
lcm_diffusion_setting.use_lcm_lora = True
lcm_diffusion_setting.lora.enabled = True
lcm_diffusion_setting.lora.weight = 1.5
lcm_diffusion_setting.lora.path = os.path.join(consts.IN_FOLDER, 'LoRA', 'style', 'PixelArtRedmond15V-PixelArt-PIXARFK.safetensors')

model = LCMTextToImage()
model.init(lcm_diffusion_setting=lcm_diffusion_setting)
load_lora_weight(
        model.pipeline,
        lcm_diffusion_setting,
    )

print(model.pipeline.get_active_adapters())
print(model.pipeline.get_list_adapters())
result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
image = result[0]
image.save("test_style_pixel_art.png")
# # -------------------------------------------------------



# -------------------------------------------------------
# 3) Example with my cat (CONCEPT)
# -------------------------------------------------------
lcm_diffusion_setting = LCMDiffusionSetting()
lcm_diffusion_setting.prompt = "style of zrty_cttc, a photo of cat sitting on a street bench"
lcm_diffusion_setting.inference_steps = 8
lcm_diffusion_setting.use_lcm_lora = True
lcm_diffusion_setting.lora.enabled = True
lcm_diffusion_setting.lora.weight = 0.65
lcm_diffusion_setting.lora.path = os.path.join(consts.IN_FOLDER, 'LoRA', 'concept', 'my_cat-zrty_cttc.safetensors')
model = LCMTextToImage()
model.init(lcm_diffusion_setting=lcm_diffusion_setting)
load_lora_weight(
       model.pipeline,
       lcm_diffusion_setting,
    )
result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
image = result[0]
image.save("test_my_cat.png")
# # -------------------------------------------------------



# -------------------------------------------------------
# 4) Example with my dog (CONCEPT)
# -------------------------------------------------------
lcm_diffusion_setting = LCMDiffusionSetting()
lcm_diffusion_setting.prompt = "A photo of sks_dog dog with a hawaiian hat in a beautiful garden"
lcm_diffusion_setting.inference_steps = 8
lcm_diffusion_setting.use_lcm_lora = True
lcm_diffusion_setting.lora.enabled = True
lcm_diffusion_setting.lora.weight = 0.5
lcm_diffusion_setting.lora.path = os.path.join(consts.IN_FOLDER, 'LoRA', 'concept', 'my_dog-sks_dog.safetensors')

model = LCMTextToImage()
model.init(lcm_diffusion_setting=lcm_diffusion_setting)
load_lora_weight(
        model.pipeline,
        lcm_diffusion_setting,
    )


result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
image = result[0]
image.save("test_my_dog.png")
# -------------------------------------------------------