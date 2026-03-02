from pipeline_rf import RectifiedFlowPipeline
import torch

pipe = RectifiedFlowPipeline.from_pretrained("XCLIU/instaflow_0_9B_from_sd_1_5", torch_dtype=torch.float32)
### switch to torch.float32 for higher quality

pipe.to("cpu")  ### if GPU is not available, comment this line

prompt = "A hyper-realistic photo of a cute cat."

### InstaFlow-0.9B is a one-step text-to-image generative model.
### It only allows num_inference_steps=1 and guidance_scale=0.0; it does not support negative prompts (for now)
images = pipe(prompt=prompt,
              num_inference_steps=1,
              guidance_scale=0.0).images
images[0].save("./image_instaflow.png")