import base64
import os
import tempfile

import numpy as np
from moviepy.editor import ImageSequenceClip

from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.backend.utils.tagger import tag_image


def _images_to_data_uri_mp4(frames_rgb, fps=8):
    clip = ImageSequenceClip(frames_rgb, fps=fps)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_path = tmp.name

    clip.write_videofile(out_path, codec="libx264", audio=False, verbose=False, logger=None)

    with open(out_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    try:
        os.remove(out_path)
    except OSError:
        pass

    return "data:video/mp4;base64," + b64


def generate_video(prompt, interpolation_option="1prompt", num_frames=12,
                   num_inference_steps=4, guidance_scale=1.0, fps=8):
    pipe = get_lcm_model_pipeline()  # même logique que img2img

    frames = []
    prompt_a = prompt
    prompt_b = prompt + ", in a different season, different lighting"

    negative_prompt = "blurry, low quality, deformed, distorted"

    for i in range(num_frames):
        alpha = i / (num_frames - 1) if num_frames > 1 else 0.0

        if interpolation_option == "posneg":
            out = pipe(
                prompt=prompt_a,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale
            ).images[0]

        elif interpolation_option == "2prompts":
            use_prompt = prompt_a if alpha < 0.5 else prompt_b
            out = pipe(
                prompt=use_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale
            ).images[0]

        else:
            seed = 42 + i
            generator = np.random.RandomState(seed)  # fallback
            out = pipe(
                prompt=prompt_a,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale
            ).images[0]

        metadata = {
            "pipeline": "text2img-interpolation",
            "prompt": prompt,
        }
        out = tag_image(out, metadata)

        frames.append(np.array(out.convert("RGB"), dtype=np.uint8))

    return _images_to_data_uri_mp4(frames, fps=fps)