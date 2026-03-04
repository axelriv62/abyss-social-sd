import base64
import os
import tempfile

import numpy as np
from bson import Binary
from moviepy.editor import ImageSequenceClip

from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline

from src.backend.utils import mongo
from src.backend.utils.tagger import tag_image
from src.user_consts import STYLES
from backend.utils.progressbar import make_video_callback


def _images_to_data_uri_mp4(metadata, frames_rgb, fps=8) -> str:
    clip = ImageSequenceClip(frames_rgb, fps=fps)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        out_path = tmp.name

    clip.write_videofile(out_path, codec="libx264", audio=False, verbose=False, logger=None)

    with open(out_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
        result_blob = Binary(f.read()) # to bytes for MongoDB storage

        # Store the generated image and its metadata in MongoDB
        mongo.add_image(
            image_blob=result_blob,
            prompts=metadata["prompts"],
            pipeline=metadata["pipeline"],
            model=metadata["model"],
            num_inference_steps=metadata["num_inference_steps"],
            guidance_scale=metadata["guidance_scale"],
            num_frames=len(frames_rgb),
            fps=fps,
        )

    try:
        os.remove(out_path)
    except OSError:
        pass

    return "data:video/mp4;base64," + b64


def generate_video(prompt, originalprompt, interpolation_option="1prompt", style: str = None, num_frames=12,
                   num_inference_steps=4, guidance_scale=1.0, fps=8):

    pipe = get_lcm_model_pipeline()

    frames = []
    prompt_a = prompt
    prompt_b = prompt + ", in a different season, different lighting"

    negative_prompt = "blurry, low quality, deformed, distorted"

    # Store the original prompt for MongoDB storage before appending the style
    input_prompt_a = prompt_a
    if style: prompt_a = f"{prompt}, style: {STYLES[style]}"

    for i in range(num_frames):
        alpha = i / (num_frames - 1) if num_frames > 1 else 0.0

        callback = make_video_callback(i, num_frames, num_inference_steps)

        if interpolation_option == "posneg":
            out = pipe(
                prompt=prompt_a,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                callback_on_step_end=callback
            ).images[0]

        elif interpolation_option == "2prompts":
            use_prompt = prompt_a if alpha < 0.5 else prompt_b
            out = pipe(
                prompt=use_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                callback_on_step_end=callback
            ).images[0]

        else:
            seed = 42 + i
            generator = np.random.RandomState(seed)  # fallback
            out = pipe(
                prompt=prompt_a,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                callback_on_step_end=callback
            ).images[0]

        # Tag the generated image with watermark and metadata
        metadata = {
            "pipeline": "text2img-interpolation",
            "prompt": input_prompt_a,
            "model": "lcm",
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
        }
        if style: metadata["style"] = STYLES[style]
        result = tag_image(out, metadata)

        # Prepare prompts for MongoDB storage, including both the main prompt and the style if provided
        prompts = [{"type": "enhanced", "text": input_prompt_a}]
        prompts.append({"type": "original", "text": originalprompt})
        if style: prompts.append({"type": "style", "text": STYLES[style]})

        metadata["prompts"] = prompts

        frames.append(np.array(result.convert("RGB"), dtype=np.uint8))

    return _images_to_data_uri_mp4(metadata, frames, fps=fps)