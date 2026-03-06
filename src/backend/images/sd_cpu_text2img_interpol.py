import base64
import os
import tempfile
import time
from bson import Binary
import numpy as np
import torch
from moviepy.editor import ImageSequenceClip
from io import BytesIO
from PIL import Image
import imageio

from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from backend.utils.tagger import add_watermark, add_metadata
from backend.utils import mongo
from user_consts import STYLES
from backend.utils.progressbar import make_video_callback


# ── Helpers ──────────────────────────────────────────────────────────────────

def _slerp(v0: torch.Tensor, v1: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Spherical linear interpolation (slerp) between two tensors.

    :param v0: First tensor
    :param v1: Second tensor
    :param alpha: Interpolation factor (0.0 to 1.0)
    :return: Interpolated tensor
    """
    v0 = v0.float()
    v1 = v1.float()
    # Normalize to work on the hypersphere
    v0_n = v0 / (v0.norm(dim=-1, keepdim=True) + 1e-8)
    v1_n = v1 / (v1.norm(dim=-1, keepdim=True) + 1e-8)
    dot = (v0_n * v1_n).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    omega = torch.acos(dot.abs().clamp(max=1.0 - 1e-6))
    sin_omega = torch.sin(omega)
    cond = sin_omega.abs() < 1e-6
    slerp_val = (torch.sin((1.0 - alpha) * omega) / (sin_omega + 1e-8)) * v0 + \
                (torch.sin(alpha * omega)          / (sin_omega + 1e-8)) * v1
    lerp_val = (1.0 - alpha) * v0 + alpha * v1
    return torch.where(cond, lerp_val, slerp_val)


def _encode_prompt(pipe, prompt: str) -> torch.Tensor:
    """
    Returns the CLIP embeddings of a prompt.

    :param pipe: The diffusion pipeline
    :param prompt: Text prompt to encode
    :return: CLIP embeddings (1, seq_len, hidden)
    """
    tokens = pipe.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        return pipe.text_encoder(tokens.input_ids)[0]


def _make_latent(pipe, seed: int, height: int = 512, width: int = 512) -> torch.Tensor:
    """
    Generates a reproducible latent noise tensor from a seed.

    :param pipe: The diffusion pipeline
    :param seed: Random seed for reproducibility
    :param height: Image height (default: 512)
    :param width: Image width (default: 512)
    :return: Latent tensor
    """
    generator = torch.Generator().manual_seed(seed)
    channels = pipe.unet.config.in_channels
    h = height // pipe.vae_scale_factor
    w = width  // pipe.vae_scale_factor
    return torch.randn((1, channels, h, w), generator=generator)


def _images_to_data_uri_mp4(frames_rgb, metadata: dict, fps: int = 8) -> str:
    """
    Convert a list of RGB frames (numpy arrays) into an MP4 video, encode it as a data URI,
    and store the video in MongoDB with the provided metadata.

    :param frames_rgb: List of frames as RGB numpy arrays (shape: HxWx3, dtype: uint8)
    :param metadata: Dictionary containing metadata about the video generation (prompts, pipeline, model, etc.)
    :param fps: Frames per second for the output video (default: 8)
    :return: Data URI string of the MP4 video
    """

    # Apply watermark to each frame
    watermarked_frames = []
    for frame in frames_rgb:
        pil_frame = Image.fromarray(frame)
        watermarked_frame = add_watermark(pil_frame)
        watermarked_frames.append(np.array(watermarked_frame))

    # Write to a temporary file (ffmpeg requires a real path, not BytesIO)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        with imageio.get_writer(tmp_path, format='mp4', fps=fps) as writer:
            for frame in watermarked_frames:
                writer.append_data(frame)

        with open(tmp_path, "rb") as f:
            mp4_bytes = f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # Encode video for MongoDB storage and for frontend
    b64 = base64.b64encode(mp4_bytes).decode('utf-8')
    binary = Binary(mp4_bytes)

    # Store the video in MongoDB with metadata
    mongo.add_image(
        image_blob=binary,
        prompts=metadata["prompts"],
        pipeline=metadata["pipeline"],
        model=metadata["model"],
        fps=fps,
        embedding=[0.0] # Placeholder because MP4 blobs can't be embedded as images
    )

    return f"data:video/mp4;base64,{b64}"


# ── Generation ────────────────────────────────────────────────────────────────

def generate_video(originalprompt: str, prompt_a: str, prompt_b: str = "", style: str = None,
                   interpolation_option: str = "single_prompt",
                   num_frames: int = 12, num_inference_steps: int = 4,
                   guidance_scale: float = 1.0, fps: int = 8,
                   height: int = 512, width: int = 512) -> str:
    """
    Generate an interpolation video according to the selected strategy.

    - single_prompt : N frames of the same prompt, fixed seed (subtle animation)
    - pos_neg       : prompt_a = positive, prompt_b = negative (negative_prompt)
    - double_prompt : coordinated SLERP of CLIP embeddings + latent noise
                      → frame 0 = pure prompt_a, frame N-1 = pure prompt_b

    :param originalprompt: Original prompt before enhancement
    :param prompt_a: Primary prompt
    :param prompt_b: Secondary prompt (optional)
    :param style: Style to apply (optional)
    :param interpolation_option: Interpolation strategy ('single_prompt', 'pos_neg', or 'double_prompt')
    :param num_frames: Number of frames to generate (default: 12)
    :param num_inference_steps: Number of inference steps (default: 4)
    :param guidance_scale: Guidance scale factor (default: 1.0)
    :param fps: Frames per second for output video (default: 8)
    :param height: Image height (default: 512)
    :param width: Image width (default: 512)
    :return: Data URI string of the generated video
    """
    pipe = get_lcm_model_pipeline()
    frames = []

    # Store the original prompt for MongoDB storage before appending the style
    input_prompt_a = prompt_a
    input_prompt_b = prompt_b
    if style:
        prompt_a = f"{prompt_a}, style: {STYLES[style]}"

    prompts = [{"type": "main", "text": input_prompt_a}]
    prompts.append({"type": "original", "text": originalprompt})

    # ── Pre-compute for double_prompt ─────────────────────────────────────────
    if interpolation_option == "double_prompt" and prompt_b:
        emb_a      = _encode_prompt(pipe, prompt_a)   # (1, 77, 768)
        emb_b      = _encode_prompt(pipe, prompt_b)
        emb_uncond = _encode_prompt(pipe, "")

        # Two fixed latent noises: one for the start, one for the end
        lat_a = _make_latent(pipe, seed=42,   height=height, width=width)
        lat_b = _make_latent(pipe, seed=1337, height=height, width=width)

    for i in range(num_frames):
        alpha = i / (num_frames - 1) if num_frames > 1 else 0.0

        callback = make_video_callback(i, num_frames, num_inference_steps)

        # ── single_prompt ─────────────────────────────────────────────────────
        if interpolation_option == "single_prompt":
            gen = torch.Generator().manual_seed(42 + i)
            out = pipe(
                prompt=prompt_a,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=gen,
                callback_on_step_end=callback
            ).images[0]

        # ── pos_neg ───────────────────────────────────────────────────────────
        elif interpolation_option == "pos_neg":
            negative = prompt_b if prompt_b else "blurry, low quality, deformed, distorted"
            gen = torch.Generator().manual_seed(42)
            out = pipe(
                prompt=prompt_a,
                negative_prompt=negative,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=gen,
                callback_on_step_end=callback
            ).images[0]
            prompts.append({"type": "negative", "text": negative})

        # ── double_prompt : SLERP embeddings + SLERP latent ───────────────────
        elif interpolation_option == "double_prompt":
            if prompt_b:
                # 1. Interpolate text embeddings
                interp_emb = _slerp(emb_a, emb_b, alpha)          # (1, 77, 768)

                # 2. Interpolate the starting latent noise (same alpha)
                #    → ensures visual continuity between frames
                interp_lat = _slerp(
                    lat_a.reshape(1, -1),
                    lat_b.reshape(1, -1),
                    alpha
                ).reshape(lat_a.shape)

                out = pipe(
                    prompt_embeds=interp_emb,
                    negative_prompt_embeds=emb_uncond,
                    latents=interp_lat,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    callback_on_step_end=callback
                ).images[0]

                prompts.append({"type": "main", "text": input_prompt_b})
                prompts.append({"type": "original", "text": input_prompt_b})
            else:
                out = pipe(
                    prompt=prompt_a,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    callback_on_step_end=callback
                ).images[0]

        else:
            out = pipe(
                prompt=prompt_a,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                callback_on_step_end=callback
            ).images[0]

        # ...existing code...
        metadata = {
            "pipeline": "text2img-interpolation",
            "model": "lcm",
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
            "interpolation_option": interpolation_option,
            "alpha": round(alpha, 3),
        }

        if style:
            metadata["style"] = STYLES[style]
            prompts.append({"type": "style", "text": STYLES[style]})

        metadata["prompts"] = prompts

        frames.append(np.array(out.convert("RGB"), dtype=np.uint8))

    return _images_to_data_uri_mp4(frames, metadata, fps=fps)
