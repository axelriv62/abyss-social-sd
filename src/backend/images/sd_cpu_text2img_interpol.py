import base64
import os
import tempfile

import numpy as np
import torch
from moviepy.editor import ImageSequenceClip

from fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.backend.utils.tagger import tag_image


# ── Helpers ──────────────────────────────────────────────────────────────────

def _slerp(v0: torch.Tensor, v1: torch.Tensor, alpha: float) -> torch.Tensor:
    """Interpolation sphérique (slerp) entre deux tenseurs."""
    v0 = v0.float()
    v1 = v1.float()
    # Normaliser pour travailler sur l'hypersphère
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
    """Retourne les embeddings CLIP d'un prompt (1, seq_len, hidden)."""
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
    """Génère un tenseur de bruit latent reproductible à partir d'un seed."""
    generator = torch.Generator().manual_seed(seed)
    channels = pipe.unet.config.in_channels
    h = height // pipe.vae_scale_factor
    w = width  // pipe.vae_scale_factor
    return torch.randn((1, channels, h, w), generator=generator)


def _images_to_data_uri_mp4(frames_rgb, fps: int = 8) -> str:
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


# ── Génération ────────────────────────────────────────────────────────────────

def generate_video(prompt_a: str, prompt_b: str = "",
                   interpolation_option: str = "single_prompt",
                   num_frames: int = 12, num_inference_steps: int = 4,
                   guidance_scale: float = 1.0, fps: int = 8,
                   height: int = 512, width: int = 512) -> str:
    """
    Génère une vidéo d'interpolation selon la stratégie choisie.

    - single_prompt : N images du même prompt, seed fixe (animation subtile)
    - pos_neg       : prompt_a = positif, prompt_b = négatif (negative_prompt)
    - double_prompt : transition SLERP coordonnée embeddings CLIP + bruit latent
                      → frame 0 = prompt_a pur, frame N-1 = prompt_b pur
    """
    pipe = get_lcm_model_pipeline()
    frames = []

    # ── Pré-calcul pour double_prompt ─────────────────────────────────────────
    if interpolation_option == "double_prompt" and prompt_b:
        emb_a      = _encode_prompt(pipe, prompt_a)   # (1, 77, 768)
        emb_b      = _encode_prompt(pipe, prompt_b)
        emb_uncond = _encode_prompt(pipe, "")

        # Deux bruits latents fixes : l'un pour le début, l'autre pour la fin
        lat_a = _make_latent(pipe, seed=42,   height=height, width=width)
        lat_b = _make_latent(pipe, seed=1337, height=height, width=width)

    for i in range(num_frames):
        alpha = i / (num_frames - 1) if num_frames > 1 else 0.0

        # ── single_prompt ─────────────────────────────────────────────────────
        if interpolation_option == "single_prompt":
            gen = torch.Generator().manual_seed(42 + i)
            out = pipe(
                prompt=prompt_a,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=gen,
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
            ).images[0]

        # ── double_prompt : SLERP embeddings + SLERP latent ───────────────────
        elif interpolation_option == "double_prompt":
            if prompt_b:
                # 1. Interpoler les embeddings texte
                interp_emb = _slerp(emb_a, emb_b, alpha)          # (1, 77, 768)

                # 2. Interpoler le bruit latent de départ (même alpha)
                #    → garantit la continuité visuelle entre les frames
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
                ).images[0]
            else:
                out = pipe(
                    prompt=prompt_a,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                ).images[0]

        else:
            out = pipe(
                prompt=prompt_a,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            ).images[0]

        metadata = {
            "pipeline": "text2img-interpolation",
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
            "interpolation_option": interpolation_option,
            "alpha": round(alpha, 3),
        }
        out = tag_image(out, metadata)

        frames.append(np.array(out.convert("RGB"), dtype=np.uint8))

    return _images_to_data_uri_mp4(frames, fps=fps)