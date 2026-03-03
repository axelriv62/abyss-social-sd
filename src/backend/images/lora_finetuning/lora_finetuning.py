import os
import torch
from diffusers import DiffusionPipeline
from io import BytesIO
import base64
import tempfile
import subprocess


def train_lora(images, prompt, output_dir=None, train_steps=50):
    """Trains a LoRA model using the provided images and prompt."""
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="lora_out_")
    os.makedirs(output_dir, exist_ok=True)

    instance_dir = tempfile.mkdtemp(prefix="lora_in_")
    for i, img in enumerate(images):
        img.save(os.path.join(instance_dir, f"{i}.png"))

    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../lora_finetuning/train_dreambooth_lora.py"))
    pretrained_model = "Lykon/dreamshaper-8"

    cmd = [
        "accelerate", "launch", script_path,
        f"--instance_prompt={prompt}",
        f"--pretrained_model_name_or_path", pretrained_model,
        f"--instance_data_dir={instance_dir}",
        f"--output_dir={output_dir}",
        "--resolution=384",
        "--train_batch_size=1",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        "--learning_rate=1e-4",
        "--gradient_accumulation_steps=1",
        f"--max_train_steps={train_steps}"
    ]

    subprocess.run(cmd, check=True)

    return output_dir



def generate(prompt, lora_dir, lora_name="concept", model_name="Lykon/dreamshaper-8", seed=246, steps=50):
    """Generates an image using the specified LoRA model and prompt."""
    pipe = DiffusionPipeline.from_pretrained(model_name).to("cpu")

    lora_path = os.path.join(lora_dir, "pytorch_lora_weights.safetensors")
    pipe.load_lora_weights(lora_path, adapter_name=lora_name)
    pipe.set_adapters(lora_name)

    generator = torch.Generator("cpu").manual_seed(seed)

    image = pipe(prompt, num_inference_steps=steps, generator=generator).images[0]

    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return img_str