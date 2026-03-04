from flask import Flask, jsonify, request
from flask_cors import CORS
import base64
from io import BytesIO
from PIL import Image
import tempfile
import os

from src.backend.images.text2img import sd_cpu_txt2img_lora
from user_consts import STYLES
from backend.prompt.prompt_engineering import enhance_prompt
from backend.images import sd_cpu_text2img_interpol, sd_cpu_img2img, sd_cpu_inpainting
from backend.images.text2img import sd_cpu_txt2img
from backend.utils.tagger import tag_image
from backend.images.lora_finetuning import lora_finetuning


app = Flask(__name__)
CORS(app)

# Global variable to track progress
progress_state = {"value": 0}


@app.route('/generate/text_to_image', methods=['POST'])
def txt2img():
    """
    Endpoint to generate an image based on a text prompt and an optional style.
    """
    global progress_state

    data = request.get_json()
    prompt = data.get('prompt', '')
    prompt = enhance_prompt(prompt)
    style = data.get('style', None)
    model = data.get('model', 'instaflow')

    progress_state["value"] = 50

    if model == 'perflow':
        image = sd_cpu_txt2img.generate_perflow(prompt, style)
    else:
        image = sd_cpu_txt2img.generate_instaflow(prompt, style)

    metadata = {
        "pipeline": "text2img",
        "prompt": prompt,
        "style": style,
        "model": model
    }
    image = tag_image(image, metadata)

    buffered = BytesIO()
    image.save(buffered, format="PNG")
    image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')

    progress_state["value"] = 100

    return jsonify({"generated_image": image_base64})


@app.route('/generate/text_to_image_lora', methods=['POST'])
def txt2img_lora():
    """
    Endpoint to generate an image based on a text prompt using a LoRA model.
    The client sends a text prompt and an optional style.

    The server processes the request using a txt2img pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """

    global progress_state
    tmp_path = None

    try:
        progress_state["value"] = 10

        data = request.get_json()
        prompt = data.get('prompt', '')
        prompt = enhance_prompt(prompt)
        safetensors_base64 = data.get('safetensors')
        lora_placeholder = data.get('lora_placeholder')
        style = data.get('style')

        if not prompt or not safetensors_base64:
            return jsonify({"error": "No prompt or safetensors provided"}), 400

        # Décoder le base64 et créer un fichier temporaire
        safetensors_bytes = base64.b64decode(safetensors_base64)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.safetensors') as tmp:
            tmp.write(safetensors_bytes)
            tmp_path = tmp.name

        if style and style in STYLES:
            prompt = f"{prompt}, {STYLES[style]}"

        progress_state["value"] = 30

        result = sd_cpu_txt2img_lora.generate(
            prompt=prompt,
            safetensor=tmp_path,
            lora_placeholder=lora_placeholder,
            weight=data.get('weight', 1.0),
            steps=data.get('steps', 8)
        )

        progress_state["value"] = 80

        metadata = {
            "pipeline": "text2img-lora",
            "prompt": prompt,
            "style": style,
        }
        result = tag_image(result, metadata)

        buffered = BytesIO()
        result.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        progress_state["value"] = 100

        return jsonify({"generated_image": img_base64})

    except Exception as e:
        progress_state["value"] = 0
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def txt2img_interpolation():
    global progress_state

    try:
        progress_state["value"] = 10

        data = request.get_json()
        raw_prompt = data.get('prompt', '')
        style = data.get('style')
        interpolation_option = data.get('interpolation_option', 'single_prompt')

        if not raw_prompt:
            return jsonify({"error": "Prompt is required"}), 400

        # Séparer les deux parties avant tout enrichissement
        parts = [p.strip() for p in raw_prompt.split('||')]
        prompt_a = enhance_prompt(parts[0]) if parts[0] else ''
        prompt_b = enhance_prompt(parts[1]) if len(parts) > 1 and parts[1] else ''

        # Appliquer le style uniquement sur le prompt principal
        style_suffix = f", {STYLES[style]}" if style and style in STYLES else ''
        if prompt_a:
            prompt_a += style_suffix

        progress_state["value"] = 40

        video_data_uri = sd_cpu_text2img_interpol.generate_video(
            prompt_a=prompt_a,
            prompt_b=prompt_b,
            interpolation_option=interpolation_option,
            num_frames=10,
            num_inference_steps=4,
            guidance_scale=1.0,
            fps=6
        )

        progress_state["value"] = 100
        return jsonify({"generated_video": video_data_uri})

    except Exception as e:
        progress_state["value"] = 0
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


@app.route('/generate/image_to_image', methods=['POST'])
def img2img():
    """
    Endpoint to generate an image based on an initial image and a prompt.
    The client sends a base64-encoded image, a text prompt, and an optional style.

    The server processes the request using an img2img pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """

    global progress_state

    try:
        progress_state["value"] = 10  # Start at 10%

        # Get the base64 image, prompt, and style from the request
        data = request.get_json()
        image_base64 = data.get('image_base64')
        prompt = data.get('prompt', '')
        prompt = enhance_prompt(prompt)
        style = data.get('style')

        if not image_base64:
            return jsonify({"error": "No image provided"}), 400

        # Append style description to prompt if style is provided
        if style and style in STYLES:
            prompt = f"{prompt}, {STYLES[style]}"

        progress_state["value"] = 30  # 30% after data received

        # Convert base64 to PIL Image
        image_data = base64.b64decode(image_base64)
        init_image = Image.open(BytesIO(image_data))

        progress_state["value"] = 50  # 50% after image loaded

        # Generate image using the img2img pipeline
        result = sd_cpu_img2img.generate(init_image, prompt)

        progress_state["value"] = 80  # 80% after generation

        metadata = {
            "pipeline": "img2img",
            "prompt": prompt,
            "style": style,
        }
        result = tag_image(result, metadata)

        # Convert result to base64
        buffered = BytesIO()
        result.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        progress_state["value"] = 100  # 100% complete

        return jsonify({"generated_image": img_base64})

    except Exception as e:
        progress_state["value"] = 0
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


@app.route('/generate/inpainting', methods=['POST'])
def inpainting():
    """
    Endpoint to perform inpainting on an image based on a prompt and a mask.
    The client sends a base64-encoded initial image, a base64-encoded mask image, and a text prompt.

    The server processes the request using an inpainting pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """

    global progress_state

    try:
        progress_state["value"] = 10  # Start at 10%

        # Get the base64 images and prompt from the request
        data = request.get_json()
        image_base64 = data.get('image_base64')
        mask_prompt = data.get('mask_prompt')
        mask_data = data.get('mask_data')
        prompt = data.get('prompt', '')
        prompt = enhance_prompt(prompt)
        style = data.get('style')

        if not image_base64:
            return jsonify({"error": "Image is required"}), 400

        # Append style to prompt
        if style and style in STYLES:
            prompt = f"{prompt}, {STYLES[style]}"

        progress_state["value"] = 30  # 30% after data received

        # Convert base64 to PIL Images
        image_data = base64.b64decode(image_base64)
        init_image = Image.open(BytesIO(image_data))

        progress_state["value"] = 50  # 50% after images loaded

        # Handle two cases: mask prompt (text) or mask image (drawing)
        if mask_data:
            # Decode mask image from drawing
            mask_image_data = base64.b64decode(mask_data)
            mask_image = Image.open(BytesIO(mask_image_data))
            result, mask_image = sd_cpu_inpainting.generate(init_image, mask_image, prompt)
        elif mask_prompt:
            # Use text prompt for mask generation
            result, mask_image = sd_cpu_inpainting.generate(init_image, mask_prompt, prompt)
        else:
            return jsonify({"error": "Either mask_prompt or mask_data is required"}), 400

        progress_state["value"] = 80  # 80% after generation

        metadata = {
            "pipeline": "inpainting",
            "prompt": prompt,
            "style": style,
        }
        if mask_prompt: metadata["mask_prompt"] = mask_prompt
        result = tag_image(result, metadata)

        # Convert result to base64
        buffered = BytesIO()
        result.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()

        # Convert mask to base64
        mask_buffered = BytesIO()
        mask_image.save(mask_buffered, format="PNG")
        mask_base64 = base64.b64encode(mask_buffered.getvalue()).decode()

        progress_state["value"] = 100  # 100% complete

        return jsonify({"generated_image": img_base64, "mask_image": mask_base64})

    except Exception as e:
        progress_state["value"] = 0
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


@app.route('/generate/get_progress', methods=['POST', 'OPTIONS'])
def get_progress():
    """
    Endpoint to get the current progress of the image generation process.
    :return: JSON response containing the current progress value (0-100).
    """
    global progress_state
    return jsonify({"progress_value": progress_state["value"]})

@app.route('/generate/lora_finetuning', methods=['POST'])
def generate_lora_finetuning():
    """Endpoint to perform LoRA fine-tuning based on a text prompt and a set of input images."""
    global progress_state

    # Get the data from the request
    data = request.get_json()
    prompt = data.get('prompt')
    nb_input_images = data.get('nb_input_images', 0)

    # Get and decode the images
    images = []
    for i in range(nb_input_images):
        image_key = f'image{i}_base64'
        image_base64 = data.get(image_key)

        # Convert base64 to PIL Image
        image_data = base64.b64decode(image_base64)
        image = Image.open(BytesIO(image_data)).convert("RGB")
        images.append(image)

    output_path = "./backend/images/lora_finetuning/lora_models"
    lora_dir = lora_finetuning.train_lora(images, prompt, output_dir=output_path)

    img_base64 = lora_finetuning.generate(f"A photo of {prompt} swimming in a pool", lora_dir)

    return jsonify({
        "generated_image": img_base64
    })

if __name__ == '__main__':
    # Lancement de l'application.
    app.run(debug=True, port=5005)
