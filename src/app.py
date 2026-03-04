from flask import Flask, jsonify, request
from flask_cors import CORS
import base64
from io import BytesIO
from PIL import Image
import tempfile
import os

from user_consts import STYLES
from init_db import check_if_collection_exists_or_create
from backend.ranking.rank_images import get_top_ranked_images
from backend.images.text2img import sd_cpu_txt2img_lora
from backend.prompt.prompt_engineering import enhance_prompt
from backend.images import sd_cpu_text2img_interpol, sd_cpu_img2img, sd_cpu_inpainting
from backend.images.text2img import sd_cpu_txt2img
from backend.utils.tagger import tag_image
from backend.images.lora_finetuning import lora_finetuning
from backend.utils.cache import get_cached_image


app = Flask(__name__)
CORS(app)

# Global variable to track progress
progress_state = {"value": 0}


@app.route('/generate/text_to_image', methods=['POST'])
def txt2img():
    """
    Endpoint to generate an image based on a text prompt and an optional style.
    The client sends a text prompt, an optional style, and an optional model choice (default is 'instaflow').

    The server processes the request using a txt2img pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """
    global progress_state

    try:
        progress_state["value"] = 10  # Start at 10%

        # Get the prompt, style, and model from the request
        data = request.get_json()
        original_prompt = data.get('prompt')
        style = data.get('style', None)
        model = data.get('model', 'instaflow')

        if not original_prompt:
            return jsonify({"error": "No prompt provided"}), 400
        enhanced_prompt = enhance_prompt(original_prompt)

        # Get the cached image if it exists
        cached = get_cached_image(original_prompt, style, model, "txt2img")
        if cached:
            progress_state["value"] = 100
            return jsonify({"generated_image": cached, "from_cache": True})

        progress_state["value"] = 50

        if model == 'perflow':
            image = sd_cpu_txt2img.generate_perflow(enhanced_prompt, original_prompt, style)
        else:
            image = sd_cpu_txt2img.generate_instaflow(enhanced_prompt, original_prompt, style)

        progress_state["value"] = 100

        return jsonify({"generated_image": image})
    except Exception as e:
        progress_state["value"] = 0
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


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
        original_prompt = data.get('prompt')
        safetensors_base64 = data.get('safetensors')
        lora_placeholder = data.get('lora_placeholder')
        style = data.get('style')

        if not original_prompt:
            return jsonify({"error": "No prompt provided"}), 400
        enhanced_prompt = enhance_prompt(original_prompt)

        if style and style not in STYLES:
            style = None

        # Décoder le base64 et créer un fichier temporaire
        safetensors_bytes = base64.b64decode(safetensors_base64)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.safetensors') as tmp:
            tmp.write(safetensors_bytes)
            tmp_path = tmp.name

        progress_state["value"] = 30

        # Get the cached image if it exists
        cached = get_cached_image(original_prompt, style, "lcm", "txt2img-lora")
        if cached:
            progress_state["value"] = 100
            return jsonify({"generated_image": cached, "from_cache": True})

        result = sd_cpu_txt2img_lora.generate(
            prompt=enhanced_prompt,
            originalprompt=original_prompt,
            style=style,
            safetensor=tmp_path,
            lora_placeholder=lora_placeholder,
            weight=1.0,
            steps=8
        )

        progress_state["value"] = 100

        return jsonify({"generated_image": result})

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
    """
    Endpoint to generate a video by interpolating between two text prompts.
    The client sends a text prompt, an optional style, and an interpolation option.

    The server processes the request using a text-to-image interpolation pipeline and returns the generated video as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated video in base64 format or an error message.
    """

    global progress_state

    try:
        progress_state["value"] = 10

        data = request.get_json()
        raw_prompt = data.get('prompt')
        style = data.get('style')
        interpolation_option = data.get('interpolation_option', 'single_prompt')

        # Check if the data is present and correct
        if not raw_prompt:
            return jsonify({"error": "No prompt provided"}), 400

        # Prompt separation using '||' as a delimiter for prompt A and prompt B
        parts = [p.strip() for p in raw_prompt.split('||')]
        prompt_a = enhance_prompt(parts[0]) if parts[0] else ''
        prompt_b = enhance_prompt(parts[1]) if len(parts) > 1 and parts[1] else ''

        if style and style not in STYLES:
            style = None

        progress_state["value"] = 40

        video_data_uri = sd_cpu_text2img_interpol.generate_video(
            prompt_a=prompt_a,
            prompt_b=prompt_b,
            originalprompt=raw_prompt,
            style=style,
            interpolation_option=interpolation_option,
            num_frames=2,
            num_inference_steps=2,
            guidance_scale=1.0,
            fps=1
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
        original_prompt = data.get('prompt')
        style = data.get('style')

        # Check if the data is present and correct
        if not image_base64:
            return jsonify({"error": "No image provided"}), 400

        if not original_prompt:
            return jsonify({"error": "No prompt provided"}), 400
        enhanced_prompt = enhance_prompt(original_prompt)

        if style and style not in STYLES:
            style = None

        progress_state["value"] = 30  # 30% after data received

        # Convert base64 to PIL Image
        image_data = base64.b64decode(image_base64)
        init_image = Image.open(BytesIO(image_data))

        progress_state["value"] = 50  # 50% after image loaded

        # Get the cached image if it exists
        cached = get_cached_image(original_prompt, style, "lcm", "img2img")
        if cached:
            progress_state["value"] = 100
            return jsonify({"generated_image": cached, "from_cache": True})

        # Generate image using the img2img pipeline
        result = sd_cpu_img2img.generate(init_image, enhanced_prompt, original_prompt, style)

        progress_state["value"] = 100  # 100% complete

        return jsonify({"generated_image": result})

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
        original_prompt = data.get('prompt')
        style = data.get('style')

        # Check if the required data is present
        if not image_base64:
            return jsonify({"error": "No image provided"}), 400

        if not original_prompt:
            return jsonify({"error": "No prompt provided"}), 400
        enhanced_prompt = enhance_prompt(original_prompt)

        progress_state["value"] = 30  # 30% after data received

        # Convert base64 to PIL Images
        image_data = base64.b64decode(image_base64)
        init_image = Image.open(BytesIO(image_data))

        progress_state["value"] = 50  # 50% after images loaded

        # Get the cached image if it exists
        cached = get_cached_image(original_prompt, style, "CIDAS/clipseg-rd64-refined", "inpainting")
        if cached:
            progress_state["value"] = 100
            return jsonify({"generated_image": cached[0], "from_cache": True})

        # Handle two cases: mask prompt (text) or mask image (drawing)
        if mask_data:
            # Decode mask image from drawing
            mask_image_data = base64.b64decode(mask_data)
            mask_image = Image.open(BytesIO(mask_image_data))
            result, mask_image = sd_cpu_inpainting.generate(init_image, mask_image, enhanced_prompt, original_prompt, style)
        elif mask_prompt:
            # Use text prompt for mask generation
            result, mask_image = sd_cpu_inpainting.generate(init_image, mask_prompt, enhanced_prompt, original_prompt, style)
        else:
            return jsonify({"error": "No mask_prompt or mask_data provided"}), 400

        progress_state["value"] = 100  # 100% complete

        return jsonify({"generated_image": result, "mask_image": mask_image})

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


@app.route('/rank/ranking_images', methods=['POST'])
def get_ranking_images():
    """
    Endpoint to rank images based on their metadata and a given criterion.
    The client can specify the number of top-ranked images to return.

    :param top_n: The number of top-ranked images to return (optional, default is 50).
    :return: JSON response containing the ranked list of images or an error message.
    """
    try:
        data = request.get_json()
        top_n = data.get('top_n')
        ranked_images = get_top_ranked_images(top_n=top_n)
        return jsonify({"ranked_images": ranked_images})

    except Exception as e:
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


if __name__ == '__main__':
    check_if_collection_exists_or_create()
    app.run(debug=True, port=5005)
