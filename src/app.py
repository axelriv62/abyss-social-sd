from datetime import datetime, timezone
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
import base64
from io import BytesIO
from PIL import Image
import tempfile
import os
import uuid

from user_consts import STYLES, MOCK_MODE

import os as _os
app = Flask(__name__, template_folder=_os.path.join(_os.path.dirname(__file__), "frontend"))
app.secret_key = 'SECRET_KEY'
CORS(app)
# In-memory storage for generation sessions
sessions_store = {}

# Import backend modules only if not in mock mode
if not MOCK_MODE:
    from backend.ranking.rank_images import get_top_ranked_images, rank_images
    from backend.images.text2img import sd_cpu_txt2img_lora
    from backend.prompt.prompt_engineering import enhance_prompt
    from backend.images import sd_cpu_text2img_interpol, sd_cpu_img2img, sd_cpu_inpainting
    from backend.images.text2img import sd_cpu_txt2img
    from backend.utils.tagger import tag_image
    from backend.images.lora_finetuning import lora_finetuning
    from backend.utils.cache import get_cached_image, get_cached_inpainting, get_cached_interpolation
    from backend.utils.progressbar import set_progress
    from backend.utils.progressbar import get_progress as get_progress_value
else:
    from backend.images.mock_generator import get_placeholder_image, get_placeholder_video

    # Dummy functions to mock the progress tracking
    def set_progress(value):
        pass
    def get_progress_value():
        return 100
    def enhance_prompt(prompt):
        return prompt
    def get_top_ranked_images(top_n=None):
        return []
    def rank_images(images):
        return images if images else []
    def get_cached_image(*args, **kwargs):
        return None
    def get_cached_inpainting(*args, **kwargs):
        return None
    def get_cached_interpolation(*args, **kwargs):
        return None

from init_db import check_if_collection_exists_or_create, db

# ─── GENERATION ENDPOINTS ─────────────────────────────────────────────────────────────

@app.route('/generate/text_to_image', methods=['POST'])
def generate_txt2img():
    """
    Endpoint to generate an image based on a text prompt and an optional style.
    The client sends a text prompt, an optional style, and an optional model choice (default is 'instaflow').

    The server processes the request using a txt2img pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """

    try:
        set_progress(0)
        # Get the prompt, style, and model from the request
        data = request.get_json()
        original_prompt = data.get('prompt')
        style = data.get('style', None)
        model = data.get('model', 'instaflow')

        if not original_prompt:
            return jsonify({"error": "No prompt provided"}), 400
        enhanced_prompt = enhance_prompt(original_prompt)

        # Get the cached image if it exists
        if style:
            enhanced_style = STYLES[style]
        else:
            enhanced_style = style
        cached = get_cached_image(original_prompt, enhanced_style, model, "txt2img")
        if cached:
            set_progress(100)
            return jsonify({"generated_image": cached, "from_cache": True})


        if model == 'perflow':
            image = sd_cpu_txt2img.generate_perflow(enhanced_prompt, original_prompt, style)
        else:
            image = sd_cpu_txt2img.generate_instaflow(enhanced_prompt, original_prompt, style)

        set_progress(100)

        return jsonify({"generated_image": image})
    except Exception as e:
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_txt2img_lora():
    """
    Endpoint to generate an image based on a text prompt using a LoRA model.
    The client sends a text prompt and an optional style.

    The server processes the request using a txt2img pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """

    tmp_path = None

    try:
        set_progress(0)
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

        # Decode base64 and create a temporary file
        safetensors_bytes = base64.b64decode(safetensors_base64)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.safetensors') as tmp:
            tmp.write(safetensors_bytes)
            tmp_path = tmp.name

        # Get the cached image if it exists
        if style:
            enhanced_style = STYLES[style]
        else:
            enhanced_style = style
        cached = get_cached_image(original_prompt, enhanced_style, "lcm", "txt2img-lora")
        if cached:
            set_progress(100)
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

        set_progress(100)

        return jsonify({"generated_image": result})

    except Exception as e:
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500

    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def generate_txt2img_interpolation():
    """
    Endpoint to generate a video by interpolating between two text prompts.
    The client sends a text prompt, an optional style, and an interpolation option.

    The server processes the request using a text-to-image interpolation pipeline and returns the generated video as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated video in base64 format or an error message.
    """

    try:
        set_progress(0)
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

        style_text = STYLES[style] if style else None

        cached_b64 = get_cached_interpolation(
            prompt=raw_prompt,
            style_text=style_text,
            fps=1
        )

        if cached_b64:
            set_progress(100)
            return jsonify({"generated_video": "data:video/mp4;base64," + cached_b64, "from_cache": True})

        video_data_uri = sd_cpu_text2img_interpol.generate_video(
            originalprompt=raw_prompt,
            prompt_a=prompt_a,
            prompt_b=prompt_b,
            style=style,
            interpolation_option=interpolation_option,
            num_frames=2,
            num_inference_steps=2,
            guidance_scale=1.0,
            fps=1
        )

        set_progress(100)

        return jsonify({"generated_video": video_data_uri})

    except Exception as e:
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


@app.route('/generate/image_to_image', methods=['POST'])
def generate_img2img():
    """
    Endpoint to generate an image based on an initial image and a prompt.
    The client sends a base64-encoded image, a text prompt, and an optional style.

    The server processes the request using an img2img pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """

    try:
        set_progress(0)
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

        # Convert base64 to PIL Image
        image_data = base64.b64decode(image_base64)
        init_image = Image.open(BytesIO(image_data))

        # Get the cached image if it exists
        if style:
            enhanced_style = STYLES[style]
        else:
            enhanced_style = style
        cached = get_cached_image(original_prompt, enhanced_style, "lcm", "img2img")
        if cached:
            set_progress(100)
            return jsonify({"generated_image": cached, "from_cache": True})

        # Generate image using the img2img pipeline
        result = sd_cpu_img2img.generate(init_image, enhanced_prompt, original_prompt, style)

        set_progress(100)

        return jsonify({"generated_image": result})

    except Exception as e:
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


@app.route('/generate/inpainting', methods=['POST'])
def generate_inpainting():
    """
    Endpoint to perform inpainting on an image based on a prompt and a mask.
    The client sends a base64-encoded initial image, a base64-encoded mask image, and a text prompt.

    The server processes the request using an inpainting pipeline and returns the generated image as a base64 string.
    Progress is tracked and can be queried by the client.

    :return: JSON response containing the generated image in base64 format or an error message.
    """

    try:
        set_progress(0)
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

        # Convert base64 to PIL Images
        image_data = base64.b64decode(image_base64)
        init_image = Image.open(BytesIO(image_data))

        # Get the cached image if it exists
        if style:
            enhanced_style = STYLES[style]
        else:
            enhanced_style = style
        cached = get_cached_inpainting(
            prompt=original_prompt,
            style_text=enhanced_style,
            model="CIDAS/clipseg-rd64-refined",
            mask_prompt=mask_prompt,
            mask_data_base64=mask_data
        )
        if cached:
            set_progress(100)
            generated_b64, mask_b64 = cached
            return jsonify({"generated_image": generated_b64, "mask_image": mask_b64, "from_cache": True})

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

        set_progress(100)

        return jsonify({"generated_image": result, "mask_image": mask_image})

    except Exception as e:
        return jsonify({"error": f"Error while processing the request: {str(e)}"}), 500


@app.route('/generate/get_progress', methods=['POST', 'OPTIONS'])
def get_progress():
    """
    Endpoint to get the current progress of the image generation process.
    :return: JSON response containing the current progress value (0-100).
    """

    return jsonify({"progress_value": get_progress_value()})


@app.route('/generate/lora_finetuning', methods=['POST'])
def generate_lora_finetuning():
    """Endpoint to perform LoRA fine-tuning based on a text prompt and a set of input images."""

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


# ─── HTML PAGES ───────────────────────────────────────────────────────────────────────

@app.route('/')
@app.route('/post')
def prompt():
    return render_template("create.html")

@app.route('/inpainting')
def inpainting():
    return render_template("inpainting.html")

@app.route('/publish')
def publish_page():
    return render_template("publish.html")

@app.route('/ranking')
def ranking_page():
    return render_template('ranking.html')

@app.route('/avatar')
def avatar_page():
    return render_template('avatar.html')


# ─── API GENERATE ────────────────────────────

@app.route('/api/generate', methods=['POST'])
def api_generate():
    """
    Receives JSON body with generation parameters,
    generates 3 images and returns the best one.

    :return: JSON response containing the best generated image (base64) or an error message.
    """
    try:
        data = request.get_json()
        prompt = data.get('prompt', '')
        style = data.get('style') or None

        if not prompt:
            return jsonify({"error": "Missing prompt"}), 400

        # Validate style if provided
        if style and style not in STYLES:
            style = None

        # MOCK MODE: return placeholder immediately
        if MOCK_MODE:
            session_id = str(uuid.uuid4())
            sessions_store[session_id] = {
                "prompt": prompt,
                "images": [f"/api/image/{session_id}/0"],
                "images_data": [get_placeholder_image()],
            }
            return jsonify({"image": get_placeholder_image()})

        # FULL MODE: proceed with actual generation
        prompt2 = data.get('prompt2', '')
        if prompt2:
            originalprompt = prompt + " || " + prompt2
        else:
            originalprompt = prompt

        prompt2_type = data.get('prompt2_type', 'complementary')
        mode = data.get('mode', 'text')
        lora_weight = float(data.get('lora_weight', 0.75))
        lora_placeholder = data.get('lora_placeholder') or None
        txt2img_pipeline = data.get('txt2img_pipeline', 'instaflow')

        if style:
            enhanced_style = STYLES[style]
        else:
            enhanced_style = style

        # Build the final prompt
        enhanced = enhance_prompt(prompt)
        negative_prompt = None

        if prompt2:
            if prompt2_type == 'negative':
                negative_prompt = prompt2
            else:
                enhanced = enhanced + ", " + prompt2

        # Handle LoRA file (base64 encoded in JSON)
        lora_base64 = data.get('lora_file_base64')
        tmp_lora_path = None
        if lora_base64:
            lora_bytes = base64.b64decode(lora_base64)
            with tempfile.NamedTemporaryFile(delete=False, suffix='.safetensors') as tmp:
                tmp.write(lora_bytes)
                tmp_lora_path = tmp.name

        # Handle reference image (base64 encoded in JSON)
        image_ref = None
        if mode == 'images':
            img_base64 = data.get('image1_base64')
            if img_base64:
                img_bytes = base64.b64decode(img_base64)
                image_ref = Image.open(BytesIO(img_bytes)).convert("RGB")

        # Generate 3 images
        generated_images = []

        if tmp_lora_path:
            # LoRA mode: all 3 images with txt2img_lora
            for _ in range(3):
                cached = get_cached_image(originalprompt, enhanced_style, "lcm", "txt2img-lora")
                if cached:
                    set_progress(100)
                    img_b64 = cached
                else:
                    img_b64 = sd_cpu_txt2img_lora.generate(
                        prompt=enhanced,
                        originalprompt=originalprompt,
                        safetensor=tmp_lora_path,
                        weight=lora_weight,
                        style=style,
                        lora_placeholder=lora_placeholder
                    )
                generated_images.append(img_b64)

        elif prompt2:
            # Second prompt provided: all 3 use interpolation
            if prompt2_type == 'negative':
                prompt_a = enhanced
                prompt_b = enhanced  # same prompt, negative handled separately
            else:
                prompt_a = enhanced
                prompt_b = enhance_prompt(prompt2)

            for _ in range(3):
                cached_b64 = get_cached_interpolation(
                    prompt=originalprompt,
                    style_text=enhanced_style,
                    fps=1
                )

                if cached_b64:
                    set_progress(100)
                    video_b64 = f"data:video/mp4;base64,{cached_b64}"
                else:
                    video_b64 = sd_cpu_text2img_interpol.generate_video(
                        originalprompt=originalprompt,
                        prompt_a=prompt_a,
                        prompt_b=prompt_b,
                        style=style,
                        interpolation_option='single_prompt' if prompt2_type == 'negative' else 'two_prompts',
                        num_frames=2,
                        num_inference_steps=2,
                        guidance_scale=1.0,
                        fps=1
                    )
                generated_images.append(video_b64)

        else:
            # No LoRA, no second prompt: 3x txt2img
            for _ in range(3):
                if image_ref:
                    cached = get_cached_image(originalprompt, enhanced_style, "lcm", "img2img")
                    if cached:
                        set_progress(100)
                        img_b64 = cached
                    else:
                        img_b64 = sd_cpu_img2img.generate(
                            init_image=image_ref,
                            prompt=enhanced,
                            originalprompt=originalprompt,
                            style=style
                        )
                elif txt2img_pipeline == 'perflow':
                    cached = get_cached_image(originalprompt, enhanced_style, "perflow", "txt2img")
                    if cached:
                        set_progress(100)
                        img_b64 = cached
                    else:
                        img_b64 = sd_cpu_txt2img.generate_perflow(
                            prompt=enhanced,
                            originalprompt=originalprompt,
                            style=style
                        )
                else:
                    cached = get_cached_image(originalprompt, enhanced_style, "instaflow", "txt2img")
                    if cached:
                        set_progress(100)
                        img_b64 = cached
                    else:
                        img_b64 = sd_cpu_txt2img.generate_instaflow(
                            prompt=enhanced,
                            originalprompt=originalprompt,
                            style=style
                        )
                generated_images.append(img_b64)

        # Clean up temporary LoRA file
        if tmp_lora_path and os.path.exists(tmp_lora_path):
            os.remove(tmp_lora_path)

        # Ranking — keep only the best one
        ranked = rank_images(generated_images)
        best_b64 = ranked[0]

        # Save session with only the best image
        session_id = str(uuid.uuid4())
        sessions_store[session_id] = {
            "prompt": prompt,
            "images": [f"/api/image/{session_id}/0"],
            "images_data": [best_b64],  # base64 — best of 3
        }

        return jsonify({"image": best_b64})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── API SESSION ────────────────────────────

@app.route('/api/session/<session_id>', methods=['GET'])
def api_session(session_id):
    """
    Returns session data (prompt + image URLs).

    :param session_id: The unique session identifier.
    :return: JSON response containing prompt and image URLs or an error message.
    """
    data = sessions_store.get(session_id)
    if not data:
        return jsonify({"error": "Session introuvable"}), 404
    return jsonify({
        "prompt": data["prompt"],
        "images": data["images"]
    })


# ─── API IMAGE ────────────────────────────────────

@app.route('/api/image/<session_id>/<int:index>', methods=['GET'])
def api_image(session_id, index):
    """
    Returns a generated image or video (base64 → binary).

    :param session_id: The unique session identifier.
    :param index: The index of the image in the session.
    :return: Binary response containing the image or video data.
    """
    from flask import Response
    data = sessions_store.get(session_id)
    if not data or index >= len(data["images_data"]):
        return jsonify({"error": "Image not found"}), 404

    img_b64 = data["images_data"][index]

    # Handle data URI prefix (e.g. "data:video/mp4;base64,..." or "data:image/png;base64,...")
    if img_b64.startswith("data:"):
        header, raw_b64 = img_b64.split(",", 1)
        mime = header.split(";")[0].replace("data:", "")
    else:
        raw_b64 = img_b64
        mime = "image/png"

    img_bytes = base64.b64decode(raw_b64)
    return Response(img_bytes, mimetype=mime)


# ─── API INPAINT ─────────────────────────

@app.route('/api/inpaint', methods=['POST'])
def api_inpaint():
    """
    Receives the image, drawn mask, and modification prompt,
    generates 3 new images and returns a new session_id.

    :return: JSON response containing the new session_id, original image, and mask or an error message.
    """
    try:
        session_id = request.form.get('session_id')
        image_url = request.form.get('image_url', '')
        prompt = request.form.get('prompt', '')
        mask_mode = request.form.get('mask_mode', 'draw')
        mask_text = request.form.get('mask_text', '')
        style = request.form.get('style') or None
        if style and style not in STYLES:
            style = None

        if not prompt:
            return jsonify({"error": "Missing prompt"}), 400

        # Retrieve the source image from the session
        # The URL is in the form /api/image/<session_id>/<index>
        parts = image_url.strip('/').split('/')
        src_session_id = parts[2] if len(parts) >= 4 else session_id
        img_index = int(parts[3]) if len(parts) >= 4 else 0

        src_data = sessions_store.get(src_session_id)
        if not src_data:
            return jsonify({"error": "Source session not found"}), 404

        img_b64 = src_data["images_data"][img_index]
        init_image = Image.open(BytesIO(base64.b64decode(img_b64))).convert("RGB")

        # Retrieve the mask
        mask_file = request.files.get('mask')
        mask_image = None
        if mask_file:
            mask_image = Image.open(mask_file.stream).convert("RGB")

        enhanced_prompt = enhance_prompt(prompt)

        # Get the cached inpainting result if it exists
        if style:
            enhanced_style = STYLES[style]
        else:
            enhanced_style = style

        cached = get_cached_inpainting(
            prompt=prompt,
            style_text=enhanced_style,
            model="CIDAS/clipseg-rd64-refined",
            mask_prompt=mask_text if mask_mode == 'text' else None,
            mask_data_base64=None
        )
        if cached:
            generated_b64, mask_b64 = cached
            new_session_id = str(uuid.uuid4())
            sessions_store[new_session_id] = {
                "prompt": prompt,
                "images": [f"/api/image/{new_session_id}/0"],
                "images_data": [generated_b64],
            }
            return jsonify({
                "session_id": new_session_id,
                "original_b64": img_b64,
                "mask_b64": mask_b64,
            })

        # Inpainting generation — 3 variants
        generated_images = []
        for _ in range(3):
            result_b64, _ = sd_cpu_inpainting.generate(
                init_image=init_image,
                mask=mask_image,
                prompt=enhanced_prompt,
                originalprompt=prompt,
                style=style
            )
            generated_images.append(result_b64)

        # Ranking — keep only the best variant
        ranked = rank_images(generated_images)
        best_b64 = ranked[0]

        # Encode original image and mask for display in the frontend
        orig_buf = BytesIO()
        init_image.save(orig_buf, format="PNG")
        orig_b64 = base64.b64encode(orig_buf.getvalue()).decode()

        mask_b64 = None
        if mask_image:
            mask_buf = BytesIO()
            mask_image.save(mask_buf, format="PNG")
            mask_b64 = base64.b64encode(mask_buf.getvalue()).decode()

        # New session with the best image
        new_session_id = str(uuid.uuid4())
        sessions_store[new_session_id] = {
            "prompt": prompt,
            "images": [f"/api/image/{new_session_id}/0"],
            "images_data": [best_b64],
        }

        return jsonify({
            "session_id": new_session_id,
            "original_b64": orig_b64,
            "mask_b64": mask_b64,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── API PUBLISH ────────────────────────────

@app.route('/api/publish', methods=['POST'])
def api_publish():
    """
    Receives publication data and saves the post to the database.

    :return: JSON response containing success status and post_id or an error message.
    """
    try:
        data = request.get_json()
        session_id = data.get('session_id', '')
        image_url = data.get('image_url', '')
        caption = data.get('caption', '')

        if not session_id or not image_url or not caption:
            return jsonify({"error": "session_id, image_url and caption are required"}), 400

        import user_consts as consts
        post = {
            "session_id": session_id,
            "image_url": image_url,
            "caption": caption,
            "published_at": datetime.now(timezone.utc)
        }
        result = db[consts.MONGO_COLLECTION_POSTS].insert_one(post)
        return jsonify({"success": True, "post_id": str(result.inserted_id)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    check_if_collection_exists_or_create()
    app.run(host='0.0.0.0', port=5005, debug=False)
