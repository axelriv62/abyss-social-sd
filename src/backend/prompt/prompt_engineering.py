from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MAX_PROMPT_LENGTH = 350

# Single load at startup (avoids reloading on each call)
_tokenizer = None
_model = None

def _load_model():
    """
    Load the Promptist tokenizer and model once for reuse.
    Stores loaded models in global variables to avoid redundant loading.
    """
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokenizer.from_pretrained("microsoft/Promptist")
        _model = AutoModelForCausalLM.from_pretrained("microsoft/Promptist")
        _model.eval()


def enhance_prompt(prompt: str) -> str:
    """
    Enhances a prompt using microsoft/Promptist.
    The maximum prompt length is 350 characters.

    :param prompt: The initial prompt
    :return: The prompt enhanced by the AI
    """
    _load_model()

    input_ids = _tokenizer(
        prompt.strip(),
        return_tensors="pt"
    ).input_ids

    with torch.no_grad():
        output = _model.generate(
            input_ids,
            max_new_tokens=75,
            num_beams=8,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    enhanced = _tokenizer.decode(output[0], skip_special_tokens=True).strip()

    if len(enhanced) > MAX_PROMPT_LENGTH:
        enhanced = enhanced[:MAX_PROMPT_LENGTH].rsplit(' ', 1)[0]

    return enhanced
