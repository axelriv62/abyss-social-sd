import os
from tqdm import tqdm
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF
import torch
import clip
from src.backend.ranking.simulacra_fit_linear_model import AestheticMeanPredictionLinearModel

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

clip_model_name = 'ViT-B/16'
clip_model = clip.load(clip_model_name, jit=False, device=device)[0]
clip_model.eval().requires_grad_(False)

normalize = transforms.Normalize(
    mean=[0.48145466, 0.4578275, 0.40821073],
    std=[0.26862954, 0.26130258, 0.27577711]
)

_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.join(_DIR, "models", "sac_public_2022_06_29_vit_b_16_linear.pth")

model = AestheticMeanPredictionLinearModel(512)
model.load_state_dict(
    torch.load(_MODEL_PATH, map_location=device)
)
model = model.to(device)


def get_filepaths(parentpath, filepaths):
    paths = []
    for path in filepaths:
        try:
            new_parent = os.path.join(parentpath, path)
            paths += get_filepaths(new_parent, os.listdir(new_parent))
        except NotADirectoryError:
            paths.append(os.path.join(parentpath, path))
    return paths


def rank_images(directory: str, top_n: int = 50) -> list[tuple[float, str, Image.Image]]:
    """
    Classe les images d'un répertoire par score esthétique.

    :param directory: Chemin du répertoire contenant les images.
    :param top_n: Nombre d'images à retourner.
    :return: Liste de tuples (score, path, image_PIL) triée du meilleur au moins bon.
    """
    filepaths = get_filepaths(directory, os.listdir(directory))
    scores = []

    for path in tqdm(filepaths):
        if path[-4:] not in (".png", ".jpg"):
            continue

        img = Image.open(path).convert('RGB')
        img_tensor = TF.resize(img, 224, transforms.InterpolationMode.LANCZOS)
        img_tensor = TF.center_crop(img_tensor, (224, 224))
        img_tensor = TF.to_tensor(img_tensor).to(device)
        img_tensor = normalize(img_tensor)

        clip_image_embed = F.normalize(
            clip_model.encode_image(img_tensor[None, ...]).float(),
            dim=-1
        )
        score = model(clip_image_embed).item()

        if len(scores) < top_n:
            scores.append((score, path, img))
            scores.sort(key=lambda x: x[0])
        elif scores[0][0] < score:
            scores.append((score, path, img))
            scores.sort(key=lambda x: x[0])
            scores = scores[1:]

    return list(reversed(scores))
