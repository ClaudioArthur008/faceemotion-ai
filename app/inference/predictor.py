from functools import lru_cache
from typing import cast

import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    BaseImageProcessor,
)

from app.core.config import MODEL_ID


@lru_cache(maxsize=1)
def load_model():
    """Chargement du modèle et du processeur d'images à partir de Hugging Face."""
    processor = cast(BaseImageProcessor, AutoImageProcessor.from_pretrained(MODEL_ID))
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return processor, model, device


# ZeroGPU expects CUDA-capable models to be placed once during process startup.
load_model()


def predict(image: Image.Image) -> dict[str, float]:
    """Prédiction de la classe d'une image donnée en utilisant le modèle pré-entraîné."""
    processor, model, device = load_model()
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        probabilities = torch.softmax(logits, dim=-1).cpu().tolist()

    labels = model.config.id2label
    return {
        str(labels.get(index, labels.get(str(index), index))): float(score)
        for index, score in enumerate(probabilities)
    }
