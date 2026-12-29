from functools import lru_cache

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from app.core.config import MODEL_ID


@lru_cache(maxsize=1)
def load_model():
    """Load the configured Hugging Face image classifier once per process."""
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return processor, model, device


def predict(image: Image.Image) -> dict[str, float]:
    """Return the model's confidence for each expression label."""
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
