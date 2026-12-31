# Les émotions sont évaluées sur le jeu de données FER2013. Le modèle peut être soit un CNN entraîné avec `train.py`, soit un ViT pré-entraîné sur ImageNet et adapté à FER2013.
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from app.core.config import MODEL_ID
from app.core.small_fer_net import LABELS, load_cnn
from evaluation.metrics import classification_metrics
from training.data import split_dataset
from training.engine import run_epoch


def evaluate_vit(root, model_id, batch_size, device):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    dataset = ImageFolder(Path(root) / "test")
    if set(dataset.classes) != set(LABELS):
        raise ValueError(f"Classes FER2013 inattendues : {dataset.classes}")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id).to(device).eval()
    aliases = {"anger": "angry", "happiness": "happy", "sadness": "sad", "neutrality": "neutral"}
    model_labels = []
    for index in range(model.config.num_labels):
        label = str(model.config.id2label.get(index, "")).strip().lower()
        model_labels.append(aliases.get(label, label))
    if set(model_labels) != set(LABELS) or len(model_labels) != len(LABELS):
        raise ValueError(f"Classes du ViT non reconnues : {model_labels}")
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=lambda batch: list(zip(*batch)))
    targets, predictions = [], []
    with torch.inference_mode():
        for images, labels in loader:
            inputs = processor(images=list(images), return_tensors="pt").to(device)
            indices = model(**inputs).logits.argmax(dim=1).cpu().tolist()
            targets.extend(LABELS.index(dataset.classes[index]) for index in labels)
            predictions.extend(LABELS.index(model_labels[index]) for index in indices)
    return classification_metrics(targets, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/fer2013")
    parser.add_argument("--model", choices=("cnn", "vit"), default="cnn")
    parser.add_argument("--checkpoint", default="models/fer_cnn.pth")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size doit être positif")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model == "vit":
        metrics = evaluate_vit(args.data, args.model_id, args.batch_size, device)
        model_reference = args.model_id
    else:
        dataset, _ = split_dataset(args.data, "test")
        model = load_cnn(args.checkpoint, device)
        metrics = run_epoch(model, DataLoader(dataset, batch_size=args.batch_size), device)
        model_reference = args.checkpoint
    report = {"model": model_reference, "split": "test", "metrics": metrics}
    output = Path(args.output or f"reports/{args.model}-test.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Rapport enregistré dans {output}")
    print(json.dumps({k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}, indent=2))


if __name__ == "__main__":
    main()
