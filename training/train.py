"""Train SmallFERNet on the FER2013 training split."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from app.core.small_fer_net import LABELS, SmallFERNet
from training.data import train_validation
from training.engine import run_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/fer2013")
    parser.add_argument("--output", default="models/fer_cnn.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlflow", action="store_true", help="Enregistrer une expérience MLflow")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.validation_fraction < 1:
        parser.error("epochs et batch-size doivent être positifs, validation-fraction entre 0 et 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, validation = train_validation(args.data, args.validation_fraction, args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(validation, batch_size=args.batch_size)
    model = SmallFERNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    mlflow = None
    if args.mlflow:
        try:
            import mlflow
        except ImportError as exc:
            raise SystemExit("Installe requirements-mlops.txt pour utiliser MLflow.") from exc
        mlflow.set_experiment("FaceEmotion-SmallFERNet")
    history = []
    best_f1 = -1.0
    with mlflow.start_run() if mlflow else nullcontext():
        if mlflow:
            mlflow.log_params({**vars(args), "device": str(device)})
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(model, train_loader, device, optimizer)
            val_metrics = run_epoch(model, val_loader, device)
            row = {"epoch": epoch, **{
                f"{split}_{key}": metrics[key]
                for split, metrics in (("train", train_metrics), ("val", val_metrics))
                for key in ("loss", "accuracy", "precision_macro", "recall_macro", "f1_macro")
            }}
            history.append(row)
            print(json.dumps(row), flush=True)
            if mlflow:
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            if val_metrics["f1_macro"] > best_f1:
                best_f1 = val_metrics["f1_macro"]
                temporary = output.with_suffix(output.suffix + ".tmp")
                torch.save({
                    "model_state_dict": model.state_dict(), "labels": list(LABELS),
                    "epoch": epoch, "val_f1_macro": best_f1,
                }, temporary)
                temporary.replace(output)
        history_path = output.with_suffix(".history.json")
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if mlflow:
            mlflow.log_artifact(str(output))
            mlflow.log_artifact(str(history_path))
    print(f"Meilleur modèle enregistré dans {output} (F1 validation {best_f1:.4f})")


if __name__ == "__main__":
    main()
