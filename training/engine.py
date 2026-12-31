# Fichier de formation pour SmallFERNet sur le jeu de données FER2013.
import torch

from evaluation.metrics import classification_metrics


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())
    if not targets:
        raise ValueError("Le jeu de données est vide.")
    metrics = classification_metrics(targets, predictions)
    metrics["loss"] = total_loss / len(targets)
    return metrics
