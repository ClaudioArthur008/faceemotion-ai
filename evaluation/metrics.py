# Fichier d'évaluation pour SmallFERNet sur le jeu de données FER2013.
from typing import cast

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from app.core.small_fer_net import LABELS


def classification_metrics(targets, predictions):
    indices = list(range(len(LABELS)))
    report = cast(dict, classification_report(
        targets, predictions, labels=indices, target_names=list(LABELS),
        output_dict=True, zero_division=0,
    ))
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(targets, predictions, labels=indices).tolist(),
        "labels": list(LABELS),
        "samples": len(targets),
    }
