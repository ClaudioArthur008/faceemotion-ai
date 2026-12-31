"""Process local aggregates. Never retain images or individual predictions."""

from collections import Counter
from threading import Lock

_lock = Lock()
_counts = Counter()
_labels = Counter()
_seconds = 0.0


def record_analysis(seconds: float, faces=None, failed: bool = False):
    global _seconds
    with _lock:
        _counts["analyses"] += 1
        _counts["errors"] += int(failed)
        _seconds += seconds
        if faces is not None:
            _counts["faces"] += len(faces)
            for face in faces:
                if face.get("label"):
                    _labels[face["label"]] += 1
                elif not face.get("visible", True):
                    _counts["unusable_faces"] += 1


def snapshot():
    with _lock:
        analyses = _counts["analyses"]
        return {
            "analyses": analyses, "errors": _counts["errors"],
            "faces": _counts["faces"], "unusable_faces": _counts["unusable_faces"],
            "mean_analysis_seconds": _seconds / analyses if analyses else 0.0,
            "predicted_labels": dict(_labels),
        }
