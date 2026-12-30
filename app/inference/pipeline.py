"""Chaîne d'analyse : image -> visages -> émotions."""
from PIL import Image

try:
    import spaces
except ImportError:  # local installs without the Spaces runtime
    spaces = None

from app.detection.face_detector import detect_faces
from app.inference.predictor import predict
from app.preprocessing.image import crop_portrait, detect_faces_wide, to_base64_jpeg


def _analyze_image(image: Image.Image, crop: bool = False) -> list[dict]:
    """Detect faces and classify only regions that pass the visibility checks."""
    faces = []
    for region in detect_faces_wide(image) if crop else detect_faces(image):
        item = {
            "box": list(region.box),
            "visible": region.visible,
            "reliable": region.visible,
            "detection_confidence": region.confidence,
            "issues": list(region.issues),
            "label": None,
            "confidence": None,
            "scores": {},
        }
        if crop:
            item["face_image"] = to_base64_jpeg(crop_portrait(image, region.box))
        if region.visible:
            raw = predict(region.crop_pil(image))
            scores = {label.lower(): score for label, score in raw.items()}
            label = max(scores, key=scores.__getitem__)
            item.update(label=label, confidence=scores[label], scores=scores)
        faces.append(item)
    return faces


analyze_image = spaces.GPU(_analyze_image) if spaces is not None else _analyze_image
