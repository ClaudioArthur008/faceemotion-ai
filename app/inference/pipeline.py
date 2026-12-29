from PIL import Image

from app.detection.face_detector import detect_faces
from app.inference.predictor import predict


def analyze_image(image: Image.Image) -> list[dict]:
    """Detect faces and classify the expression of every sufficiently visible face."""
    results = []
    for face in detect_faces(image):
        x, y, width, height = face.box
        item = {
            "box": [x, y, width, height],
            "visible": face.visible,
            "issues": list(face.issues),
            "label": None,
            "confidence": None,
            "scores": {},
        }
        if face.visible:
            scores = predict(image.crop((x, y, x + width, y + height)))
            label = max(scores, key=scores.get)
            item.update(label=label, confidence=scores[label], scores=scores)
        results.append(item)
    return results
