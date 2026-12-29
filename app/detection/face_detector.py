from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image


MIN_FACE_SIDE = 48


@dataclass(frozen=True)
class FaceRegion:
    box: tuple[int, int, int, int]
    visible: bool
    issues: tuple[str, ...]


@lru_cache(maxsize=1)
def _face_cascade() -> cv2.CascadeClassifier:
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise RuntimeError("Le classificateur OpenCV de visages est indisponible.")
    return cascade


def detect_faces(image: Image.Image) -> list[FaceRegion]:
    """Detect frontal face regions and flag crops too small or cut by image edges."""
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    detections = _face_cascade().detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(32, 32),
    )

    faces = []
    for x, y, box_width, box_height in detections:
        x, y, box_width, box_height = map(int, (x, y, box_width, box_height))
        issues = []
        if box_width < MIN_FACE_SIDE or box_height < MIN_FACE_SIDE:
            issues.append("visage trop petit pour une analyse fiable")
        if x <= 0 or y <= 0 or x + box_width >= width or y + box_height >= height:
            issues.append("visage coupé par le bord de l’image")
        faces.append(
            FaceRegion(
                box=(x, y, box_width, box_height),
                visible=not issues,
                issues=tuple(issues),
            )
        )
    return faces
