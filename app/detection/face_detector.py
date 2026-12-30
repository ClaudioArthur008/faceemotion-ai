from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import cv2.data
import numpy as np
from PIL import Image

# Avoid OpenCV's optional OpenCL shutdown error on some Windows installations.
cv2.ocl.setUseOpenCL(False)

MIN_FACE_SIDE = 48
DNN_CONF_THRESHOLD = 0.6

BASE_DIR = Path(__file__).resolve().parent
PROTOTXT_PATH = BASE_DIR / "models" / "deploy.prototxt"
CAFFEMODEL_PATH = BASE_DIR / "models" / "res10_300x300_ssd_iter_140000.caffemodel"


@dataclass(frozen=True)
class FaceRegion:
    box: tuple[int, int, int, int]  # (x, y, width, height)
    visible: bool
    issues: tuple[str, ...]
    confidence: float = 1.0

    def crop_pil(self, image: Image.Image, padding: float = 0.15) -> Image.Image:
        rgb = image.convert("RGB")
        img_w, img_h = rgb.size
        x, y, w, h = self.box
        pad_x = int(w * padding)
        pad_y = int(h * padding)
        return rgb.crop((
            max(0, x - pad_x),
            max(0, y - pad_y),
            min(img_w, x + w + pad_x),
            min(img_h, y + h + pad_y),
        ))


@lru_cache(maxsize=1)
def _dnn_detector():
    if PROTOTXT_PATH.exists() and CAFFEMODEL_PATH.exists():
        net = cv2.dnn.readNetFromCaffe(str(PROTOTXT_PATH), str(CAFFEMODEL_PATH))
        if not net.empty():
            return net
    return None


@lru_cache(maxsize=1)
def _haar_cascade() -> cv2.CascadeClassifier:
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise RuntimeError("Le classificateur OpenCV de visages est indisponible.")
    return cascade


def _build_region(
    x: int, y: int, w: int, h: int, img_w: int, img_h: int, confidence: float
) -> FaceRegion:
    issues: list[str] = []
    if w < MIN_FACE_SIDE or h < MIN_FACE_SIDE:
        issues.append("visage trop petit pour une analyse fiable")
    if x <= 0 or y <= 0 or x + w >= img_w or y + h >= img_h:
        issues.append("visage coupé par le bord de l’image")
    return FaceRegion(
        box=(x, y, w, h),
        visible=not issues,
        issues=tuple(issues),
        confidence=confidence,
    )


def detect_faces(image: Image.Image) -> list[FaceRegion]:
    """Détecte les visages via OpenCV DNN (fallback Haar) et signale les cadrages limites."""
    rgb = np.asarray(image.convert("RGB"))
    img_h, img_w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    net = _dnn_detector()
    faces: list[FaceRegion] = []

    if net is not None:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(bgr, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
        )
        net.setInput(blob)
        detections = net.forward()

        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < DNN_CONF_THRESHOLD:
                continue

            x0 = max(0, int(detections[0, 0, i, 3] * img_w))
            y0 = max(0, int(detections[0, 0, i, 4] * img_h))
            x1 = min(img_w, int(detections[0, 0, i, 5] * img_w))
            y1 = min(img_h, int(detections[0, 0, i, 6] * img_h))
            w, h = x1 - x0, y1 - y0
            if w <= 0 or h <= 0:
                continue

            faces.append(_build_region(x0, y0, w, h, img_w, img_h, confidence))
        return faces

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    detections = _haar_cascade().detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(MIN_FACE_SIDE, MIN_FACE_SIDE),
    )
    for x, y, w, h in detections:
        faces.append(
            _build_region(int(x), int(y), int(w), int(h), img_w, img_h, confidence=1.0)
        )
    return faces
