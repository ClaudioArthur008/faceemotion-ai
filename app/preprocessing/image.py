import base64
import io

from PIL import Image

from app.detection.face_detector import FaceRegion, _build_region, detect_faces


def _overlap(a: tuple, b: tuple) -> float:
    """Part de la plus petite boîte couverte par l'autre (0 à 1)."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / min(a[2] * a[3], b[2] * b[3])


def detect_faces_wide(image: Image.Image) -> list[FaceRegion]:
    """Détecte sur l'image entière, puis sur des zones qui se chevauchent."""
    width, height = image.size
    faces = list(detect_faces(image))
    for n in (2, 3):
        step_x, step_y = width // (n + 1), height // (n + 1)
        for row in range(n):
            for col in range(n):
                left, top = col * step_x, row * step_y
                right = width if col == n - 1 else left + 2 * step_x
                bottom = height if row == n - 1 else top + 2 * step_y
                for region in detect_faces(image.crop((left, top, right, bottom))):
                    x, y, w, h = region.box
                    # ignore les visages coupés par le découpage lui-même
                    if ((x <= 0 < left) or (y <= 0 < top)
                            or (x + w >= right - left and right < width)
                            or (y + h >= bottom - top and bottom < height)):
                        continue
                    box = (x + left, y + top, w, h)
                    if all(_overlap(box, face.box) < 0.4 for face in faces):
                        faces.append(
                            _build_region(*box, width, height, region.confidence)
                        )
    return faces


def crop_portrait(image: Image.Image, box: tuple) -> Image.Image:
    """Cadrage tête et épaules autour d'un visage."""
    x, y, w, h = box
    return image.crop((
        max(0, x - w // 2),
        max(0, y - h // 2),
        min(image.width, x + w + w // 2),
        min(image.height, y + h + h),
    ))


def to_base64_jpeg(image: Image.Image, max_side: int = 384) -> str:
    preview = image.convert("RGB")
    preview.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")