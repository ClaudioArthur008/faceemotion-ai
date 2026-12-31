from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.inference.pipeline import analyze_image
from app.core.monitoring import snapshot

MAX_FILES = 10
MAX_BYTES = 10 * 1024 * 1024  # 10 Mo par image

app = FastAPI(title="FaceEmotion AI", version="0.1.0")


def read_image(file: UploadFile) -> Image.Image:
    if file.size and file.size > MAX_BYTES:
        raise ValueError("Image trop lourde (10 Mo maximum).")
    try:
        return ImageOps.exif_transpose(Image.open(file.file)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("Image illisible ou invalide.") from exc


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return snapshot()


@app.post("/predict")
def predict_one(file: UploadFile = File(...), crop: bool = False):
    try:
        image = read_image(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"faces": analyze_image(image, crop)}


@app.post("/predict/batch")
def predict_batch(files: list[UploadFile] = File(...), crop: bool = False):
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"{MAX_FILES} images maximum.")
    results = []
    for file in files:
        try:
            faces = analyze_image(read_image(file), crop)
            results.append({"filename": file.filename, "faces": faces, "error": None})
        except ValueError as exc:  # une image invalide ne bloque pas les autres
            results.append({"filename": file.filename, "faces": [], "error": str(exc)})
    return {"results": results}
