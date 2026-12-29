from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.inference.pipeline import analyze_image

MAX_FILES = 10
MAX_BYTES = 10 * 1024 * 1024  # 10 Mo par image

app = FastAPI(title="FaceEmotion AI", version="0.1.0")


def read_image(file: UploadFile) -> Image.Image:
    contents = file.file.read(MAX_BYTES + 1)
    if len(contents) > MAX_BYTES:
        raise ValueError("Image trop lourde (10 Mo maximum par image).")
    try:
        with Image.open(BytesIO(contents)) as uploaded_image:
            image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
            image.load()
            return image
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("Fichier illisible ou invalide : une image est attendue.") from exc


def image_result(image: Image.Image) -> dict:
    faces = analyze_image(image)
    message = None if faces else "Aucun visage détecté dans cette image."
    if faces and not any(face["visible"] for face in faces):
        message = "Visage détecté, mais il est trop petit ou coupé. Envoyez une image où le visage est mieux cadré."
    return {"faces": faces, "message": message}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_one(file: UploadFile = File(...)):
    try:
        image = read_image(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return image_result(image)


@app.post("/predict/batch")
def predict_batch(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Envoyez au moins une image.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"{MAX_FILES} images maximum.")

    results = []
    for file in files:
        try:
            result = image_result(read_image(file))
            results.append({"filename": file.filename, **result, "error": None})
        except ValueError as exc:  # une image invalide ne bloque pas les autres
            results.append(
                {"filename": file.filename, "faces": [], "message": None, "error": str(exc)}
            )
    return {"results": results}
