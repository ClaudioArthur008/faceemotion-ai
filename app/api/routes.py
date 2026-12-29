from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.inference.predictor import predict

app = FastAPI(title="FaceEmotion AI", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_emotion(file: UploadFile = File(...)):
    try:
        image = Image.open(file.file)
        scores = predict(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Image illisible ou invalide.") from exc

    label = max(scores, key=scores.get)
    return {"predicted_label": label, "scores": scores}
