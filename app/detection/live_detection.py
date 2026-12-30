"""Détection et analyse d'expression en direct (Gradio 6)."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import gradio as gr
from PIL import Image, ImageDraw, ImageFont

from app.inference.pipeline import analyze_image

STALE_AFTER = 1.5
FR = {"angry": "Colère", "anger": "Colère", "disgust": "Dégoût", "fear": "Peur",
      "happy": "Joie", "happiness": "Joie", "sad": "Tristesse", "sadness": "Tristesse",
      "surprise": "Surprise", "neutral": "Neutre"}
executor = ThreadPoolExecutor(max_workers=1)
sessions = {}


def fr(label):
    return FR.get(label.lower(), label.title())


def infer(image):
    captured = monotonic()
    return analyze_image(image), captured


def annotate(image, faces):
    out = image.copy()
    draw = ImageDraw.Draw(out)
    size = max(16, image.width // 32)
    font = ImageFont.load_default(size=size)
    for face in faces:
        x, y, w, h = map(float, face["box"])
        draw.rectangle((x, y, x + w, y + h), outline="#4fc9b0", width=max(2, image.width // 250))
        label = face.get("label")
        text = f"{fr(label)} {face['confidence']:.0%}" if label else "Cadrage insuffisant"
        top = max(0, y - size - 12)
        right = draw.textbbox((x + 8, top + 4), text, font=font)[2]
        draw.rounded_rectangle((x, top, right + 8, top + size + 10), radius=8, fill="#3f57a8")
        draw.text((x + 8, top + 4), text, font=font, fill="white")
    return out


def process_frame(frame: Image.Image | None, request: gr.Request):
    if frame is None:
        return gr.skip(), gr.skip()
    frame = frame.convert("RGB")
    s = sessions.setdefault(request.session_hash, {"job": None, "faces": [], "at": 0.0})
    s["frame"], s["seen"] = frame, monotonic()

    error = None
    job = s["job"]
    if job is not None and job.done():
        try:
            s["faces"], s["at"] = job.result()
        except Exception as exc:
            s["faces"], error = [], type(exc).__name__
        s["job"] = None
    if s["job"] is None:
        s["job"] = executor.submit(infer, frame.copy())

    fresh = monotonic() - s["at"] < STALE_AFTER
    faces = s["faces"] if fresh else []
    if error:
        status = f"Analyse impossible ({error}). Vérifiez le modèle."
    elif not fresh:
        status = "Analyse en cours…"
    elif not faces:
        status = "Aucun visage détecté. Faites face à la caméra."
    else:
        status = f"{len(faces)} visage(s) détecté(s)."
    return annotate(frame, faces), status


def latest_frame(session_hash, max_age=10):
    """Dernière image reçue du flux, sans annotation."""
    s = sessions.get(session_hash)
    if s and monotonic() - s["seen"] <= max_age:
        return s["frame"]
    return None


def cleanup(request: gr.Request):
    sessions.pop(request.session_hash, None)


def build_live(demo: gr.Blocks):
    with gr.Row(equal_height=True):
        with gr.Column(scale=5, min_width=320):
            live = gr.Image(show_label=False, interactive=False, height=440)
        with gr.Column(scale=2, min_width=240):
            camera = gr.Image(sources=["webcam"], streaming=True, type="pil",
                              label="Caméra : cliquez sur Enregistrer", height=220,
                              webcam_options=gr.WebcamOptions(mirror=False))
            status = gr.Markdown("Démarrez la caméra pour lancer l’analyse.")
    camera.stream(process_frame, inputs=camera, outputs=[live, status],
                  stream_every=0.15, time_limit=300, concurrency_limit=4,
                  show_progress="hidden")
    demo.unload(cleanup)