from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps, UnidentifiedImageError

from app.inference.pipeline import analyze_image


MAX_UPLOADS = 10
MAX_IMAGE_BYTES = 10 * 1024 * 1024

EMOTION_NAMES = {
    "angry": "Colère",
    "anger": "Colère",
    "disgust": "Dégoût",
    "fear": "Peur",
    "happy": "Joie",
    "happiness": "Joie",
    "sad": "Tristesse",
    "sadness": "Tristesse",
    "surprise": "Surprise",
    "neutral": "Neutre",
}


def french_label(label: str) -> str:
    normalized = label.strip().lower().replace("_", " ").replace("-", " ")
    return EMOTION_NAMES.get(normalized, label.replace("_", " ").title())


def analyze_frame(image: Image.Image | None, source_name: str = "Webcam"):
    if image is None:
        return "## Capturez une image pour commencer", {"images": []}

    try:
        faces = analyze_image(image.convert("RGB"))
    except Exception as exc:
        return (
            f"## Analyse impossible\n\nVérifiez le modèle et réessayez. (`{type(exc).__name__}`)",
            {"images": []},
        )

    image_result = {"source": source_name, "faces": []}
    summary_lines = []
    if not faces:
        summary_lines.append(f"- **{source_name}** : aucun visage détecté.")

    for index, face in enumerate(faces, start=1):
        item = {
            "visage": index,
            "zone_xywh": face["box"],
            "visible": face.get("visible", face.get("reliable", False)),
            "issues": face.get("issues", []),
            "expression": french_label(face["label"]) if face.get("label") else None,
            "confiance": face.get("confidence"),
            "scores": {
                french_label(label): round(float(score), 5)
                for label, score in face.get("scores", {}).items()
            },
        }
        image_result["faces"].append(item)
        if item["expression"]:
            summary_lines.append(
                f"- **{source_name}, visage {index}** : {item['expression']} "
                f"(**{item['confiance']:.1%}**)."
            )
        else:
            issues = ", ".join(item["issues"]) or "cadrage insuffisant"
            summary_lines.append(
                f"- **{source_name}, visage {index}** : analyse ignorée ({issues})."
            )

    markdown = "## Résultat de l’analyse\n\n" + "\n".join(summary_lines)
    return markdown, {"images": [image_result]}


def analyze_uploaded_files(files):
    if not files:
        return "## Sélectionnez une ou plusieurs photos", {"images": []}
    if len(files) > MAX_UPLOADS:
        return f"## {MAX_UPLOADS} photos maximum par analyse", {"images": []}

    markdown_lines = ["## Résultat de l’analyse"]
    results = []
    for index, file_path in enumerate(files, start=1):
        path = Path(file_path)
        if path.stat().st_size > MAX_IMAGE_BYTES:
            markdown_lines.append(f"- **{path.name}** : fichier supérieur à 10 Mo.")
            continue
        try:
            with Image.open(path) as uploaded:
                image = ImageOps.exif_transpose(uploaded).convert("RGB")
                image.load()
        except (UnidentifiedImageError, OSError, ValueError):
            markdown_lines.append(f"- **{path.name}** : fichier image illisible.")
            continue

        summary, details = analyze_frame(image, path.name)
        markdown_lines.append(summary.removeprefix("## Résultat de l’analyse\n\n"))
        results.extend(details["images"])

    return "\n".join(markdown_lines), {"images": results}


CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important;}
.app-shell {padding: 28px 20px 18px;}
.brand-row {display:flex;align-items:center;gap:12px;margin-bottom:28px;}
.brand-mark {width:44px;height:44px;display:grid;place-items:center;border-radius:15px;background:linear-gradient(135deg,#5c55df,#9a65ed);color:white;font-size:22px;}
.brand-name {font-weight:760;font-size:18px;letter-spacing:-.03em;color:#172033;}
.brand-caption {font-size:12px;color:#798298;margin-top:2px;}
.hero {margin:4px 0 24px;}
.hero h1 {font-size:clamp(32px,5vw,48px);line-height:1.08;letter-spacing:-.045em;margin:0 0 12px;color:#172033;}
.hero p {font-size:16px;color:#69748a;max-width:720px;line-height:1.6;}
.panel {border:1px solid #e7eaf1;border-radius:20px;padding:20px;background:#fff;box-shadow:0 12px 32px rgba(27,39,67,.045);}
.panel-title {font-size:12px !important;text-transform:uppercase;letter-spacing:.1em;color:#8992a4;}
.capture-panel {background:#fbfcff;}
.result-card {padding:20px;border-radius:16px;background:linear-gradient(135deg,#f5f4ff,#f8f9ff);border:1px solid #eae8ff;margin-bottom:15px;}
.result-card h2 {margin:0 0 12px;color:#4537c8;font-size:25px;letter-spacing:-.035em;}
.action-row {align-items:center;margin-top:14px;}
.upload-control {border:1px dashed #a9a9d9 !important;border-radius:15px;background:#fafaff;padding:8px;}
.upload-control label {font-size:12px !important;color:#565e76;}
.capture-button button {min-height:58px;font-weight:700;box-shadow:0 8px 20px rgba(87,76,211,.2);}
.hint {font-size:12px;color:#80899a;line-height:1.55;}
.footer {border-top:1px solid #edf0f5;margin-top:24px;padding-top:15px;color:#8992a4;font-size:12px;}
@media(max-width:700px){.app-shell{padding:18px 10px}.panel{padding:15px}.brand-row{margin-bottom:20px}}
"""


with gr.Blocks(
    title="FaceEmotion AI — Webcam et analyse",
    theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
    css=CSS,
) as demo:
    with gr.Column(elem_classes="app-shell"):
        gr.HTML(
            """<div class="brand-row">
              <div class="brand-mark">◉</div>
              <div><div class="brand-name">FaceEmotion AI</div>
              <div class="brand-caption">Analyse d’expression faciale</div></div>
            </div>
            <div class="hero">
              <h1>Votre expression, en direct.</h1>
              <p>Placez votre visage dans le cadre, prenez une capture ou importez des photos. Le modèle analyse les visages détectés et affiche les scores d’expression.</p>
            </div>"""
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=7, min_width=340, elem_classes=["panel", "capture-panel"]):
                gr.Markdown("CAMÉRA", elem_classes="panel-title")
                webcam_input = gr.Image(
                    sources=["webcam"],
                    type="pil",
                    label="",
                    height=390,
                    show_label=False,
                )
                gr.Markdown(
                    "Autorisez l’accès à la caméra, puis utilisez le bouton de capture dans l’aperçu.",
                    elem_classes="hint",
                )
                with gr.Row(elem_classes="action-row"):
                    with gr.Column(scale=1, min_width=190, elem_classes="upload-control"):
                        upload_input = gr.File(
                            label="＋  Importer des photos",
                            file_types=["image"],
                            file_count="multiple",
                            type="filepath",
                            height=88,
                        )
                    with gr.Column(scale=2, min_width=230, elem_classes="capture-button"):
                        capture_button = gr.Button("●  Capturer et analyser", variant="primary", size="lg")
                    with gr.Column(scale=1, min_width=20):
                        gr.HTML("")
                gr.Markdown("Glissez-déposez vos photos dans la zone d’import. Jusqu’à 10 photos, 10 Mo par photo.", elem_classes="hint")

            with gr.Column(scale=5, min_width=310, elem_classes="panel"):
                gr.Markdown("RÉSULTAT", elem_classes="panel-title")
                result = gr.Markdown(
                    "## En attente d’une capture\n\nLe résultat apparaîtra ici après l’analyse.",
                    elem_classes="result-card",
                )
                details = gr.JSON(label="Détails et scores par visage", open=False)
                gr.Markdown(
                    "Les scores représentent les prédictions du modèle à partir des motifs visuels. Ils ne déterminent pas avec certitude l’état émotionnel d’une personne.",
                    elem_classes="hint",
                )

        capture_button.click(analyze_frame, inputs=webcam_input, outputs=[result, details])
        upload_input.change(analyze_uploaded_files, inputs=upload_input, outputs=[result, details])
        gr.HTML(
            """<div class="footer">ViT : trpakov/vit-face-expression · 7 expressions · FER2013</div>"""
        )


if __name__ == "__main__":
    demo.launch()
