import gradio as gr
from PIL import Image

from app.inference.predictor import predict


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


def classify(image: Image.Image | None):
    if image is None:
        return "## Ajoutez une image pour commencer", {}

    try:
        raw_scores = predict(image)
    except Exception as exc:
        return f"## Analyse impossible\n\nVérifiez votre connexion ou réessayez.\n\n`{type(exc).__name__}`", {}

    scores = {french_label(label): score for label, score in raw_scores.items()}
    label, confidence = max(scores.items(), key=lambda item: item[1])
    return f"## {label}\n\nConfiance du modèle : **{confidence:.1%}**", scores


CSS = """
.gradio-container {max-width: 1120px !important; margin: 0 auto !important;}
.app-shell {padding: 28px 20px 18px;}
.brand-row {display:flex;align-items:center;gap:12px;margin-bottom:26px;}
.brand-mark {width:42px;height:42px;display:grid;place-items:center;border-radius:14px;background:linear-gradient(135deg,#6457e8,#a36bf5);color:white;font-size:22px;}
.brand-name {font-weight:750;font-size:18px;letter-spacing:-.03em;color:#172033;}
.brand-caption {font-size:12px;color:#798298;margin-top:2px;}
.hero {margin:6px 0 24px;}
.hero h1 {font-size:clamp(32px,5vw,48px);line-height:1.08;letter-spacing:-.045em;margin:0 0 12px;color:#172033;}
.hero p {font-size:16px;color:#69748a;max-width:680px;line-height:1.6;}
.panel {border:1px solid #e7eaf1;border-radius:20px;padding:20px;background:#fff;box-shadow:0 12px 32px rgba(27,39,67,.045);}
.panel-title {font-size:13px !important;text-transform:uppercase;letter-spacing:.09em;color:#8992a4;}
.result-panel {min-height:100%;}
.result-card {padding:22px;border-radius:16px;background:linear-gradient(135deg,#f5f4ff,#f8f9ff);border:1px solid #eae8ff;margin-bottom:18px;}
.result-card h2 {margin:0 0 8px;color:#4537c8;font-size:30px;letter-spacing:-.035em;}
.result-card p {margin:0;color:#616b80;}
.disclaimer {font-size:12px;color:#80899a;line-height:1.55;}
.footer {border-top:1px solid #edf0f5;margin-top:26px;padding-top:16px;color:#8992a4;font-size:12px;}
@media(max-width:700px){.app-shell{padding:18px 10px}.panel{padding:15px}.brand-row{margin-bottom:20px}}
"""


with gr.Blocks(
    title="FaceEmotion AI — Analyse d’expression",
    theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
    css=CSS,
) as demo:
    with gr.Column(elem_classes="app-shell"):
        gr.HTML(
            """<div class="brand-row">
              <div class="brand-mark">◉</div>
              <div><div class="brand-name">FaceEmotion AI</div>
              <div class="brand-caption">Analyse d’expression faciale</div></div>
            </div>"""
        )
        gr.HTML(
            """<div class="hero">
              <h1>Une image, sept expressions.</h1>
              <p>Ajoutez un portrait pour obtenir une classification indicative des expressions visibles, grâce à un modèle Vision Transformer entraîné sur FER2013.</p>
            </div>"""
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=5, min_width=300, elem_classes="panel"):
                gr.Markdown("Image du visage", elem_classes="panel-title")
                image_input = gr.Image(
                    type="pil",
                    sources=["upload", "webcam"],
                    label="",
                    height=350,
                    show_label=False,
                )
                with gr.Row():
                    analyze_button = gr.Button("Analyser l’image", variant="primary", size="lg")
                    clear_button = gr.ClearButton(value="Effacer", components=[image_input], size="lg")

            with gr.Column(scale=6, min_width=320, elem_classes=["panel", "result-panel"]):
                gr.Markdown("Résultat de l’analyse", elem_classes="panel-title")
                result = gr.Markdown(
                    "## Ajoutez une image pour commencer",
                    elem_classes="result-card",
                )
                scores = gr.Label(label="Scores par expression", num_top_classes=7)
                gr.Markdown(
                    "Cette estimation décrit des motifs visuels appris par le modèle. Elle ne permet pas de connaître avec certitude l’émotion ou l’état d’une personne.",
                    elem_classes="disclaimer",
                )

        analyze_button.click(classify, inputs=image_input, outputs=[result, scores])
        image_input.change(classify, inputs=image_input, outputs=[result, scores])
        clear_button.click(
            lambda: ("## Ajoutez une image pour commencer", {}),
            outputs=[result, scores],
        )
        gr.HTML(
            """<div class="footer">Modèle : trpakov/vit-face-expression · 7 catégories · FER2013</div>"""
        )


if __name__ == "__main__":
    demo.launch()
