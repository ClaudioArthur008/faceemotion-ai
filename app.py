from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import gradio as gr
from gradio.themes import Soft
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from app.detection.live_detection import build_live
from app.inference.pipeline import analyze_image
from app.core.config import CNN_PATH, MODEL_ID


# ============================================================
# CONFIGURATION
# ============================================================

APP_NAME = "FaceEmotion AI"
MODEL = "SmallFERNet" if CNN_PATH else MODEL_ID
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

TEAL = "#4fc9b0"
INDIGO = "#3f57a8"


# ============================================================
# IMAGE UTILITIES
# ============================================================

def french_label(label: str) -> str:
    """Convertit les classes du modèle en libellés français."""
    normalized = label.strip().lower().replace("_", " ").replace("-", " ")
    return EMOTION_NAMES.get(normalized, label.replace("_", " ").title())


def prepare_image(image: Image.Image) -> Image.Image:
    """Corrige l'orientation EXIF et convertit l'image en RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


def draw_face(
    image: Image.Image,
    box: tuple[float, float, float, float],
    progress: float = 1.0,
) -> Image.Image:
    """
    Dessine le rectangle de détection et des repères sur ses bords.
    Ces repères ne sont pas des landmarks anatomiques.
    """
    output = image.copy()
    draw = ImageDraw.Draw(output)

    x, y, width, height = map(float, box)
    unit = max(image.size) / 300

    draw.rectangle(
        (x, y, x + width, y + height),
        outline=TEAL,
        width=max(2, round(unit)),
    )

    points = [
        (0, 0), (0.5, 0), (1, 0),
        (1, 0.5), (1, 1), (0.5, 1),
        (0, 1), (0, 0.5),
    ]

    count = max(0, min(len(points), round(len(points) * progress)))
    radius = max(3, 2 * unit)

    for px, py in points[:count]:
        cx = x + px * width
        cy = y + py * height
        draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            fill=TEAL,
        )

    return output


def crop_face(
    image: Image.Image,
    box: tuple[float, float, float, float],
) -> Image.Image:
    """Extrait un carré centré sur le visage avec une marge."""
    x, y, width, height = map(float, box)
    side = max(width, height) * 1.5

    left = x + width / 2 - side / 2
    top = y + height / 2 - side / 2

    return image.transform(
        (480, 480),
        Image.Transform.EXTENT,
        (left, top, left + side, top + side),
        resample=Image.Resampling.BICUBIC,
        fillcolor="#dfe6f5",
    )


def stamp_result(image: Image.Image, text: str) -> Image.Image:
    """Ajoute un badge discret au crop présenté dans l'interface."""
    output = image.copy()
    draw = ImageDraw.Draw(output)

    try:
        font = ImageFont.truetype("arial.ttf", 23)
    except OSError:
        font = ImageFont.load_default()

    bounds = draw.textbbox((24, 0), text, font=font)
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]

    left, top = 14, output.height - 66
    right = min(output.width - 14, left + text_width + 28)
    bottom = min(output.height - 14, top + text_height + 24)

    draw.rounded_rectangle(
        (left, top, right, bottom),
        radius=16,
        fill=INDIGO,
    )
    draw.text(
        (left + 14, top + 10),
        text,
        font=font,
        fill="white",
    )

    return output


# ============================================================
# ANALYSIS PIPELINE
# ============================================================

def analyze_sources(sources: list[tuple[Image.Image, str]]):
    """
    Générateur d'analyse progressive.

    Chaque yield met à jour :
    - l'image de traitement ;
    - le statut global ;
    - la galerie des visages recadrés ;
    - l'état contenant les détails de chaque visage.
    """
    gallery_items: list[tuple[Image.Image, str]] = []
    faces_data: list[dict[str, Any]] = []
    logs: list[str] = []

    def emit(view: Image.Image | None, current_message: str = ""):
        messages = logs + ([current_message] if current_message else [])
        status = "\n\n".join(messages) if messages else "Analyse en cours…"
        return (
            view,
            status,
            gallery_items.copy(),
            faces_data.copy(),
        )

    for image, source_name in sources:
        try:
            image = prepare_image(image)

            yield emit(
                image,
                f"⏳ **{source_name}** — préparation de l'image…",
            )

            start = perf_counter()
            faces = analyze_image(image)
            duration_ms = (perf_counter() - start) * 1000

        except Exception as exc:
            logs.append(
                f"❌ **{source_name}** — analyse impossible "
                f"(`{type(exc).__name__}`). Vérifiez le modèle et réessayez."
            )
            yield emit(None)
            continue

        if not faces:
            logs.append(
                f"⚠️ **{source_name}** — aucun visage détecté. "
                "Essayez avec un meilleur éclairage et un visage mieux cadré."
            )
            yield emit(image)
            continue

        for face_index, face in enumerate(faces, start=1):
            box = face.get("box")

            if not box or len(box) != 4:
                logs.append(
                    f"⚠️ **{source_name}**, visage {face_index} — "
                    "coordonnées de détection invalides."
                )
                yield emit(image)
                continue

            # Animation progressive des repères autour du visage.
            for progress in (0.25, 0.5, 0.75, 1.0):
                yield emit(
                    draw_face(image, box, progress),
                    f"📍 **{source_name}** — visage {face_index} localisé.",
                )
                sleep(0.06)

            label = face.get("label")
            confidence = face.get("confidence")
            expression = french_label(label) if label else None

            if expression and confidence is not None:
                badge_text = f"{expression} · {float(confidence):.1%}"
            else:
                badge_text = "Analyse non concluante"

            cropped = crop_face(image, box)
            cropped = stamp_result(cropped, badge_text)

            gallery_items.append(
                (cropped, f"{source_name} — Visage {face_index}")
            )

            scores = {
                french_label(key): float(value)
                for key, value in face.get("scores", {}).items()
            }

            visible = face.get(
                "visible",
                face.get("reliable", False),
            )

            confidence_text = (
                f"{float(confidence):.1%}"
                if confidence is not None
                else "Non disponible"
            )

            coordinates = ", ".join(
                str(round(float(value))) for value in box
            )

            issues = ", ".join(map(str, face.get("issues", []))) or "Aucune"

            info = (
                f"**{source_name} — Visage {face_index}**\n\n"
                f"- Expression dominante : {expression or 'Non déterminée'}\n"
                f"- Confiance : {confidence_text}\n"
                f"- Détection fiable : {'Oui' if visible else 'Non'}\n"
                f"- Zone détectée (x, y, l, h) : {coordinates}\n"
                f"- Recadrage d'affichage : appliqué\n"
                f"- Durée de l'inférence : {duration_ms:.0f} ms\n"
                f"- Remarques : {issues}"
            )

            faces_data.append({
                "scores": scores,
                "info": info,
                "crop": cropped,
                "source": source_name,
                "face_index": face_index,
            })

            yield emit(
                draw_face(image, box, 1.0),
                f"🧠 **{source_name}** — analyse du visage {face_index} terminée.",
            )

        logs.append(
            f"✅ **{source_name}** — {len(faces)} visage(s) détecté(s), "
            "recadrage et analyse terminés."
        )
        yield emit(draw_face(image, faces[-1]["box"]))


# ============================================================
# RESULT DISPLAY
# ============================================================

def show_face(faces_data: list[dict[str, Any]] | None, index: int = 0):
    if not faces_data:
        return (
            None,
            "Aucun résultat disponible. Lancez une analyse pour commencer.",
            None,
        )

    safe_index = max(0, min(int(index), len(faces_data) - 1))
    face = faces_data[safe_index]

    return (
        face.get("scores") or None,
        face.get("info", ""),
        face.get("crop"),
    )


def select_face(
    faces_data: list[dict[str, Any]],
    event: gr.SelectData,
):
    return show_face(faces_data, event.index)


# ============================================================
# INPUT HANDLERS
# ============================================================

def analyze_webcam(image: Image.Image | None):
    if image is None:
        yield (
            None,
            "Prenez d'abord une capture avec la webcam.",
            [],
            [],
        )
        return

    yield from analyze_sources([(image, "Webcam")])


def analyze_uploaded_files(files):
    if not files:
        yield (
            None,
            "Sélectionnez au moins une image dans l'onglet Images.",
            [],
            [],
        )
        return

    if len(files) > MAX_UPLOADS:
        yield (
            None,
            f"Vous pouvez sélectionner {MAX_UPLOADS} images maximum.",
            [],
            [],
        )
        return

    sources: list[tuple[Image.Image, str]] = []
    errors: list[str] = []

    for file_path in files:
        path = Path(file_path)

        try:
            if path.stat().st_size > MAX_IMAGE_BYTES:
                errors.append(
                    f"❌ **{path.name}** — fichier supérieur à 10 Mo."
                )
                continue

            with Image.open(path) as opened:
                image = prepare_image(opened)
                image.load()

            sources.append((image, path.name))

        except (UnidentifiedImageError, OSError, ValueError):
            errors.append(f"❌ **{path.name}** — image illisible.")

    if not sources:
        message = "\n\n".join(errors) or "Aucune image valide."
        yield None, message, [], []
        return

    if errors:
        # Les erreurs de fichiers invalides sont ajoutées au statut
        # après le traitement des images valides.
        for view, status, gallery, state in analyze_sources(sources):
            yield (
                view,
                "\n\n".join(errors + ([status] if status else [])),
                gallery,
                state,
            )
    else:
        yield from analyze_sources(sources)


def preview_files(files):
    return files or []


# ============================================================
# VISUAL DESIGN
# ============================================================

CSS = """
:root {
    --face-ink: #14264d;
    --face-muted: #71809b;
    --face-blue: #3f57a8;
    --face-teal: #4fc9b0;
    --face-line: rgba(68, 91, 145, .18);
    --face-glass: rgba(247, 251, 255, .88);
}

.gradio-container {
    min-height: 100vh;
    padding: 18px !important;
    background:
        radial-gradient(circle at 12% 12%, rgba(192, 232, 245, .75), transparent 27%),
        radial-gradient(circle at 88% 80%, rgba(206, 215, 247, .7), transparent 30%),
        linear-gradient(135deg, #dceaf2, #e8edf7 55%, #dce5f1) !important;
}

.app-shell {
    min-height: calc(100vh - 36px);
    padding: 22px 24px 18px;
    border: 1px solid rgba(255,255,255,.9);
    border-radius: 30px;
    background: rgba(248, 252, 255, .82);
    box-shadow: 0 20px 70px rgba(47, 68, 112, .13);
    backdrop-filter: blur(18px);
}

.app-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    margin-bottom: 20px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-mark {
    width: 46px;
    height: 46px;
    display: grid;
    place-items: center;
    border-radius: 15px;
    color: white;
    font-size: 23px;
    background: linear-gradient(135deg, #4264bd, #5e9bd2);
    box-shadow: 0 7px 18px rgba(63,87,168,.2);
}

.brand-name {
    color: var(--face-ink);
    font-size: 19px;
    line-height: 1.1;
    font-weight: 760;
    letter-spacing: -.04em;
}

.brand-subtitle {
    color: var(--face-muted);
    font-size: 11px;
    margin-top: 4px;
}

.model-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 13px;
    border: 1px solid var(--face-line);
    border-radius: 999px;
    background: rgba(255,255,255,.7);
    color: #344a7b;
    font-size: 12px;
}

.status-dot {
    width: 7px;
    height: 7px;
    display: inline-block;
    border-radius: 50%;
    background: #43b99e;
    box-shadow: 0 0 0 4px rgba(67,185,158,.13);
}

.stage-heading {
    display: flex;
    justify-content: space-between;
    align-items: end;
    gap: 12px;
    margin: 8px 2px 14px;
}

.stage-heading h1 {
    margin: 0;
    color: var(--face-ink);
    font-size: clamp(24px, 3vw, 34px);
    letter-spacing: -.045em;
}

.stage-heading p {
    margin: 6px 0 0;
    color: var(--face-muted);
    font-size: 13px;
}

.stage-tile {
    min-width: 0;
    padding: 12px;
    border: 1px solid var(--face-line);
    border-radius: 19px;
    background: rgba(255,255,255,.68);
    box-shadow: 0 8px 24px rgba(40,58,100,.045);
}

.tile-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    min-height: 28px;
    margin: 0 2px 8px;
}

.tile-title {
    color: #536381;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: .1em;
}

.live-pill {
    color: #168b75;
    background: #e4f8f3;
    border: 1px solid #c9eee5;
    border-radius: 999px;
    padding: 4px 9px;
    font-size: 10px;
    font-weight: 700;
}

.stage-tile img {
    border-radius: 12px !important;
}

.action-dock {
    margin: 14px auto 18px;
    padding: 8px 12px;
    border: 1px solid var(--face-line);
    border-radius: 999px;
    background: rgba(255,255,255,.78);
    box-shadow: 0 8px 24px rgba(40,58,100,.07);
}

.action-dock button {
    min-height: 43px;
    border-radius: 999px !important;
}

.capture-main button {
    min-height: 48px;
    padding-left: 24px;
    padding-right: 24px;
    font-weight: 750;
    box-shadow: 0 7px 18px rgba(63,87,168,.2);
}

.section-card {
    padding: 15px;
    border: 1px solid var(--face-line);
    border-radius: 18px;
    background: rgba(255,255,255,.68);
}

.section-label {
    color: #75829a;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: .11em;
}

.status-area {
    margin-top: 10px;
    padding: 12px 15px;
    border: 1px solid var(--face-line);
    border-radius: 14px;
    background: rgba(255,255,255,.65);
    color: #405477;
    font-size: 12px;
}

.sidebar-heading {
    color: var(--face-ink);
    font-weight: 750;
    letter-spacing: -.02em;
}

.upload-zone {
    border: 1px dashed #a9b9db !important;
    border-radius: 15px !important;
    background: rgba(243,247,255,.8) !important;
}

.result-image img {
    object-fit: contain !important;
    border-radius: 13px !important;
}

.disclaimer {
    color: #8792a5;
    font-size: 10px;
    line-height: 1.55;
    padding: 10px 2px 0;
}

.footer {
    margin-top: 18px;
    padding-top: 12px;
    border-top: 1px solid rgba(74,95,140,.13);
    color: #8995a8;
    font-size: 10px;
}

.gradio-container-6-15-1 .prose *{
    color: unset;
}

@media (max-width: 900px) {
    .gradio-container {
        padding: 8px !important;
    }

    .app-shell {
        padding: 15px 12px;
        border-radius: 20px;
    }

    .app-header {
        align-items: flex-start;
    }

    .model-pill {
        max-width: 150px;
        font-size: 10px;
    }

    .stage-heading {
        align-items: flex-start;
        flex-direction: column;
    }
}
"""


# ============================================================
# GRADIO INTERFACE
# ============================================================

with gr.Blocks(
    title=f"{APP_NAME} — Analyse faciale",
) as demo:

    faces_state = gr.State([])

    with gr.Column(elem_classes=["app-shell"]):

        # Header
        gr.HTML(
            f"""
            <header class="app-header">
                <div class="brand">
                    <div class="brand-mark">◉</div>
                    <div>
                        <div class="brand-name">{APP_NAME}</div>
                        <div class="brand-subtitle">
                            Identification des expressions faciales via l'intelligence artificielle
                        </div>
                    </div>
                </div>
                <div class="model-pill">
                    <span class="status-dot"></span>
                    <span>ViT model · FER2013</span>
                </div>
            </header>

            <div class="stage-heading">
                <div>
                    <h1>Votre espace d'analyse</h1>
                    <p>
                        Capturez une expression ou importez une image
                        pour lancer la détection faciale.
                    </p>
                </div>
            </div>
            """
        )

               # Main stage: webcam and cropped result, like video tiles.
        with gr.Accordion("Analyse en direct", open=True):
            build_live(demo)

        with gr.Row(equal_height=True):

            with gr.Column(
                scale=6,
                min_width=320,
                elem_classes=["stage-tile"],
            ):
                gr.HTML(
                    """
                    <div class="tile-header">
                        <span class="tile-title">CAMÉRA</span>
                        <span class="live-pill">WEBCAM</span>
                    </div>
                    """
                )

                webcam_input = gr.Image(
                    sources=["webcam"],
                    type="pil",
                    label="",
                    show_label=False,
                    height=390,
                    interactive=True,
                )

                gr.Markdown(
                    "Autorisez l'accès à la caméra puis prenez une capture "
                    "depuis le contrôle webcam.",
                    elem_classes=["disclaimer"],
                )

            with gr.Column(
                scale=5,
                min_width=300,
                elem_classes=["stage-tile"],
            ):
                gr.HTML(
                    """
                    <div class="tile-header">
                        <span class="tile-title">VISAGE ANALYSÉ</span>
                        <span class="live-pill">CROP</span>
                    </div>
                    """
                )

                selected_crop = gr.Image(
                    label="",
                    show_label=False,
                    height=390,
                    interactive=False,
                    elem_classes=["result-image"],
                )

                gr.Markdown(
                    "Le visage recadré et son résultat apparaîtront ici.",
                    elem_classes=["disclaimer"],
                )

        # Floating action dock
        with gr.Row(
            elem_classes=["action-dock"],
            variant="panel",
        ):
            capture_button = gr.Button(
                "◎  Capturer et analyser",
                variant="primary",
                size="lg",
                elem_classes=["capture-main"],
            )

            clear_button = gr.Button(
                "Réinitialiser",
                variant="secondary",
                size="lg",
            )

        # Processing visualization
        with gr.Column(elem_classes=["section-card"]):
            gr.HTML(
                '<div class="section-label">VISUALISATION DE LA DÉTECTION</div>'
            )

            processing_view = gr.Image(
                label="Image source et repères de détection",
                height=300,
                interactive=False,
            )

            status = gr.Markdown(
                "En attente d'une capture.",
                elem_classes=["status-area"],
            )

        # Gallery
        with gr.Column(elem_classes=["section-card"]):
            gr.HTML(
                '<div class="section-label">VISAGES DÉTECTÉS</div>'
            )

            gallery = gr.Gallery(
                label="Sélectionnez un visage pour consulter son analyse",
                columns=4,
                object_fit="contain",
                interactive=False,
                height="auto",
            )

        gr.HTML(
            f"""
            <div class="footer">
                {APP_NAME} · Modèle : {MODEL} ·
                Les scores représentent les prédictions du modèle à partir
                de motifs visuels. Ils ne déterminent pas avec certitude
                l'état émotionnel d'une personne.
            </div>
            """
        )

    # Right sidebar: analysis and image import.
    with gr.Sidebar(
        position="right",
        open=True,
        width=360,
    ):
        gr.Markdown(
            "## Espace de travail",
            elem_classes=["sidebar-heading"],
        )

        with gr.Tabs():

            with gr.Tab("Analyse"):
                gr.Markdown("### Résultat de l'analyse")

                dominant_scores = gr.Label(
                    label="Probabilités par expression",
                    num_top_classes=7,
                )

                face_info = gr.Markdown(
                    "Les détails du visage sélectionné apparaîtront ici."
                )

                gr.Markdown(
                    """
                    <div class="disclaimer">
                        Les scores sont des estimations du modèle,
                        pas une mesure certaine de l'état émotionnel.
                    </div>
                    """
                )

            with gr.Tab("Images"):
                gr.Markdown("### Importer des photos")

                upload_input = gr.File(
                    label="Glissez vos images ou parcourez vos fichiers",
                    file_types=["image"],
                    file_count="multiple",
                    type="filepath",
                    elem_classes=["upload-zone"],
                )

                upload_preview = gr.Gallery(
                    label="Aperçu des fichiers sélectionnés",
                    columns=2,
                    object_fit="contain",
                    interactive=False,
                )

                analyze_upload_button = gr.Button(
                    "Analyser les images",
                    variant="primary",
                    size="lg",
                    interactive=True,
                )

                gr.Markdown(
                    f"Jusqu'à {MAX_UPLOADS} images, "
                    f"{MAX_IMAGE_BYTES // (1024 * 1024)} Mo par image.",
                    elem_classes=["disclaimer"],
                )

    # ========================================================
    # EVENT HANDLERS
    # ========================================================

    pipeline_outputs = [
        processing_view,
        status,
        gallery,
        faces_state,
    ]

    capture_event = capture_button.click(
        analyze_webcam,
        inputs=webcam_input,
        outputs=pipeline_outputs,
        concurrency_limit=1,
        concurrency_id="face-emotion-model",
        trigger_mode="once",
    )

    capture_event.then(
        show_face,
        inputs=faces_state,
        outputs=[dominant_scores, face_info, selected_crop],
    )

    upload_input.change(
        preview_files,
        inputs=upload_input,
        outputs=upload_preview,
    )

    upload_event = analyze_upload_button.click(
        analyze_uploaded_files,
        inputs=upload_input,
        outputs=pipeline_outputs,
        concurrency_limit=1,
        concurrency_id="face-emotion-model",
        trigger_mode="once",
    )

    upload_event.then(
        show_face,
        inputs=faces_state,
        outputs=[dominant_scores, face_info, selected_crop],
    )

    gallery.select(
        select_face,
        inputs=faces_state,
        outputs=[dominant_scores, face_info, selected_crop],
    )

    def reset_interface():
        return (
            None,  # webcam
            None,  # selected crop
            None,  # processing image
            "Interface réinitialisée. Vous pouvez lancer une nouvelle analyse.",
            [],    # gallery
            [],    # state
            None,  # scores
            "Les détails du visage sélectionné apparaîtront ici.",
            None,  # uploaded preview
            None,  # upload input
        )

    clear_button.click(
        reset_interface,
        inputs=None,
        outputs=[
            webcam_input,
            selected_crop,
            processing_view,
            status,
            gallery,
            faces_state,
            dominant_scores,
            face_info,
            upload_preview,
            upload_input,
        ],
    )


if __name__ == "__main__":
    demo.queue().launch(
        theme=Soft(primary_hue="indigo", neutral_hue="slate"),
        css=CSS,
    )
