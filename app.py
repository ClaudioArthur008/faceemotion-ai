import gradio as gr
from PIL import Image

from app.inference.predictor import predict


def classify(image: Image.Image):
    return predict(image)


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", label="Image du visage"),
    outputs=gr.Label(num_top_classes=7, label="Expressions"),
    title="FaceEmotion AI",
    description="Classification d’expression faciale avec trpakov/vit-face-expression.",
)


if __name__ == "__main__":
    demo.launch()
