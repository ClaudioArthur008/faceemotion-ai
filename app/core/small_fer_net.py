"""SmallFERNet and the shared FER2013 image transform."""

from PIL import Image
import torch
from torch import nn
from torchvision import transforms

LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


def image_transform():
    """Use the same preprocessing for training, evaluation and inference."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


class SmallFERNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for output in (32, 64, 128):
            layers.extend([
                nn.Conv2d(channels, output, 3, padding=1, bias=False),
                nn.BatchNorm2d(output), nn.ReLU(inplace=True),
                nn.Conv2d(output, output, 3, padding=1, bias=False),
                nn.BatchNorm2d(output), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout2d(0.1),
            ])
            channels = output
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(channels, len(LABELS)),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(image))


def load_cnn(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if tuple(checkpoint["labels"]) != LABELS:
        raise ValueError("Les classes du checkpoint ne correspondent pas à SmallFERNet.")
    model = SmallFERNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def predict_cnn(model, image: Image.Image, device) -> dict[str, float]:
    inputs = image_transform()(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = model(inputs)[0].softmax(dim=0).cpu().tolist()
    return dict(zip(LABELS, scores))
