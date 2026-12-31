# On charge le jeu de données FER2013 et on le divise en ensembles d'entraînement et de validation.
from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from app.core.small_fer_net import LABELS, image_transform


def split_dataset(root: str, split: str):
    base = Path(root) / split
    if not base.is_dir():
        raise FileNotFoundError(f"Dossier FER2013 introuvable : {base}")
    dataset = ImageFolder(base, transform=image_transform())
    if set(dataset.classes) != set(LABELS):
        raise ValueError(f"Classes inattendues dans {base} : {dataset.classes}")
    # ImageFolder uses alphabetical order; map explicitly to checkpoint order.
    mapping = {i: LABELS.index(label) for i, label in enumerate(dataset.classes)}
    dataset.target_transform = lambda index: mapping[index]
    return dataset, [mapping[index] for index in dataset.targets]


def train_validation(root: str, validation_fraction: float, seed: int):
    dataset, labels = split_dataset(root, "train")
    train_indices, val_indices = train_test_split(
        list(range(len(dataset))), test_size=validation_fraction,
        random_state=seed, stratify=labels,
    )
    return Subset(dataset, train_indices), Subset(dataset, val_indices)
