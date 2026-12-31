---
title: FaceEmotion AI
emoji: 🎭
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.15.1
python_version: 3.12.12
app_file: app.py
---

# FaceEmotion AI

Pipeline de classification d’expressions faciales avec une API FastAPI et une interface Gradio compatible avec Hugging Face Spaces.

## Modèle utilisé par l’application

Le modèle d’inférence par défaut est trpakov/vit-face-expression sur Hugging Face, un Vision Transformer entraîné sur FER2013 avec sept catégories. Sa fiche annonce une accuracy de test de 71,16 %. Le processeur et le modèle sont chargés au démarrage, puis gardés en cache pour les appels suivants.

La variable FACEEMOTION_MODEL_ID permet de choisir un autre modèle compatible avec AutoImageProcessor et AutoModelForImageClassification.

## Lancer localement

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app.main:app --reload

L’API expose POST /predict avec un champ multipart file pour une image, et POST /predict/batch avec le champ files pour une série de 1 à 10 images. Les fichiers sont décodés comme de vraies images et limités à 10 Mo chacun. Les visages détectés sont renvoyés avec leur zone, un indicateur de visibilité et, si le cadrage est suffisant, l’expression prédite et les scores. Une image invalide dans un lot n’empêche pas l’analyse des autres. GET /health vérifie que l’API répond.

Pour lancer l’interface Gradio :

    python app.py

## SmallFERNet

SmallFERNet est un CNN PyTorch à sept classes. Le jeu `train` de FER2013 est séparé de façon stratifiée en entraînement et validation. Le meilleur checkpoint selon le F1 macro de validation est enregistré dans `models/fer_cnn.pth`. Le jeu `test` est réservé à l’évaluation finale.

Après le téléchargement de FER2013, lance depuis la racine du projet les commandes suivantes.

```powershell
python -m training.train --epochs 20 --batch-size 64
python -m evaluation.evaluate --model cnn
python -m evaluation.evaluate --model vit
```

Les rapports sont écrits dans `reports/`. Les résultats ViT et CNN portent sur les mêmes images du jeu de test, sans détection de visage supplémentaire. Le préentraînement du ViT peut avoir utilisé ces données, ce qui limite la portée de la comparaison.

### Résultats enregistrés

| Modèle | Accuracy test | F1 macro test |
|---|---:|---:|
| SmallFERNet | 59,17 % | 50,07 % |
| ViT | 71,15 % | 69,97 % |

Le checkpoint fourni de SmallFERNet correspond à l’époque 20, sélectionnée sur le F1 macro de validation. Les rapports détaillés sont dans `reports/cnn-test.json` et `reports/vit-test.json`. L’historique est dans `models/fer_cnn.history.json`.

Pour sélectionner le CNN localement dans PowerShell, après entraînement.

```powershell
$env:FACEEMOTION_CNN_PATH = "models/fer_cnn.pth"
python app.py
```

Retire cette variable avec `Remove-Item Env:FACEEMOTION_CNN_PATH` pour revenir au ViT. Le checkpoint fourni est publié avec le projet. Le ViT reste utilisé par défaut.

## Suivi des expériences

MLflow est facultatif et peut fonctionner en local.

```powershell
pip install -r requirements-mlops.txt
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python -m training.train --mlflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Les paramètres, les métriques par époque et le meilleur checkpoint sont enregistrés. Ouvre l’adresse affichée par MLflow pour consulter les expériences.

## Dataset FER2013

Le dataset est téléchargé avec KaggleHub dans `data/raw/fer2013/`. Cette copie locale reste ignorée par Git.

    pip install -r requirements-data.txt
    python scripts/download_fer2013.py

Le script affiche d’abord le chemin du cache KaggleHub, puis copie le dataset dans le dépôt. Il s’arrête si `data/raw/fer2013/` existe déjà afin de préserver les fichiers locaux.

## Déploiement

`app.py` est le point d’entrée Gradio pour Hugging Face Spaces. Pour lancer l’API dans Docker, utilise les commandes suivantes.

```powershell
docker build -t faceemotion-api .
docker run --rm -p 7860:7860 faceemotion-api
```

L’API est disponible sur `http://localhost:7860/docs`. Le workflow GitHub Actions vérifie la syntaxe et construit l’image Docker à chaque changement sur `main` et à chaque pull request. Pour publier sur le Space, configure le secret GitHub `HF_TOKEN` avec un jeton autorisé à écrire sur le Space, puis lance manuellement **FaceEmotion pipeline** depuis l’onglet Actions sur `main`. La variable de dépôt `HF_SPACE_ID` permet de choisir un autre Space.

## Suivi des prédictions

`GET /metrics` donne des compteurs agrégés, le temps moyen d’analyse et la distribution des classes prédites. Ces valeurs couvrent les analyses API et Gradio du processus courant et sont réinitialisées au redémarrage. Aucune image n’est conservée par ce suivi. Les compteurs ne mesurent pas l’exactitude sans annotations de référence.

Pour comparer deux instantanés JSON de `/metrics`, enregistre-les dans deux fichiers puis lance.

```powershell
python -m monitoring.report reference.json courant.json
```

La divergence de Jensen Shannon indique un changement de distribution des classes. Elle ne démontre pas à elle seule une dégradation du modèle. Pour comparer deux périodes, utilise des compteurs issus de fenêtres distinctes ou calcule les différences entre instantanés cumulatifs d’un même processus.
