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

Le modèle d’inférence par défaut est trpakov/vit-face-expression sur Hugging Face, un Vision Transformer entraîné sur FER2013 avec sept catégories. Sa fiche annonce une accuracy de test de 71,16 %. Le processeur et le modèle sont chargés depuis Hugging Face au premier appel, puis gardés en cache pour les appels suivants.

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

SmallFERNet est la piste CNN personnalisée, séparée du modèle ViT utilisé actuellement par l’application. L’entraînement sur FER2013 et l’évaluation indépendante pourront être ajoutés dans training/ et evaluation/. Les poids destinés à cette variante seront sauvegardés dans models/fer_cnn.pth.

## Dataset FER2013

Le dataset est téléchargé avec KaggleHub dans `data/raw/fer2013/`. Cette copie locale reste ignorée par Git.

    pip install -r requirements-data.txt
    python scripts/download_fer2013.py

Le script affiche d’abord le chemin du cache KaggleHub, puis copie le dataset dans le dépôt. Il s’arrête si `data/raw/fer2013/` existe déjà afin de préserver les fichiers locaux.

## Déploiement

app.py est le point d’entrée Gradio pour Hugging Face Spaces. Le fichier Dockerfile peut servir au déploiement de l’API FastAPI.
