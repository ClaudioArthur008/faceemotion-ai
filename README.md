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

L’API expose POST /predict avec un champ multipart file. La réponse contient l’étiquette la plus probable et les scores de toutes les catégories. GET /health vérifie que l’API répond.

Pour lancer l’interface Gradio :

    python app.py

## SmallFERNet

SmallFERNet est la piste CNN personnalisée, séparée du modèle ViT utilisé actuellement par l’application. L’entraînement sur FER2013 et l’évaluation indépendante pourront être ajoutés dans training/ et evaluation/. Les poids destinés à cette variante seront sauvegardés dans models/fer_cnn.pth.

## Déploiement

app.py est le point d’entrée Gradio pour Hugging Face Spaces. Le fichier Dockerfile peut servir au déploiement de l’API FastAPI.
