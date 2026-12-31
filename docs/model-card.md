# Fiche des modèles FaceEmotion AI

## Usage prévu

Le système classe des expressions faciales visibles parmi sept catégories. Les scores sont des estimations du modèle et ne permettent pas de connaître avec certitude l’état émotionnel d’une personne. Éviter les décisions concernant une personne sur cette seule base.

## Modèles

| Modèle | Source | État |
|---|---|---|
| ViT | `trpakov/vit-face-expression` sur Hugging Face | Modèle utilisé par défaut |
| SmallFERNet | CNN PyTorch entraîné sur FER2013 | Checkpoint local de l’époque 20 |

Les classes de SmallFERNet sont `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` et `surprise`. Sur les 7 178 images du jeu de test, les rapports indiquent une accuracy de 59,17 % et un F1 macro de 50,07 % pour SmallFERNet, contre 71,15 % et 69,97 % pour le ViT. Les matrices de confusion figurent dans `reports/`. Le préentraînement du ViT peut avoir utilisé FER2013, ce qui limite la comparaison.

## Limites

FER2013 contient des images de faible résolution et ne représente pas toutes les conditions de prise de vue. La détection et la classification peuvent échouer avec un visage masqué, de profil ou mal éclairé. Les catégories et annotations peuvent refléter des biais. Une comparaison sur FER2013 ne garantit pas les performances sur des images de webcam.

## Données et confidentialité

Le dataset se télécharge avec `scripts/download_fer2013.py`. Vérifier les conditions d’utilisation de la source avant redistribution. Le suivi des prédictions conserve uniquement des agrégats en mémoire. Obtenir le consentement des personnes avant d’analyser leurs images.
