# Flood Detection from Satellite Images

Ce dépôt contient un projet complet de **détection des inondations** à partir d’images satellites, basé sur TensorFlow/Keras et un modèle pré-entraîné (VGG16).  
Le code permet de :

- préparer et analyser le dataset,
- construire un pipeline `tf.data` performant,
- appliquer des augmentations de données,
- entraîner un classifieur binaire (damage / no_damage),
- évaluer et sauvegarder le modèle entraîné.

---

## 1. Organisation du projet

- `flood_detection.ipynb`  
  Notebook complet (reconstruit) qui illustre toutes les étapes :
  - exploration du dataset,
  - prétraitement,
  - visualisation des images,
  - création du pipeline `tf.data`,
  - définition du modèle,
  - entraînement, fine-tuning et visualisation des courbes.

- `train.py`  
  Script Python modulaire pour entraîner le modèle en ligne de commande, sans passer par le notebook.

- `FloodDataset/`  
  Dossier racine contenant les images organisées par sous-dossiers :

  ```text
  FloodDataset/
    train_another/
      damage/
        <lon>_<lat>.jpg
        ...
      no_damage/
        <lon>_<lat>.jpg
        ...
    validation_another/
      damage/
      no_damage/
    test_another/
      damage/
      no_damage/
    test/
      damage/
      no_damage/

## 2. installation 
pip install tensorflow opencv-python numpy pandas matplotlib

