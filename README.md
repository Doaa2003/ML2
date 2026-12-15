# ML2 — Traitement de données textuelles

TP de Machine Learning 2 (2026–2027)

## Objectifs

Le TP1 porte sur le traitement automatique du langage naturel (NLP). La première partie consiste à prédire les notes des commentaires Yelp à partir de leur contenu textuel, en comparant plusieurs méthodes de représentation et trois modèles de régression. La deuxième partie porte sur les réseaux LSTM.

## Organisation du dépôt

```text
ML2/
├── TP1/
│   ├── Code/
│   │   ├── data/
│   │   │   ├── yelp-text-by-stars.csv
│   │   │   ├── PubMed-multi-label-dataset.csv
│   │   │   ├── results_svd.csv
│   │   │   └── results_global.csv
│   │   ├── models/
│   │   │   ├── word2vec_yelp.model
│   │   │   ├── word2vec-google-news-300.gz
│   │   │   └── pipeline_final.joblib
│   │   └── src/
│   │       ├── partie1_SVD.ipynb
│   │       ├── partie1_word2vec.ipynb
│   │       ├── utils.py
│   │       └── Word2Vec_creation.ipynb
│   └── Atelier Traitement de donnees textuelles.pdf
├── .gitattributes
├── .gitignore
├── requirements.txt
└── README.md
```

- `partie1_SVD.ipynb` : analyse exploratoire, prétraitement, BoW, TF-IDF, Chi² et SVD.
- `partie1_word2vec.ipynb` : embeddings Word2Vec, comparaison globale et pipeline final.
- `utils.py` : fonctions réutilisables de prétraitement, vectorisation, entraînement, évaluation et visualisation.
- `Word2Vec_creation.ipynb` : notebook de référence fourni par l'enseignant, conservé sans modification.

## Installation et exécution

Prérequis : Python 3 (environnement utilisé : Python 3.12), Git, Git LFS et Jupyter ou VS Code.

```bash
git lfs install
git clone https://github.com/Doaa2003/ML2.git
cd ML2
git lfs pull
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install jupyter
```

Les fichiers volumineux, notamment le modèle Google News et le dataset PubMed, sont configurés pour Git LFS. Le modèle Google News occupe environ 1,7 Go sur disque et nécessite plusieurs Go de RAM pour être chargé. Si un fichier LFS manque, vérifier le téléchargement et le quota du dépôt.

Depuis la racine du dépôt :

```bash
cd TP1/Code/src
jupyter notebook
```

Exécuter les notebooks dans cet ordre :

1. `partie1_SVD.ipynb` : génère `../data/results_svd.csv`.
2. `partie1_word2vec.ipynb` : récupère les résultats précédents, génère `../data/results_global.csv` et entraîne puis sauvegarde le pipeline final.

Les chemins relatifs sont définis par rapport au dossier `src`. Les ressources NLTK `stopwords` et `wordnet` sont téléchargées par les notebooks.

## Partie 1 — Prédiction des notes Yelp

### Méthodologie

Le corpus est prétraité par détection de langue, normalisation, tokenisation, suppression des mots vides avec conservation des négations et lemmatisation des textes anglais. Les données sont divisées en 80 % pour l'apprentissage (37 896 commentaires) et 20 % pour le test (9 474 commentaires).

Huit représentations sont étudiées : Bag of Words, TF-IDF, TF-IDF + Chi², TF-IDF + SVD, Word2Vec Yelp, Word2Vec Yelp pondéré par TF-IDF, Google Word2Vec et Google Word2Vec pondéré par TF-IDF.

Les embeddings Yelp sont appris avec CBOW (100 dimensions, fenêtre de contexte de 5, fréquence minimale de 2, 10 époques). Les embeddings Google News pré-entraînés comportent 300 dimensions. Leur qualité est explorée par similarité cosinus et visualisation PCA.

Les trois modèles évalués sont Random Forest, MLP et KNN (distance cosinus), soit 24 configurations. La métrique retenue est la MAE (erreur absolue moyenne) : plus elle est faible, meilleures sont les prédictions. Les régressions comparatives utilisent un sous-échantillon stratifié de 15 000 commentaires d'apprentissage et le même jeu de test.

### Résultats enregistrés

| Représentation           | Random Forest |        MLP |    KNN |
| ------------------------ | ------------: | ---------: | -----: |
| BoW                      |        0,7872 |     0,7356 | 0,9274 |
| TF-IDF                   |        0,7900 |     0,7383 | 0,9369 |
| TF-IDF + Chi²            |        0,7855 |     0,8202 | 0,8776 |
| TF-IDF + SVD             |        0,7664 |     0,7074 | 0,8719 |
| Word2Vec Yelp            |        0,7194 |     0,6727 | 0,7355 |
| Word2Vec Yelp + TF-IDF   |        0,7286 | **0,6708** | 0,7483 |
| Google Word2Vec          |        0,8129 |     0,6832 | 0,8607 |
| Google Word2Vec + TF-IDF |        0,8715 |     0,7526 | 0,9117 |

La meilleure configuration observée est le MLP associé à Word2Vec Yelp pondéré par TF-IDF. Les résultats peuvent varier légèrement lors d'un nouvel entraînement, notamment du fait de l'apprentissage multithread de Word2Vec.

### Pipeline final

```mermaid
flowchart TD
    A[Commentaire brut] --> B[Prétraitement et tokenisation]
    B --> C[Word2Vec Yelp et pondération TF-IDF]
    C --> D[Vecteur de 100 dimensions]
    D --> E[MLPRegressor]
    E --> F[Prédiction de la note]
    F --> G[Limitation entre 1 et 5]
```

Le pipeline Scikit-learn regroupe le prétraitement et la vectorisation dans un transformateur personnalisé, suivi du MLP. Le bornage des notes est appliqué après la prédiction, en dehors du pipeline.

| Configuration                                          |        MAE |
| ------------------------------------------------------ | ---------: |
| Meilleure configuration comparative                    |     0,6708 |
| Pipeline réentraîné sur le train complet, sans bornage |     0,6347 |
| Pipeline final avec bornage                            | **0,5896** |

L'erreur moyenne finale observée est d'environ 0,59 étoile. Les conditions d'entraînement et de prédiction diffèrent entre le pipeline final et l'étude comparative ; les résultats ne constituent donc pas une comparaison à conditions identiques. Une évaluation indépendante serait nécessaire pour confirmer la performance après sélection du modèle.

### Réutiliser le pipeline sauvegardé

Depuis `TP1/Code/src`, dans le même environnement Python que celui utilisé pour l'entraînement :

```python
import joblib
import numpy as np
import nltk
import utils

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

pipeline = joblib.load("../models/pipeline_final.joblib")
commentaires = ["The food was excellent and the staff was very friendly."]
notes = np.clip(pipeline.predict(commentaires), 1, 5)
print(notes.round(2))
```

Ne charger que des fichiers Joblib de confiance. Le pipeline final ne nécessite pas le modèle Google News pour prédire.

## Partie 2 — LSTM (à réaliser)

- Expérimentation des LSTM sur les commentaires Yelp.
- Adaptation à la classification multi-label des abstracts PubMed.
- Évaluation de la classification avec le F1-score macro.

## Technologies

Python, Pandas, NumPy, Scikit-learn, NLTK, Langdetect, Gensim, Matplotlib, Joblib, Jupyter et Git LFS.

## Auteur

Doaa SAMADI
Nina ALLAM
