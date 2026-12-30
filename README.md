# ML2 - TP1 : Traitement de données textuelles

**Master 2 Data Science - Université Lyon 1 (2026-2027)**

**Réalisé par :** Doaa SAMADI et Nina ALLAM  
**Enseignant :** Haytham Elghazel

## Objectif du TP

Ce TP permet de comparer différentes méthodes de représentation
et d'apprentissage sur des données textuelles :

- **Yelp** : prédire la note d'un commentaire entre 1 et 5.
- **PubMed** : prédire les catégories d'un article scientifique
  à partir de son résumé (14 labels possibles).

## Organisation du projet

Les fichiers du TP sont organisés de la manière suivante :

```text
TP1/
└── Code/
    ├── notebook/
    │   ├── Word2Vec_creation.ipynb
    │   ├── partie1_SVD.ipynb
    │   ├── partie1_word2vec.ipynb
    │   ├── partie2_LSTM_Yelp.ipynb
    │   └── partie2_PubMed.ipynb
    ├── src/
    │   └── utils.py
    ├── data/
    └── models/
```

- `notebook/` : notebooks du TP.
- `src/` : fonctions réutilisables importées par les notebooks.
- `data/` : jeux de données et résultats CSV.
- `models/` : modèles entraînés et paramètres sauvegardés.

## Installation et exécution

Depuis le dossier `Code/` (dans `TP1/` pour le dépôt Git), avec Python 3.10.12 :

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib nltk scikit-learn gensim langdetect tensorflow joblib notebook
cd notebook
jupyter notebook
```

## Données nécessaires

Les fichiers `yelp-text-by-stars.csv` et `PubMed-multi-label-dataset.csv` sont dans `data/`.

**Google Word2Vec** (1,7 Go) est absent du ZIP. Après téléchargement,
le fichier `word2vec-google-news-300.gz` doit être placé dans le dossier
`TP1/Code/models/` sans être décompressé.

Pour télécharger le modèle et le placer automatiquement dans ce dossier,
exécutez la cellule suivante dans `partie1_word2vec.ipynb` avant son
chargement. Le notebook `partie2_LSTM_Yelp.ipynb` réutilise le même fichier.

```python
from pathlib import Path
import shutil
import gensim.downloader as api

path = Path("../models/word2vec-google-news-300.gz")
path.parent.mkdir(exist_ok=True)
if not path.is_file():
    shutil.copyfile(api.load("word2vec-google-news-300", return_path=True), path)
```

## Ordre d'exécution

1. `partie1_SVD.ipynb` — Prétraitement, BoW, TF-IDF, Chi² et SVD.
2. `partie1_word2vec.ipynb` — Word2Vec Yelp et Google, comparaison et pipeline.
3. `partie2_LSTM_Yelp.ipynb` — LSTM Yelp et Google, bonus en section 3.
4. `partie2_PubMed.ipynb` — Classification multi-label, indépendante de Yelp.

## Travail réalisé

### Partie 1 - Yelp

Nous avons comparé huit représentations avec Random Forest, MLP et KNN.
Le pipeline reprend BoW + MLP, le meilleur des 24 essais selon la MAE.

### Partie 2 - LSTM

Sur Yelp, nous comparons les embeddings Yelp et Google. Sur PubMed, nous
entraînons Word2Vec sur les résumés et ajustons un seuil par catégorie sur la validation.

**Bonus** — Nous comparons trois architectures avec Word2Vec Yelp et réutilisons
les 100 variables extraites du LSTM simple avec les trois modèles classiques.

## Résultats

### Yelp - Régression

| Modèle                                   |        MAE |
| ---------------------------------------- | ---------: |
| MLP - BoW (prédictions brutes)           |     0,6040 |
| Pipeline MLP - BoW (prédictions bornées) |     0,5838 |
| LSTM - Google Word2Vec                   |     0,5058 |
| LSTM - Word2Vec Yelp                     |     0,4920 |
| BiLSTM - Word2Vec Yelp                   |     0,5084 |
| **Stacked BiLSTM - Word2Vec Yelp**       | **0,4780** |

Les modèles utilisent les mêmes 9 474 avis de test. Les prédictions des LSTM
et du pipeline sont bornées entre 1 et 5 pour l’évaluation.

Avec les variables du LSTM, Random Forest obtient la meilleure MAE des
27 essais classiques (0,5485), devant KNN (0,5601) et le MLP (0,5851).

### PubMed - Classification multi-label

| Modèle                         | F1-score macro |
| ------------------------------ | -------------: |
| LSTM avec seuil de 0,5         |         0,7202 |
| **LSTM avec seuils optimisés** |     **0,7543** |

## Conclusion

Le Stacked BiLSTM obtient la plus faible MAE sur Yelp. Sur PubMed,
l’ajustement des seuils améliore le F1 macro de 3,41 points sans réentraînement.