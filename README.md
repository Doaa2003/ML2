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

Les notebooks fournis par le professeur sont conservés comme références.

## Installation et exécution

Depuis la racine du dépôt, avec Python 3.12 et Git LFS installés :

```bash
git lfs pull
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
cd TP1/Code/notebook
jupyter notebook
```

e readmeLes notebooks configurent automatiquement le chemin d'import vers `src/`
ainsi que les chemins relatifs vers `data/` et `models/`. Les notebooks
principaux sont `partie1_SVD.ipynb`, `partie1_word2vec.ipynb` et
`partie2_PubMed.ipynb`. `partie2_LSTM_Yelp.ipynb` est une comparaison
complémentaire sur Yelp et `Word2Vec_creation.ipynb` illustre l'entraînement
de Word2Vec. Le modèle Google Word2Vec est volumineux (environ 1,7 Go).

## Travail réalisé

### Partie 1 - Yelp

Nous avons comparé les représentations BoW, TF-IDF, TF-IDF + Chi²,
TF-IDF + SVD et Word2Vec avec trois modèles de régression :
Random Forest, MLP et KNN. Les modèles classiques sont entraînés sur
l'ensemble des 37 896 commentaires du train.

La meilleure configuration comparée est MLP + BoW (MAE 0.6040).
Le pipeline sauvegardé utilise cette même configuration. Il obtient une
MAE de 0.5838 après bornage des prédictions entre 1 et 5 ; ce score borné
n'est pas directement comparable au score de comparaison non borné.

### Partie 2 - LSTM

Sur Yelp, nous avons entraîné deux LSTM en utilisant les
embeddings Word2Vec Yelp et Google afin de prendre en
compte l'ordre des mots.

Sur PubMed, nous avons entraîné un Word2Vec sur les résumés,
puis un LSTM prédisant 14 catégories.

Nous avons également optimisé les seuils de décision sur le
jeu de validation.

## Résultats

### Yelp - Régression

| Modèle | MAE |
|---|---:|
| MLP - BoW (comparaison Partie 1) | 0.6040 |
| Pipeline final MLP - BoW (prédictions bornées) | 0.5838 |
| LSTM - Google Word2Vec | 0.5101 |
| **LSTM - Word2Vec Yelp** | **0.5014** |

Le LSTM Yelp obtient la plus faible MAE.

Les modèles classiques ont toutefois été comparés sur un
sous-ensemble de 15 000 observations, contrairement aux LSTM.

Le pipeline final utilise la variante pondérée par TF-IDF,
même si la moyenne simple est légèrement meilleure dans
le comparatif initial.

### PubMed - Classification multi-label

| Modèle | F1-score macro |
|---|---:|
| LSTM avec seuil de 0,5 | 0.7276 |
| **LSTM avec seuils optimisés** | **0.7542** |

L'optimisation des seuils améliore le F1-score macro de
2,66 points, notamment pour les catégories minoritaires.

## Conclusion

Les LSTM obtiennent les meilleures performances observées
sur Yelp.

Sur PubMed, l'adaptation des seuils permet d'améliorer
les prédictions sans réentraîner le réseau.
