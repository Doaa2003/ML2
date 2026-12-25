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
    ├── src/
    │   ├── partie1_SVD.ipynb
    │   ├── partie1_word2vec.ipynb
    │   ├── partie2_LSTM_Yelp.ipynb
    │   ├── partie2_PubMed.ipynb
    │   └── utils.py
    ├── data/
    └── models/
```

- `src/` : notebooks et fonctions réutilisables.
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
cd TP1/Code/src
jupyter notebook
```

Exécuter les quatre notebooks dans l'ordre indiqué dans
l'arborescence. Le modèle Google Word2Vec est volumineux
(environ 1,7 Go).

## Travail réalisé

### Partie 1 - Yelp (Doaa)

Nous avons comparé plusieurs représentations (BoW, TF-IDF,
SVD, Word2Vec) avec trois modèles de régression :
Random Forest, MLP et KNN.

Un pipeline final MLP a ensuite été sauvegardé.

### Partie 2 - LSTM (Nina)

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
| MLP - Word2Vec Yelp | 0.6639 |
| Pipeline final MLP - Word2Vec Yelp + TF-IDF | 0.6106 |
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