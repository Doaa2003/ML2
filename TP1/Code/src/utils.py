# Imports des bibliothèques

import re
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
from langdetect import detect, LangDetectException, DetectorFactory
from functools import lru_cache

DetectorFactory.seed = 42
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import TruncatedSVD
from gensim.models import Word2Vec
import multiprocessing
from time import perf_counter
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


# 1. Analyse exploratoire

def analyse_dataset(df):
    print("Dimensions :", df.shape)

    print("\nInformations :")
    df.info()

    print("\nValeurs manquantes :")
    print(df.isnull().sum())

    print("\nNombre de doublons :")
    print(df.duplicated().sum())


def analyse_target(df, target):
    print("Classes :", df[target].unique())

    print("\nEffectifs :")
    print(df[target].value_counts().sort_index())

    print("\nPourcentages :")
    print(df[target].value_counts(normalize=True).sort_index() * 100)

def plot_target(df, target):
    df[target].value_counts().sort_index().plot(
        kind="bar",
        color="steelblue"
    )

    plt.title("Distribution des classes")
    plt.xlabel(target)
    plt.ylabel("Nombre d'observations")
    plt.xticks(rotation=0)
    plt.show()




# 2. Prétraitement des données textuelles

LANG_MAPPING = {
    "en": "english", "fr": "french", "es": "spanish",
    "de": "german", "it": "italian", "pt": "portuguese",
    "nl": "dutch", "da": "danish", "hu": "hungarian",
    "tr": "turkish", "ro": "romanian"
}
NEGATIONS = {
    "en": {"no", "not", "nor", "never"},
    "fr": {"ne", "n", "pas", "jamais", "non", "ni", "sans", "plus"},
    "es": {"no", "ni", "nunca", "jamás", "sin"},
    "de": {"nicht", "kein", "keine", "keinen", "nie", "nein", "ohne"},
    "it": {"non", "no", "mai", "né", "senza"},
    "pt": {"não", "nem", "nunca", "jamais", "sem"},
    "nl": {"niet", "geen", "nooit", "nee", "zonder"},
    "da": {"ikke", "ingen", "aldrig", "nej", "uden"},
    "hu": {"nem", "ne", "sem", "soha", "nélkül"},
    "tr": {"hayır", "değil", "yok", "asla"},
    "ro": {"nu", "nici", "niciodată", "fără"}
}


def detect_language(text):
    if not isinstance(text, str) or not text.strip():
        return "unknown"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


@lru_cache(maxsize=None)
def language_stopwords(lang):
    nltk_lang = LANG_MAPPING.get(lang)
    if nltk_lang is None:
        return set()
    return set(stopwords.words(nltk_lang)) - NEGATIONS.get(lang, set())


def preprocess_text(text, lang=None):
    if not isinstance(text, str):
        return []
    if lang is None:
        lang = detect_language(text)

    text = text.lower()
    if lang == "en":
        text = text.replace("’", "'")
        text = text.replace("can't", "can not")
        text = text.replace("won't", "will not")
        text = text.replace("n't", " not")

    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in language_stopwords(lang)]

    # WordNet est un lemmatiseur anglais.
    if lang == "en":
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return tokens


# 3. Séparation des données

def split_data(X, y, test_size=0.2, sample_size=None, random_state=42):
    if sample_size is not None and sample_size < len(X):
        X, _, y, _ = train_test_split(
            X,
            y,
            train_size=sample_size,
            random_state=random_state,
            stratify=y
        )

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


# 4. Apprentissage et évaluation

def run_models(X_train, X_test, y_train, y_test,
               rf_estimators=100, mlp_max_iter=100, knn_neighbors=5,
               train_limit=15000):
    """Utilise un échantillon stratifié et des paramètres de calcul modérés.
    Le même échantillon stratifié est utilisé pour toutes les représentations.
    Le jeu de test est conservé intégralement.
    """
    if train_limit is not None:
        if train_limit <= 0:
            raise ValueError("train_limit doit être positif")
        if len(y_train) > train_limit:
            indices, _ = train_test_split(
                np.arange(len(y_train)), train_size=train_limit,
                stratify=np.asarray(y_train), random_state=42
            )
            X_train = X_train[indices]
            y_train = np.asarray(y_train)[indices]

    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=rf_estimators, max_depth=20, random_state=42, n_jobs=-1
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(100, 50), max_iter=mlp_max_iter,
            random_state=42
        ),
        "KNN": KNeighborsRegressor(
            n_neighbors=knn_neighbors, metric="cosine", n_jobs=-1
        )
    }

    print(f"Train modèles : {len(y_train)} | Test : {len(y_test)}", flush=True)
    results = []
    for name, model in models.items():
        print(f"Entraînement de {name}...", flush=True)
        start = perf_counter()
        model.fit(X_train, y_train)
        fit_time = perf_counter() - start
        y_pred = model.predict(X_test)
        elapsed = perf_counter() - start
        score = mean_absolute_error(y_test, y_pred)
        print(f"{name} : MAE = {score:.4f} | Train : {fit_time:.2f} s | Total : {elapsed:.2f} s", flush=True)
        results.append({
            "Model": name, "MAE": score,
            "Train time (s)": fit_time, "Total time (s)": elapsed
        })
    return pd.DataFrame(results)


# 5. Vectorisation Bag of Words

def vectorize_bow(X_train, X_test, min_df=10, max_features=4000):

    vectorizer = CountVectorizer(
        min_df=min_df,
        max_features=max_features
    )

    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    return X_train_bow, X_test_bow, vectorizer

def vectorize_tfidf(X_train, X_test, min_df=10, max_features=4000):

    vectorizer = TfidfVectorizer(
        min_df=min_df,
        max_features=max_features
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    return X_train_tfidf, X_test_tfidf, vectorizer


# 6. Analyse des représentations

def matrix_sparsity(X):
    total = X.shape[0] * X.shape[1]
    return (1 - X.nnz / total) * 100

def most_frequent_words(X, vectorizer, n=20):

    frequencies = np.asarray(X.sum(axis=0)).ravel()

    words = pd.DataFrame({
        "Word": vectorizer.get_feature_names_out(),
        "Frequency": frequencies
    })

    return words.sort_values(
        "Frequency", ascending=False
    ).head(n)

def get_best_features(selector, vectorizer, n=20):

    words = pd.DataFrame({
        "Word": vectorizer.get_feature_names_out(),
        "Chi2 Score": selector.scores_
    })

    return words.sort_values(
        "Chi2 Score", ascending=False
    ).head(n)

def select_features(X_train, X_test, y_train, k=1000):

    selector = SelectKBest(score_func=chi2, k=min(k, X_train.shape[1]))

    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)

    return X_train_selected, X_test_selected, selector

def reduce_dimensions(X_train, X_test, n_components=100):

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=42
    )

    X_train_svd = svd.fit_transform(X_train)
    X_test_svd = svd.transform(X_test)

    return X_train_svd, X_test_svd, svd

def print_top_words(model, feature_names, n_top_words):
    for topic_idx, topic in enumerate(model.components_):
        message = "Concept #%d: " % topic_idx
        message += " ".join([
            feature_names[i]
            for i in topic.argsort()[:-n_top_words - 1:-1]
        ])
        print(message)
    print()


# 7. Analyse du filtrage des mots rares

def analyse_min_df(X_train, values=(1, 2, 5, 10, 20, 30, 50)):
    results = []

    for min_df in values:
        vectorizer = CountVectorizer(min_df=min_df)
        vectorizer.fit(X_train)
        results.append({
            "min_df": min_df,
            "Vocabulary Size": len(vectorizer.vocabulary_)
        })

    return pd.DataFrame(results)


# 8. Visualisations

def plot_languages(df, n=8):
    counts = df["Language"].value_counts()
    top = counts.head(n).copy()
    if len(counts) > n:
        top.loc["Autres"] = counts.iloc[n:].sum()
    ax = top.sort_values().plot.barh(figsize=(7, 3.5), color="steelblue", logx=True)
    ax.set(title="Langues détectées", xlabel="Nombre de commentaires (échelle logarithmique)", ylabel="Langue")
    plt.tight_layout()
    plt.show()


def plot_text_lengths(df):
    before = df["Text"].str.split().str.len().mean()
    after = df["Tokens"].str.len().mean()
    ax = pd.Series({"Avant": before, "Après": after}).plot.bar(figsize=(5, 3), color="steelblue", rot=0)
    ax.set(title="Effet du prétraitement", ylabel="Nombre moyen de mots par commentaire")
    plt.tight_layout()
    plt.show()


def plot_words(table, score_col, title):
    ax = table.sort_values(score_col).plot.barh(x="Word", y=score_col, legend=False,
                                               figsize=(7, 5), color="steelblue")
    ax.set(title=title, xlabel=score_col, ylabel="Mot")
    plt.tight_layout()
    plt.show()


def plot_svd_variance(svd):
    values = np.cumsum(svd.explained_variance_ratio_) * 100
    plt.figure(figsize=(7, 3.5))
    plt.plot(np.arange(1, len(values) + 1), values)
    plt.xlabel("Nombre de composantes")
    plt.ylabel("Variance expliquée cumulée (%)")
    plt.title("Variance expliquée par TruncatedSVD")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.show()


def plot_comparison(table, title, ylabel="MAE (plus faible = meilleur)"):
    data = table.set_index("Model").drop(columns=["Difference"], errors="ignore")
    if not data.notna().any().any():
        print("Aucun résultat terminé à afficher.")
        return
    ax = data.plot.bar(figsize=(13, 5), rot=0)
    ax.set(title=title, xlabel="Modèle", ylabel=ylabel)
    ax.legend(title="Représentation", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.show()

# 9. Apprentissage de Word2Vec

def train_word2vec(
    corpus,
    vector_size=100,
    window=5,
    min_count=2,
    epochs=10,
    sg=0
):

    cores = multiprocessing.cpu_count()

    model = Word2Vec(
        sentences=corpus,
        vector_size=vector_size,
        sg=sg,
        window=window,
        min_count=min_count,
        workers=max(1, cores-1),
        epochs=epochs,
        seed=42
    )

    return model



# Vectorisation des documents par moyenne des embeddings

def word2vec_generator(corpus, model):

    embeddings = model.wv if hasattr(model, "wv") else model

    vectors = []

    for document in corpus:

        word_vectors = [
            embeddings[word]
            for word in document
            if word in embeddings
        ]

        if len(word_vectors) > 0:
            vector = np.mean(word_vectors, axis=0)
        else:
            vector = np.zeros(embeddings.vector_size)

        vectors.append(vector)

    return np.array(vectors)


def word2vec_tfidf_generator(corpus, model, vectorizer):

    embeddings = model.wv if hasattr(model, "wv") else model

    documents = [" ".join(tokens) for tokens in corpus]

    X_tfidf = vectorizer.transform(documents)
    vocabulary = vectorizer.get_feature_names_out()

    vectors = []

    for i in range(X_tfidf.shape[0]):

        row = X_tfidf[i]

        weighted_vector = np.zeros(embeddings.vector_size)
        total_weight = 0

        for idx, weight in zip(row.indices, row.data):

            word = vocabulary[idx]

            if word in embeddings:
                weighted_vector += weight * embeddings[word]
                total_weight += weight

        if total_weight > 0:
            weighted_vector /= total_weight

        vectors.append(weighted_vector)

    return np.array(vectors)


def plot_embeddings(model, groups):

    embeddings = model.wv if hasattr(model, "wv") else model

    words = []
    labels = []

    for label, group in groups.items():
        for word in group:
            if word in embeddings:
                words.append(word)
                labels.append(label)

    if len(words) < 2:
        print("Au moins deux mots présents dans le vocabulaire sont nécessaires pour la PCA.")
        return

    vectors = np.array([embeddings[word] for word in words])

    pca = PCA(n_components=2)
    coordinates = pca.fit_transform(vectors)

    plt.figure(figsize=(10, 7))

    labels = np.array(labels)

    for label in groups:
        mask = labels == label

        plt.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            label=label
        )

    for i, word in enumerate(words):
        plt.annotate(
            word,
            (coordinates[i, 0], coordinates[i, 1]),
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.title("Visualisation des embeddings Word2Vec")
    plt.xlabel("Composante principale 1")
    plt.ylabel("Composante principale 2")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.show()

# 10. Pipeline final

class Word2VecTfidfTransformer(TransformerMixin, BaseEstimator):

    def __init__(self, vector_size=100, window=5,
                 min_count=2, epochs=10):

        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs

    def fit(self, X, y=None):

        corpus = [preprocess_text(text) for text in X]

        # Entraînement de Word2Vec
        self.model_ = train_word2vec(
            corpus,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            epochs=self.epochs
        )

        # Apprentissage des poids TF-IDF
        self.tfidf_ = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False
        )

        self.tfidf_.fit(
            [" ".join(tokens) for tokens in corpus]
        )

        return self

    def transform(self, X):

        corpus = [preprocess_text(text) for text in X]

        return word2vec_tfidf_generator(
            corpus,
            self.model_,
            self.tfidf_
        )

def create_final_pipeline():

    pipeline = Pipeline([

        ("vectorization", Word2VecTfidfTransformer(
            vector_size=100,
            window=5,
            min_count=2,
            epochs=10
        )),

        ("regressor", MLPRegressor(
            hidden_layer_sizes=(100, 50),
            max_iter=100,
            random_state=42
        ))

    ])

    return pipeline

# Préparation des séquences pour le LSTM

def to_sequence(index, text):
    return [index[word] for word in text if word in index]

def pad_token_sequences(sequences, max_length):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    return pad_sequences(
        sequences,
        maxlen=max_length,
        padding="post",
        truncating="pre",
        value=0
    )

def build_embedding_matrix(embeddings, word2idx):
    matrix = np.zeros(
        (len(word2idx) + 1, embeddings.vector_size),
        dtype=np.float32
    )

    for word, idx in word2idx.items():
        matrix[idx] = embeddings[word]

    return matrix