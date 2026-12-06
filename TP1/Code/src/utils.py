# Imports des bibliothèques

import re
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import TruncatedSVD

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

def preprocess_text(
    text,
    stop_words=set(stopwords.words("english")) - {"no", "not", "nor"},
    lemmatizer=WordNetLemmatizer()
):

    # Transformation en minuscules
    text = text.lower()

    # Conservation des négations
    text = text.replace("’", "'")
    text = text.replace("can't", "can not")
    text = text.replace("won't", "will not")
    text = text.replace("n't", " not")

    # Suppression de la ponctuation
    text = re.sub(r"[^\w\s]", " ", text)

    # Tokenisation
    tokens = text.split()

    # Suppression des stop words
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatisation
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return tokens


# 3. Séparation des données

def split_data(X, y, test_size=0.2):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )


# 4. Apprentissage et évaluation

def run_models(X_train, X_test, y_train, y_test):

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "MLP": MLPClassifier(
            hidden_layer_sizes=(100, 50),
            max_iter=300,
            random_state=42
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            metric="cosine",
            n_jobs=-1
        )
    }

    results = []

    for name, model in models.items():

        # Entraînement
        model.fit(X_train, y_train)

        # Prédiction
        y_pred = model.predict(X_test)

        # Evaluation
        score = f1_score(
            y_test,
            y_pred,
            average="macro",
            zero_division=0
        )

        results.append({
            "Model": name,
            "F1 Macro": score
        })

    return pd.DataFrame(results)


# 5. Vectorisation Bag of Words

def vectorize_bow(X_train, X_test, min_df=1):

    vectorizer = CountVectorizer(min_df=min_df)

    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    return X_train_bow, X_test_bow, vectorizer

def vectorize_tfidf(X_train, X_test, min_df=1):

    vectorizer = TfidfVectorizer(min_df=min_df)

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

def select_features(X_train, X_test, y_train, k=5000):

    selector = SelectKBest(score_func=chi2, k=k)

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
