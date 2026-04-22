"""
Klassisches ML & Data Science
Aufgaben 4.1.1 bis 4.1.4
"""

import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.util import ngrams
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

nltk.download("stopwords", quiet=True)

DATA_PATH  = "SMSSpamCollection"
OUTPUT_DIR = "output_ml"
TOP_N      = 20

STOP_WORDS = set(stopwords.words("english"))


def load_data():
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"])
    df["tokens"] = df["text"].apply(tokenize)
    print(f"Datensatz: {len(df)} Nachrichten – {df['label'].value_counts().to_dict()}")
    return df


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]


def top_words(df):
    print("\n── 4.1.1  Häufigste Wörter ───────────────────────────────────────────")
    all_words = Counter(w for tokens in df["tokens"] for w in tokens)
    top = all_words.most_common(TOP_N)
    words, counts = zip(*top)

    print(f"Top {TOP_N}:", list(words[:10]))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(words[::-1], counts[::-1], color="steelblue")
    ax.set_xlabel("Häufigkeit")
    ax.set_title(f"Top {TOP_N} häufigste Wörter (gesamt)")
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/top_words.png", dpi=150)
    plt.close()


def ham_vs_spam_words(df):
    print("\n── 4.1.2  HAM vs. SPAM ───────────────────────────────────────────────")
    ham_words  = Counter(w for tokens in df[df.label == "ham"]["tokens"]  for w in tokens)
    spam_words = Counter(w for tokens in df[df.label == "spam"]["tokens"] for w in tokens)

    ham_total  = sum(ham_words.values())
    spam_total = sum(spam_words.values())

    # Plot 1: Absolute Häufigkeit je Klasse
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for ax, words_list, color, title in [
        (axes[0], spam_words.most_common(TOP_N), "salmon",         "Top Wörter – SPAM"),
        (axes[1], ham_words.most_common(TOP_N),  "mediumseagreen", "Top Wörter – HAM"),
    ]:
        ws, cs = zip(*words_list)
        ax.barh(ws[::-1], cs[::-1], color=color)
        ax.set_xlabel("Häufigkeit")
        ax.set_title(title)
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/words_ham_vs_spam.png", dpi=150)
    plt.close()

    # Plot 2: Ratio-Analyse – welche Wörter sind überproportional typisch für SPAM bzw. HAM
    # Normiert auf Korpusgröße, damit die Klassenungleichheit (87/13) nicht verzerrt
    spam_ratio = {
        w: (spam_words[w] / spam_total) / (ham_words.get(w, 1) / ham_total)
        for w in spam_words if spam_words[w] >= 5
    }
    ham_ratio = {
        w: (ham_words[w] / ham_total) / (spam_words.get(w, 1) / spam_total)
        for w in ham_words if ham_words[w] >= 5
    }

    top_spam = sorted(spam_ratio, key=spam_ratio.get, reverse=True)[:TOP_N]
    top_ham  = sorted(ham_ratio,  key=ham_ratio.get,  reverse=True)[:TOP_N]

    print("Typisch für SPAM:", top_spam[:10])
    print("Typisch für HAM: ", top_ham[:10])

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    for ax, words_list, ratio_dict, color, title in [
        (axes[0], top_spam, spam_ratio, "salmon",         "Charakteristisch für SPAM (Ratio)"),
        (axes[1], top_ham,  ham_ratio,  "mediumseagreen", "Charakteristisch für HAM (Ratio)"),
    ]:
        vals = [ratio_dict[w] for w in words_list]
        ax.barh(words_list[::-1], vals[::-1], color=color)
        ax.set_xlabel("Relatives Übergewicht gegenüber anderer Klasse")
        ax.set_title(title)
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/words_distinctive_ratio.png", dpi=150)
    plt.close()


def ngram_analysis(df):
    print("\n── 4.1.3  N-Gramme ───────────────────────────────────────────────────")
    for n, label in [(2, "Bigrams"), (3, "Trigrams")]:
        counter = Counter(
            gram
            for tokens in df["tokens"]
            for gram in ngrams(tokens, n)
        )
        top = counter.most_common(15)
        phrases, counts = zip(*top)
        phrase_str = [" ".join(p) for p in phrases]

        print(f"\nTop {label}:")
        for ph, c in zip(phrase_str, counts):
            print(f"  {ph:<30} {c}")

        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(phrase_str[::-1], list(counts)[::-1], color="mediumpurple")
        ax.set_xlabel("Häufigkeit")
        ax.set_title(f"Top 15 {label}")
        plt.tight_layout()
        fig.savefig(f"{OUTPUT_DIR}/{label.lower()}.png", dpi=150)
        plt.close()


def classification(df):
    print("\n── 4.1.4  Klassifikation ─────────────────────────────────────────────")

    X = df["text"]
    y = (df["label"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10_000,
                                  sublinear_tf=True, min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    model = LogisticRegression(C=5, max_iter=1000,class_weight="balanced")
    model.fit(X_train_vec, y_train)

    y_prob = model.predict_proba(X_test_vec)[:, 1]
    y_pred = (y_prob > 0.45).astype(int)
    print(classification_report(y_test, y_pred, target_names=["HAM", "SPAM"]))

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["HAM", "SPAM"], ax=ax, colorbar=False
    )
    ax.set_title("Konfusionsmatrix – Logistic Regression")
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=150)
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_data()
    top_words(df)
    ham_vs_spam_words(df)
    ngram_analysis(df)
    classification(df)
    print(f"\nAlle Plots gespeichert in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
