"""
4.2 GenAI & LLM (Code) - Semantisches Clustering der SMS 

Ansatz:
  1. Embeddings – zwei Backends wählbar:
       "local"  - sentence-transformers/all-MiniLM-L6-v2 (kein API-Key nötig)
       "openai" - text-embedding-3-small (besser, benötigt OPENAI_API_KEY, zu setzen im .env File)
  2. Dimensionsreduktion: UMAP - 2D für Visualisierung und 50D für Clustering
  3. Clustering: HDBSCAN
  4. Ergebnis: Scatter-Plot + CSV mit Cluster-Zuweisung

"""

import os
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import hdbscan

DATA_PATH   = "SMSSpamCollection"
OUTPUT_DIR  = "output_llm"
N_CLUSTERS  = 10
BACKEND     = "local"   # "local" oder "openai"


def load_data():
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"])
    print(f"{len(df)} Nachrichten geladen")
    return df


def compute_embeddings(texts):
    """
    Lokales Modell (all-MiniLM-L6-v2):
      - Kein API-Key, ca. 90MB, gut für englische Kurztexte
      - 384 Dimensionen

    OpenAI (text-embedding-3-small):
      - State of the art für kurze Texte, 1536 Dimensionen
      - Benötigt OPENAI_API_KEY (im .env File zu setzen), minimale API-Kosten
    """
    cache_path = f"{OUTPUT_DIR}/embeddings.npy"
#    if os.path.exists(cache_path):
#        print("Embeddings aus embeddings.npy geladen")
#        return np.load(cache_path)

    if BACKEND == "openai":
        embeddings = _embed_openai(texts)
    else:
        embeddings = _embed_local(texts)

    np.save(cache_path, embeddings)
    return embeddings


def _embed_local(texts):
    from sentence_transformers import SentenceTransformer
    print("- Lokale Embeddings (all-MiniLM-L6-v2)")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model.encode(texts, batch_size=128, show_progress_bar=True,
                         normalize_embeddings=True).astype(np.float32)


def _embed_openai(texts):
    from openai import OpenAI
    load_dotenv(".env")
    client = OpenAI()
    print("- OpenAI embedings (text-embedding-3-small)")
    all_emb = []
    for i in range(0, len(texts), 500):
        batch = texts[i:i + 500]
        resp  = client.embeddings.create(input=batch, model="text-embedding-3-small")
        all_emb.extend([r.embedding for r in resp.data])
        print(f"  {min(i + 500, len(texts))}/{len(texts)}")
    return np.array(all_emb, dtype=np.float32)


def reduce_dimensions(embeddings):
    import umap
    print("- UMAP 50D (für Clustering)")
    emb_50 = umap.UMAP(n_components=50, n_neighbors=15, min_dist=0.0,
                        metric="cosine", random_state=42).fit_transform(embeddings)

    print("- UMAP 2D (für Visualisierung)")
    emb_2d = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                        metric="cosine", random_state=42).fit_transform(embeddings)

    return emb_50.astype(np.float32), emb_2d.astype(np.float32)


def cluster(embeddings):
    print("HDBSCAN Clustering...")
    clusterer = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, metric="euclidean")
    labels    = clusterer.fit_predict(embeddings)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    print(f"  - {n_clusters} Cluster gefunden, {n_noise} Rauschen-Punkte")
    return labels


def print_cluster_summary(df):
    print("\nCluster-Übersicht:")
    for cid in sorted(df["cluster"].unique()):
        sub  = df[df.cluster == cid]
        spam = (sub.label == "spam").mean()
        print(f"  Cluster {cid:2d}: {len(sub):4d} SMS, {spam*100:.0f}% SPAM")
        for _, row in sub.head(2).iterrows():
            print(f"    [{row.label}] {row.text[:80]}")


def visualize(df, emb_2d):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Plot 1: HAM vs. SPAM – zeigt die räumliche Trennung der beiden Klassen
    for label, color in [("ham", "steelblue"), ("spam", "tomato")]:
        mask = df["label"] == label
        axes[0].scatter(emb_2d[mask, 0], emb_2d[mask, 1],
                        color=color, s=6, alpha=0.4, label=label.upper())
    axes[0].set_title("HAM vs. SPAM")
    axes[0].set_xlabel("UMAP-1")
    axes[0].set_ylabel("UMAP-2")
    axes[0].legend(markerscale=2)

    # Plot 2: HDBSCAN Cluster – zeigt die gefundenen thematischen Gruppen
    clusters = sorted(c for c in df["cluster"].unique() if c != -1)
    colors   = plt.cm.tab20(np.linspace(0, 1, max(len(clusters), 1)))

    noise_mask = df["cluster"] == -1
    axes[1].scatter(emb_2d[noise_mask, 0], emb_2d[noise_mask, 1],
                    color="lightgray", s=6, alpha=0.3, label="Rauschen")
    for i, cid in enumerate(clusters):
        mask = df["cluster"] == cid
        axes[1].scatter(emb_2d[mask, 0], emb_2d[mask, 1],
                        color=colors[i], s=8, alpha=0.8, label=f"Cluster {cid}")

    axes[1].set_title("HDBSCAN Cluster")
    axes[1].set_xlabel("UMAP-1")
    axes[1].set_ylabel("UMAP-2")
    axes[1].legend(markerscale=2, fontsize=7, ncol=2)

    plt.suptitle("Semantisches Clustering der SMS (UMAP + HDBSCAN)", fontsize=13)
    plt.tight_layout()
    fig.savefig(f"{OUTPUT_DIR}/cluster_plot.png", dpi=150)
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df              = load_data()
    embeddings      = compute_embeddings(df["text"].tolist())
    emb_50, emb_2d  = reduce_dimensions(embeddings)

    df["cluster"] = cluster(emb_50)

    print_cluster_summary(df)
    visualize(df, emb_2d)

    df[["label", "cluster", "text"]].to_csv(f"{OUTPUT_DIR}/cluster_assignments.csv", index=False)
    print(f"\n Ergebnisse in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
