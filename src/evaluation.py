import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score


def evaluate_clustering(X, labels):
    if len(labels) != len(X):
        raise ValueError("Quantidade de amostras e rótulos incompatível.")

    n_clusters = len(np.unique(labels))
    scores = {"Silhouette": np.nan, "Davies-Bouldin": np.nan, "Calinski-Harabasz": np.nan}
    if 2 <= n_clusters < len(X):
        scores = {
            "Silhouette": silhouette_score(X, labels),
            "Davies-Bouldin": davies_bouldin_score(X, labels),
            "Calinski-Harabasz": calinski_harabasz_score(X, labels),
        }
    return {**scores, "Clusters encontrados": n_clusters}
