"""Elbow Method and Silhouette Score."""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples, silhouette_score

from src import config
from src.clustering import train_kmeans
from src.preprocessing import scale_features


def evaluate_k(X, k_values=config.K_RANGE):
    """Train one model per K and record inertia and mean silhouette score."""
    rows = []
    for k in k_values:
        model = train_kmeans(X, k)
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(X, model.labels_)})
    return pd.DataFrame(rows)


def find_elbow(results):
    """Find the elbow: the point farthest from the line joining the curve ends.

    Both axes are first rescaled to 0-1 so that neither one dominates.
    """
    x = results["k"].to_numpy(dtype=float)
    y = results["inertia"].to_numpy(dtype=float)
    x = (x - x.min()) / (x.max() - x.min())
    y = (y - y.min()) / (y.max() - y.min())
    # The line runs from (0, 1) to (1, 0), i.e. x + y - 1 = 0.
    distance = np.abs(x + y - 1) / np.sqrt(2)
    return int(results["k"].iloc[distance.argmax()])


def select_k(results):
    """Selection rule: the K with the highest mean silhouette score."""
    return int(results.loc[results["silhouette"].idxmax(), "k"])


def silhouette_by_cluster(X, labels):
    """Silhouette value of every customer together with the cluster label."""
    return pd.DataFrame({"cluster": labels, "silhouette": silhouette_samples(X, labels)})


def compare_feature_sets(df):
    """Experiment: 3 features versus the common 2-feature (income, spending) setup."""
    rows = []
    for name, features in [("Age + Income + Spending", config.FEATURES),
                           ("Income + Spending", [config.INCOME, config.SPENDING])]:
        X, _ = scale_features(df, features)
        results = evaluate_k(X)
        k = select_k(results)
        rows.append({"feature_set": name, "best_k": k,
                     "silhouette": results.set_index("k").loc[k, "silhouette"]})
    return pd.DataFrame(rows)
