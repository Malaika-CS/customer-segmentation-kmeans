"""K-Means clustering (the main algorithm of the project)."""
import numpy as np
from sklearn.cluster import KMeans

from src import config


def train_kmeans(X, k):
    """Fit K-Means with k clusters using reproducible settings."""
    model = KMeans(n_clusters=k, init="k-means++", n_init=config.N_INIT,
                   random_state=config.RANDOM_STATE)
    return model.fit(X)


def final_clustering(df, X, scaler, k):
    """Train the final model and give clusters a stable, readable numbering.

    K-Means numbers its clusters arbitrarily, so they are renumbered 1..k in
    order of average income and then average spending score.
    """
    model = train_kmeans(X, k)
    centres = scaler.inverse_transform(model.cluster_centers_)
    income = config.FEATURES.index(config.INCOME)
    spending = config.FEATURES.index(config.SPENDING)
    order = np.lexsort((centres[:, spending], centres[:, income]))
    new_id = {old: new for new, old in enumerate(order, start=1)}

    labelled = df.copy()
    labelled["Cluster"] = [new_id[label] for label in model.labels_]
    return model, labelled, model.cluster_centers_[order]
