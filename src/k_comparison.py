"""Why can the Elbow Method and the Silhouette Score suggest different K?

These checks measure how much each suggestion depends on our settings.
"""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src import config
from src.clustering import train_kmeans
from src.evaluation import evaluate_k, find_elbow


def elbow_range_sensitivity(X, max_values=range(7, 16)):
    """Elbow K obtained when the tested range is 2..max_k."""
    results = evaluate_k(X, range(2, max(max_values) + 1))
    return pd.DataFrame([{"largest_k_tested": m, "elbow_k": find_elbow(results[results["k"] <= m])}
                         for m in max_values])


def silhouette_seed_stability(X, seeds=range(20)):
    """How often each K has the best silhouette score across random seeds."""
    winners = []
    for seed in seeds:
        scores = {k: silhouette_score(X, KMeans(k, n_init=config.N_INIT, random_state=seed).fit(X).labels_)
                  for k in config.K_RANGE}
        winners.append(max(scores, key=scores.get))
    counts = pd.Series(winners).value_counts()
    return pd.DataFrame({"best_k": counts.index, "number_of_seeds": counts.to_numpy()})


def membership_table(X, labelled, small_k):
    """Cross-table: groups of the smaller model against the final clusters."""
    labels = train_kmeans(X, small_k).labels_ + 1
    return pd.crosstab(pd.Series(labels, name=f"group_when_K={small_k}"),
                       pd.Series(labelled["Cluster"].to_numpy(), name="final_cluster"))
