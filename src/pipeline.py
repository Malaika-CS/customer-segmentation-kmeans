"""Runs every step in order. Used by both main.py and app.py."""
from src import business_analysis, config, evaluation, k_comparison, pca_analysis, preprocessing
from src.clustering import final_clustering


def run_pipeline():
    raw = preprocessing.load_data()
    df, quality = preprocessing.clean_data(raw)
    X, scaler = preprocessing.scale_features(df)

    results = evaluation.evaluate_k(X)
    best_k = evaluation.select_k(results)
    model, labelled, centres = final_clustering(df, X, scaler, best_k)
    samples = evaluation.silhouette_by_cluster(X, labelled["Cluster"].to_numpy())

    return {
        "raw": raw, "data": df, "quality": quality,
        "inspection": preprocessing.inspect_data(raw),
        "X": X, "scaler": scaler, "results": results,
        "elbow_k": evaluation.find_elbow(results), "best_k": best_k,
        "range_check": k_comparison.elbow_range_sensitivity(X),
        "seed_check": k_comparison.silhouette_seed_stability(X),
        "membership": k_comparison.membership_table(X, labelled, evaluation.find_elbow(results)),
        "model": model, "labelled": labelled, "centres": centres,
        "silhouette": samples["silhouette"].mean(), "samples": samples,
        "pca": pca_analysis.apply_pca(X, centres),
        "profiles": business_analysis.build_profiles(labelled),
        "comparison": evaluation.compare_feature_sets(df),
        "features": config.FEATURES,
    }
