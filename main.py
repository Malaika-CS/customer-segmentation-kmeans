"""Run the whole project:  python main.py"""
import json

import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import joblib

from src import config, visualization
from src.business_analysis import key_insights
from src.pipeline import run_pipeline


def main():
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    config.VIS_DIR.mkdir(exist_ok=True)
    r = run_pipeline()

    print("=== A. Dataset inspection ===")
    print(r["raw"].head().to_string(index=False))
    print(r["inspection"].to_string())
    print("\n=== B. Data quality ===")
    print(r["quality"])
    print(r["data"][config.FEATURES].describe().round(2).to_string())
    print("\n=== E/F. Elbow and Silhouette ===")
    print(r["results"].round(4).to_string(index=False))
    print(f"Elbow K = {r['elbow_k']}, best silhouette K = {r['best_k']} (selected)")
    print(f"\n=== G. Final model: K = {r['best_k']}, silhouette = {r['silhouette']:.4f}, "
          f"inertia = {r['model'].inertia_:.2f} ===")
    print(r["profiles"].drop(columns=["actions", "characteristics"]).round(2).to_string(index=False))
    pca = r["pca"]
    print("\n=== H. PCA ===")
    print("Explained variance:", pca["variance"].round(4), "total:", round(pca["variance"].sum(), 4))
    print(pca["loadings"].round(3).to_string())
    print("\n=== Feature set experiment ===")
    print(r["comparison"].round(4).to_string(index=False))
    print("\n=== I. Key insights ===")
    print("\n".join(key_insights(r["profiles"])))

    print("\n=== Elbow vs Silhouette checks ===")
    print(r["range_check"].to_string(index=False))
    print(r["seed_check"].to_string(index=False))
    print(r["membership"].to_string())

    out = config.OUTPUT_DIR
    r["range_check"].to_csv(out / "elbow_range_check.csv", index=False)
    r["seed_check"].to_csv(out / "silhouette_seed_check.csv", index=False)
    r["membership"].to_csv(out / "membership_elbow_vs_final.csv")
    r["labelled"].to_csv(out / "clustered_customers.csv", index=False)
    r["results"].to_csv(out / "k_evaluation.csv", index=False)
    r["profiles"].to_csv(out / "segment_profiles.csv", index=False)
    r["comparison"].to_csv(out / "feature_set_comparison.csv", index=False)
    pca["loadings"].to_csv(out / "pca_loadings.csv")
    joblib.dump({"scaler": r["scaler"], "model": r["model"], "features": r["features"]},
                out / "kmeans_model.joblib")
    summary = {"customers": len(r["data"]), "selected_k": r["best_k"], "elbow_k": r["elbow_k"],
               "silhouette": float(r["silhouette"]), "inertia": float(r["model"].inertia_),
               "pca_variance": [float(v) for v in pca["variance"]], "quality": r["quality"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for name, figure in visualization.all_figures(r).items():
        figure.savefig(config.VIS_DIR / f"{name}.png", dpi=160)
        plt.close(figure)
    for name, figure in visualization.equations().items():
        figure.savefig(config.VIS_DIR / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
        plt.close(figure)
    print(f"\nDone. Results are in '{out.name}/' and charts in '{config.VIS_DIR.name}/'.")


if __name__ == "__main__":
    main()
