"""All charts. Every function returns a Matplotlib figure."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src import config

PRIMARY, ACCENT = "#3B5BDB", "#F76707"
INK, MUTED, GRID = "#1B2437", "#6B7488", "#E7EAF1"
PALETTE = ["#3B5BDB", "#F59F00", "#0CA678", "#D6336C", "#7048E8", "#1098AD",
           "#E8590C", "#495057", "#5C940D", "#862E9C"]
MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*"]

BG = "white"


def set_theme(dark=False):
    """Light theme for the report and slides, dark theme for the dashboard."""
    global BG, INK, MUTED, GRID, PRIMARY, ACCENT
    BG, INK, MUTED, GRID = (("#121A2F", "#EEF2FF", "#9AA6C3", "#27324F") if dark
                            else ("white", "#1B2437", "#6B7488", "#E7EAF1"))
    PRIMARY, ACCENT = ("#6C8CFF", "#FF9F43") if dark else ("#3B5BDB", "#F76707")
    pane = "#17213A" if dark else "#F7F8FB"
    sns.set_theme(style="white", rc={
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlesize": 14, "axes.titlelocation": "left",
        "axes.titlepad": 14, "axes.labelsize": 10.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.9, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "legend.labelcolor": INK, "axes3d.xaxis.panecolor": pane,
        "axes3d.yaxis.panecolor": pane, "axes3d.zaxis.panecolor": pane,
    })


set_theme()


def _figure(width=8, height=4.8, grid="y"):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    if grid:
        ax.grid(True, axis=grid)
    return fig, ax


def distribution(df, column, title):
    fig, ax = _figure()
    sns.histplot(df[column], bins=15, color=PRIMARY, alpha=0.85, edgecolor=BG, linewidth=2, ax=ax)
    ax.bar_label(ax.containers[0], labels=[f"{int(h)}" if h else "" for h in ax.containers[0].datavalues],
                 fontsize=9, color=INK, padding=2, zorder=5, bbox={"fc": BG, "ec": "none", "pad": 0.5})
    ax.axvline(df[column].mean(), color=ACCENT, lw=2, ls="--", label=f"Mean = {df[column].mean():.1f}")
    ax.axvline(df[column].median(), color=INK, lw=1.5, ls=":", label=f"Median = {df[column].median():.1f}")
    ax.set(title=title, xlabel=column, ylabel="Number of customers")
    ax.margins(y=0.28)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    return fig


def income_vs_spending(df):
    fig, ax = _figure(grid="both")
    ax.scatter(df[config.INCOME], df[config.SPENDING], s=70, color=PRIMARY, alpha=0.75,
               edgecolor=BG, linewidth=1)
    ax.axvline(df[config.INCOME].mean(), color=ACCENT, ls="--", lw=1.2, label="Average values")
    ax.axhline(df[config.SPENDING].mean(), color=ACCENT, ls="--", lw=1.2)
    ax.set(title="Annual Income vs Spending Score", xlabel=config.INCOME, ylabel=config.SPENDING)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1))
    return fig


def correlation(df):
    fig, ax = _figure(6.5, 4.8, grid=None)
    names = ["Age", "Income", "Spending"]
    sns.heatmap(df[config.FEATURES].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                ax=ax, xticklabels=names, yticklabels=names, linewidths=4, linecolor=BG, square=True)
    ax.set_title("Correlation Between Features")
    ax.tick_params(length=0)
    return fig


def gender_counts(df):
    fig, ax = _figure(6, 4.5, grid=None)
    counts = df[config.GENDER].value_counts()
    ax.pie(counts.values, labels=[f"{n}\n{v} ({v / counts.sum():.0%})" for n, v in counts.items()],
           colors=[PRIMARY, ACCENT], startangle=90, wedgeprops={"width": 0.35, "edgecolor": "white", "linewidth": 3})
    ax.text(0, 0, f"{counts.sum()}\ncustomers", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_title("Customers by Gender")
    return fig


def _k_line(results, column, chosen, title, ylabel, label, number):
    fig, ax = _figure()
    x, y = results["k"], results[column]
    bottom = y.min() - 0.12 * (y.max() - y.min())
    ax.fill_between(x, y, bottom, color=PRIMARY, alpha=0.08)
    ax.plot(x, y, marker="o", ms=8, mfc=BG, mew=2.2, lw=2.6, color=PRIMARY)
    for k, value in zip(x, y):
        ax.annotate(number.format(value), (k, value), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    ax.axvline(chosen, color=ACCENT, ls="--", lw=1.4, label=f"{label} K = {chosen}")
    ax.scatter([chosen], y[x == chosen], s=170, color=ACCENT, edgecolor=BG, linewidth=2, zorder=4)
    ax.set(title=title, xlabel="Number of clusters (K)", ylabel=ylabel, xticks=x)
    ax.set_ylim(bottom, y.max() + 0.15 * (y.max() - y.min()))
    ax.legend(frameon=False)
    return fig


def elbow(results, elbow_k):
    return _k_line(results, "inertia", elbow_k, "Elbow Method", "Inertia (WCSS)", "Elbow at", "{:.0f}")


def silhouette_scores(results, best_k):
    return _k_line(results, "silhouette", best_k, "Mean Silhouette Score by K",
                   "Silhouette score", "Highest at", "{:.3f}")


def silhouette_plot(samples):
    fig, ax = _figure(8, 5.5, grid="x")
    start = 0
    for i, (cluster, group) in enumerate(samples.groupby("cluster")):
        values = group["silhouette"].sort_values()
        ax.barh(range(start, start + len(values)), values, height=1, color=PALETTE[i], linewidth=0)
        ax.text(-0.12, start + len(values) / 2, f"C{cluster}", va="center", color=PALETTE[i], fontweight="bold")
        start += len(values) + 5
    mean = samples["silhouette"].mean()
    ax.axvline(mean, color=INK, ls="--", label=f"Mean = {mean:.3f}")
    ax.set(title="Silhouette Value of Each Customer", xlabel="Silhouette value", yticks=[])
    ax.set_xlim(left=-0.15)
    ax.legend(frameon=False, loc="lower right")
    return fig


def _cluster_scatter(ax, x, y, labels, names):
    for i, cluster in enumerate(sorted(names)):
        mask = labels == cluster
        ax.scatter(x[mask], y[mask], s=68, color=PALETTE[i], marker=MARKERS[i], alpha=0.85,
                   edgecolor=BG, linewidth=0.8, label=f"C{cluster}: {names[cluster]}")


def _centres(ax, xs, ys):
    for i, (x, y) in enumerate(zip(xs, ys)):
        ax.scatter(x, y, s=330, c=BG, edgecolor=PALETTE[i], linewidth=2.5, zorder=3)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontweight="bold", zorder=4)


def clusters_income_spending(labelled, profiles):
    fig, ax = _figure(9, 6.2, grid="both")
    names = dict(zip(profiles["cluster"], profiles["segment"]))
    _cluster_scatter(ax, labelled[config.INCOME].to_numpy(), labelled[config.SPENDING].to_numpy(),
                     labelled["Cluster"].to_numpy(), names)
    ax.set(title="Clusters: Income vs Spending Score", xlabel=config.INCOME, ylabel=config.SPENDING)
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    return fig


def pca_clusters(pca, labelled, profiles):
    fig, ax = _figure(9, 6.2, grid="both")
    names = dict(zip(profiles["cluster"], profiles["segment"]))
    points, centres, variance = pca["points"], pca["centres"], pca["variance"]
    _cluster_scatter(ax, points[:, 0], points[:, 1], labelled["Cluster"].to_numpy(), names)
    _centres(ax, centres[:, 0], centres[:, 1])
    ax.set(title=f"PCA View of Clusters ({variance.sum():.1%} of variance retained)",
           xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})")
    fig.legend(loc="outside lower center", ncol=2, frameon=False)
    return fig


def pca_variance(pca):
    fig, ax = _figure(6, 4.5, grid=None)
    values = list(pca["variance"]) + [1 - pca["variance"].sum()]
    bars = ax.bar(["PC1", "PC2", "Not shown (PC3)"], values, width=0.6, color=[PRIMARY, ACCENT, "#CED4DA"])
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], fontweight="bold", padding=3)
    ax.set(title="PCA Explained Variance", yticks=[])
    ax.margins(y=0.12)
    return fig


def cluster_sizes(profiles):
    fig, ax = _figure(9, 4.8, grid=None)
    labels = [f"C{p.cluster}: {p.segment}" for p in profiles.itertuples()]
    bars = ax.barh(labels, profiles["customers"], height=0.65, color=PALETTE[:len(profiles)])
    ax.bar_label(bars, labels=[f"{p.customers}  ({p.share_pct:.1f}%)" for p in profiles.itertuples()], padding=6)
    ax.invert_yaxis()
    ax.set(title="Customers per Cluster", xticks=[])
    ax.spines["bottom"].set_visible(False)
    ax.margins(x=0.18)
    return fig


def profile_heatmap(profiles):
    fig, ax = _figure(8, 5, grid=None)
    table = profiles.set_index("segment")[["avg_age", "avg_income", "avg_spending"]]
    table.columns = ["Age", "Income (k$)", "Spending score"]
    relative = (table - table.mean()) / table.std()
    sns.heatmap(relative, annot=table, fmt=".1f", cmap="RdBu_r", center=0, vmin=-2.2, vmax=2.2,
                cbar=False, linewidths=4, linecolor=BG, ax=ax)
    fig.suptitle("Segment Averages (red = higher, blue = lower)", fontweight="bold", fontsize=14)
    ax.set_ylabel("")
    ax.tick_params(length=0)
    return fig


def all_figures(r):
    """File name -> figure, for saving every chart to disk."""
    df = r["data"]
    return {
        "01_age_distribution": distribution(df, config.AGE, "Customer Age Distribution"),
        "02_income_distribution": distribution(df, config.INCOME, "Annual Income Distribution"),
        "03_spending_distribution": distribution(df, config.SPENDING, "Spending Score Distribution"),
        "04_income_vs_spending": income_vs_spending(df),
        "05_correlation": correlation(df),
        "06_gender": gender_counts(df),
        "07_elbow": elbow(r["results"], r["elbow_k"]),
        "08_silhouette_scores": silhouette_scores(r["results"], r["best_k"]),
        "09_silhouette_plot": silhouette_plot(r["samples"]),
        "10_clusters_income_spending": clusters_income_spending(r["labelled"], r["profiles"]),
        "11_pca_clusters": pca_clusters(r["pca"], r["labelled"], r["profiles"]),
        "12_pca_variance": pca_variance(r["pca"]),
        "13_cluster_sizes": cluster_sizes(r["profiles"]),
        "14_segment_heatmap": profile_heatmap(r["profiles"]),
        "15_clusters_3d": clusters_3d(r["labelled"], r["profiles"]),
    }


def equations():
    """Formula images used in the report (they display the same in every viewer)."""
    formulas = {
        "eq_zscore": r"$z = \dfrac{x - \mathrm{mean}}{\mathrm{standard\ deviation}}$",
        "eq_inertia": r"$J = \sum_{k=1}^{K}\ \sum_{x \in C_k} \Vert x - \mu_k \Vert^{2}$",
        "eq_silhouette": r"$s(i) = \dfrac{b(i) - a(i)}{\max\{a(i),\ b(i)\}}$",
    }
    figures = {}
    for name, text in formulas.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, text, fontsize=16)
        figures[name] = fig
    return figures


def clusters_3d(labelled, profiles, new_point=None, angle=-60):
    """The three model features together. new_point = (age, income, spending)."""
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    for i, p in enumerate(profiles.itertuples()):
        group = labelled[labelled["Cluster"] == p.cluster]
        ax.scatter(group[config.AGE], group[config.INCOME], group[config.SPENDING], s=34,
                   color=PALETTE[i], marker=MARKERS[i], label=f"C{p.cluster}: {p.segment}")
    if new_point is not None:
        ax.scatter(*new_point, s=420, marker="*", color=INK, edgecolor=BG,
                   depthshade=False, label="New customer")
    ax.set(xlabel="Age", ylabel="Income (k$)", zlabel="Spending score")
    ax.set_title("3D View of the Customer Segments")
    ax.view_init(elev=22, azim=angle)
    ax.set_box_aspect(None, zoom=0.9)
    fig.legend(loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0, right=0.95, top=0.95, bottom=0.14)
    return fig


def kmeans_step(points, centres_2d, labels, title):
    """One frame of the K-Means animation, drawn on the PCA plane."""
    fig, ax = _figure(9, 5.4, grid="both")
    colours = np.array(PALETTE)[labels]
    ax.scatter(points[:, 0], points[:, 1], s=55, c=colours, alpha=0.8, edgecolor=BG)
    for i, (x, y) in enumerate(centres_2d):
        ax.scatter(x, y, s=380, marker="*", color=PALETTE[i], edgecolor=INK, linewidth=1.5, zorder=3)
    ax.set(title=title, xlabel="PC1", ylabel="PC2")
    return fig
