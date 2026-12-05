"""Interactive dashboard:  streamlit run app.py"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config, visualization as vis
from sklearn.decomposition import PCA

from src.business_analysis import key_insights
from src.kmeans_demo import kmeans_steps
from src.pipeline import run_pipeline
from src.predictor import assign_customer, assign_many, is_borderline

st.set_page_config(page_title="Customer Intelligence System", page_icon="📊", layout="wide")

vis.set_theme(dark=True)

st.markdown("""
<style>
.stApp {background: radial-gradient(900px 500px at 85% -5%, rgba(124,77,255,.20), transparent),
    radial-gradient(800px 500px at 10% 0%, rgba(34,211,238,.12), transparent), #0A0F1F;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 3rem; max-width: 1200px;}
h1, h2, h3 {letter-spacing: -0.02em;}
[data-testid="stSidebar"] {background: #0D1428; border-right: 1px solid #27324F;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: 6px 10px; border-radius: 10px; width: 100%;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: #1B2542;}
[data-testid="stMetric"], .card {background: linear-gradient(160deg, #17213D, #111930);
    border: 1px solid #2B3760; border-radius: 16px; padding: 18px 20px;
    box-shadow: 0 10px 30px rgba(0,0,0,.35); transition: transform .2s, border-color .2s;}
[data-testid="stMetric"]:hover, .card:hover {transform: translateY(-3px); border-color: #6C8CFF;}
[data-testid="stMetricValue"] {color: #7DD3FC; font-weight: 700;}
[data-testid="stImage"], [data-testid="stImageContainer"] {background: #121A2F; border: 1px solid #2B3760;
    border-radius: 16px; padding: 10px;}
.hero {background: linear-gradient(120deg, #1E2A5E, #4C3BCF 55%, #0E7490); border-radius: 22px;
    padding: 46px 44px; margin-bottom: 24px; box-shadow: 0 18px 50px rgba(76,59,207,.35);}
.hero h1 {color: white; margin: 6px 0 0; font-size: 2.4rem; line-height: 1.15;}
.hero p {color: #DCE4FF; margin: 12px 0 0; font-size: 1.05rem;}
.tag {display: inline-block; border: 1px solid rgba(255,255,255,.35); border-radius: 999px;
    padding: 3px 12px; font-size: .78rem; color: white; margin-right: 8px;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin: 8px 0 20px;}
.card .icon {font-size: 2rem;}
.card h4 {margin: 6px 0 2px; color: #FFFFFF; padding: 0;}
.card small {color: #9AA6C3;}
.bar {height: 7px; background: #27324F; border-radius: 9px; margin: 3px 0 9px;}
.bar i {display: block; height: 7px; border-radius: 9px;}
</style>""", unsafe_allow_html=True)

ICONS = {("High", "High"): "💎", ("High", "Low"): "🧐", ("Low", "High"): "🛍️", ("Low", "Low"): "🏷️"}


def persona_cards(profiles, df):
    """One card per segment. Every number comes from the profile table."""
    cards = []
    for i, p in enumerate(profiles.itertuples()):
        colour = vis.PALETTE[i]
        icon = ICONS.get((p.income_level, p.spending_level), "🌱" if p.segment.startswith("Young") else "🧭")
        bars = "".join(
            f'<small>{label}: <b>{value:.1f}</b></small><div class="bar"><i style="width:'
            f'{100 * value / top:.0f}%;background:{colour}"></i></div>'
            for label, value, top in [("Age", p.avg_age, df[config.AGE].max()),
                                      ("Income k$", p.avg_income, df[config.INCOME].max()),
                                      ("Spending score", p.avg_spending, 100)])
        cards.append(f'<div class="card" style="border-top:4px solid {colour}"><span class="icon">{icon}</span>'
                     f'<h4>{p.segment}</h4><small>C{p.cluster} · {p.customers} customers · {p.share_pct:.1f}%</small>'
                     f'<div style="margin-top:12px">{bars}</div><small>🎯 {p.strategy}</small></div>')
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training the model...")
def load_results():
    return run_pipeline()


def show(figure):
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def kpis(*items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def table(frame, **kwargs):
    st.dataframe(frame, width="stretch", hide_index=True, **kwargs)


r = load_results()
df, results, profiles = r["data"], r["results"], r["profiles"]
best_k, elbow_k, pca = r["best_k"], r["elbow_k"], r["pca"]


def overview():
    st.markdown('<div class="hero"><span class="tag">K-Means</span><span class="tag">Elbow + Silhouette</span>'
                '<span class="tag">PCA</span><span class="tag">Live Predictor</span>'
                '<h1>Customer Intelligence & Segmentation System</h1>'
                '<p>Grouping mall customers with K-Means clustering to support marketing decisions</p></div>',
                unsafe_allow_html=True)
    kpis(("Customers", len(df)), ("Segments (K)", best_k),
         ("Silhouette score", f"{r['silhouette']:.3f}"), ("PCA variance (2D)", f"{pca['variance'].sum():.1%}"))
    st.subheader("Meet the segments")
    persona_cards(profiles, df)
    st.subheader("Project Team")
    st.caption(f"{config.UNIVERSITY} · Instructor: {config.INSTRUCTOR}")
    table(pd.DataFrame(config.TEAM, columns=["Name", "Roll No"]))
    st.subheader("Problem")
    st.write("Sending the same offer to every customer wastes marketing budget. This project finds "
             "groups of similar customers so that each group can be treated differently.")
    st.subheader("Workflow")
    st.write("Load data → Check quality → Explore → Scale features → Test K (Elbow and Silhouette) → "
             "Train K-Means → Visualise with PCA → Interpret segments")


def dataset():
    st.header("Dataset Overview")
    q = r["quality"]
    kpis(("Rows", q["rows_before"]), ("Columns", r["raw"].shape[1]),
         ("Missing values", q["missing_values"]), ("Duplicate rows", q["duplicate_rows"]))
    st.subheader("Sample records")
    table(r["raw"].head(10))
    st.subheader("Data types and missing values")
    st.dataframe(r["inspection"], width="stretch")
    st.subheader("Summary statistics")
    st.dataframe(df[config.FEATURES].describe().round(2), width="stretch")
    st.info("Features used for clustering: Age, Annual Income and Spending Score. CustomerID is only "
            "a label. Gender is categorical, so it is used to describe segments but not to build them. "
            "Features are standardised because K-Means relies on distances.")


def eda():
    st.header("Exploratory Data Analysis")
    tabs = st.tabs(["Age", "Income", "Spending", "Income vs Spending", "Correlation", "Gender"])
    for tab, column, title in zip(tabs[:3], [config.AGE, config.INCOME, config.SPENDING],
                                  ["Customer Age Distribution", "Annual Income Distribution",
                                   "Spending Score Distribution"]):
        with tab:
            show(vis.distribution(df, column, title))
            s = df[column]
            st.write(f"Range {s.min()} to {s.max()}, mean {s.mean():.1f}, median {s.median():.1f}. "
                     f"The middle 50% of customers lie between {s.quantile(.25):.1f} and {s.quantile(.75):.1f}.")
    with tabs[3]:
        show(vis.income_vs_spending(df))
        st.write(f"Correlation is {df[config.INCOME].corr(df[config.SPENDING]):.2f}, so there is almost no "
                 "straight-line relationship. The plot still shows visible groups, which clustering can capture.")
    with tabs[4]:
        show(vis.correlation(df))
        st.write(f"Age and Spending Score have a correlation of {df[config.AGE].corr(df[config.SPENDING]):.2f}: "
                 "older customers tend to have somewhat lower scores.")
    with tabs[5]:
        show(vis.gender_counts(df))


def optimal_k():
    st.header("Optimal K Analysis")
    kpis(("K values tested", f"{results.k.min()} to {results.k.max()}"),
         ("Elbow suggests", elbow_k), ("Silhouette suggests", best_k), ("Selected K", best_k))
    table(results.round(4))
    st.write(f"**Decision rule:** the final model uses the K with the highest mean silhouette score "
             f"(K = {best_k}). The elbow is used as supporting evidence because it is a visual judgement.")
    st.subheader(f"Why do the two methods differ? (Elbow {elbow_k}, Silhouette {best_k})")
    st.write("Inertia measures only how tight clusters are and always falls as K grows, so the elbow is a "
             "judgement about where the gain slows. The silhouette score also measures how well separated "
             "clusters are, so it can peak at a particular K. They answer different questions.")
    left, right = st.columns(2)
    with left:
        st.write("**Elbow result when the tested range changes**")
        table(r["range_check"])
    with right:
        st.write("**Best silhouette K across 20 random seeds**")
        table(r["seed_check"])
    st.write(f"**Where customers go:** rows are the K = {elbow_k} groups, columns are the final clusters.")
    st.dataframe(r["membership"], width="stretch")
    st.subheader("Why three features?")
    table(r["comparison"].round(4))
    st.warning("The two-feature setup scores higher. Three features were kept so that age can shape the "
               "segments and PCA has a real dimension reduction to perform. Scores from different feature "
               "spaces are not strictly comparable.")


def elbow_page():
    st.header("Elbow Method")
    show(vis.elbow(results, elbow_k))
    st.write("Inertia is the sum of squared distances from each customer to the centre of its cluster. "
             "It always falls as K grows, so we look for the point where the improvement slows down.")
    change = results.assign(drop_from_previous=-results["inertia"].diff())
    table(change[["k", "inertia", "drop_from_previous"]].round(2))
    st.info(f"The point farthest from the line joining both ends of the curve is K = {elbow_k}. The bend is "
            "gradual rather than sharp, so the Silhouette Score is also needed.")


def silhouette_page():
    st.header("Silhouette Score")
    st.latex(r"s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}")
    st.write("a(i) is the mean distance to customers in the same cluster and b(i) is the mean distance to "
             "the nearest other cluster. Values near 1 are good, near 0 mean overlap.")
    show(vis.silhouette_scores(results, best_k))
    show(vis.silhouette_plot(r["samples"]))
    runner_up = results.sort_values("silhouette", ascending=False).iloc[1]
    st.info(f"K = {best_k} has the highest score, {r['silhouette']:.3f}. The next best is K = "
            f"{int(runner_up.k)} with {runner_up.silhouette:.3f}. This is moderate separation: the segments "
            "are useful, but some customers sit near boundaries.")


def clustering_results():
    st.header("K-Means Clustering Results")
    kpis(("Clusters", best_k), ("Inertia", f"{r['model'].inertia_:.2f}"),
         ("Silhouette", f"{r['silhouette']:.3f}"), ("Iterations", r["model"].n_iter_))
    st.write("K-Means places K centres, assigns each customer to the nearest centre, moves each centre to "
             "the mean of its customers, and repeats until the centres stop moving.")
    show(vis.clusters_income_spending(r["labelled"], profiles))
    st.caption("Clusters that overlap here are separated by age, which this 2D chart does not show.")
    show(vis.cluster_sizes(profiles))
    chosen = st.multiselect("Filter by cluster", profiles["cluster"].tolist(),
                            default=profiles["cluster"].tolist())
    view = r["labelled"][r["labelled"]["Cluster"].isin(chosen)]
    table(view)
    st.download_button("Download clustered data (CSV)", view.to_csv(index=False),
                       "clustered_customers.csv", "text/csv")


def pca_page():
    st.header("PCA Visualization")
    v = pca["variance"]
    kpis(("PC1 variance", f"{v[0]:.1%}"), ("PC2 variance", f"{v[1]:.1%}"), ("Total retained", f"{v.sum():.1%}"))
    show(vis.pca_clusters(pca, r["labelled"], profiles))
    st.write("K-Means was trained on all three scaled features. PCA is used only to draw the result in 2D.")
    st.subheader("3D view of the original features")
    angle = st.slider("Rotate the view", -180, 180, -60, step=10)
    show(vis.clusters_3d(r["labelled"], profiles, angle=angle))
    left, right = st.columns(2)
    with left:
        show(vis.pca_variance(pca))
    with right:
        st.subheader("Component loadings")
        st.dataframe(pca["loadings"].round(3), width="stretch")
        st.write("PC1 mainly contrasts age with spending score. PC2 is mainly annual income.")


def segment_profiles():
    st.header("Customer Segment Profiles")
    persona_cards(profiles, df)
    show(vis.profile_heatmap(profiles))
    name = st.selectbox("Choose a segment", profiles["segment"])
    p = profiles.set_index("segment").loc[name]
    kpis(("Customers", f"{p.customers} ({p.share_pct:.1f}%)"), ("Average age", f"{p.avg_age:.1f}"),
         ("Average income (k$)", f"{p.avg_income:.1f}"), ("Average spending score", f"{p.avg_spending:.1f}"))
    st.write(f"**Characteristics:** {p.characteristics}. **Female share:** {p.female_pct:.1f}%.")
    table(profiles[["cluster", "segment", "customers", "avg_age", "avg_income",
                    "avg_spending", "female_pct"]].round(1))


def recommendations():
    st.header("Business Recommendations")
    for p in profiles.itertuples():
        with st.container(border=True):
            st.subheader(f"C{p.cluster}: {p.segment}")
            st.write(f"{p.customers} customers · age {p.avg_age:.1f} · income {p.avg_income:.1f} k$ · "
                     f"spending score {p.avg_spending:.1f}")
            st.write(f"**Strategy:** {p.strategy}")
            st.markdown("\n".join(f"- {action}" for action in p.actions.split("; ")))
    st.caption("These are proposals based on segment averages. Test them with real campaigns before relying on them.")


def final_insights():
    st.header("Final Insights")
    for line in key_insights(profiles):
        st.success(line)
    st.subheader("Limitations")
    st.write(f"Only {len(df)} customers and {len(config.FEATURES)} numeric features; no purchase history or "
             "time information; spending score is assigned by the mall and its formula is not published; "
             "K-Means favours compact, similarly sized clusters.")


def predictor():
    st.header("New Customer Predictor")
    st.write("Enter a customer's details. The trained K-Means model finds the nearest segment centre.")
    inputs = []
    for column, feature, label in zip(st.columns(3), config.FEATURES,
                                      ["Age", "Annual income (k$)", "Spending score"]):
        s = df[feature]
        inputs.append(column.slider(label, int(s.min()), int(s.max()), int(s.median())))
    cluster, distances = assign_customer(*inputs, r["scaler"], r["centres"])
    p = profiles.set_index("cluster").loc[cluster]
    st.success(f"**Segment C{cluster}: {p.segment}**")
    st.write(f"**Strategy:** {p.strategy}")
    st.markdown("\n".join(f"- {action}" for action in p.actions.split("; ")))
    if is_borderline(distances):
        st.warning("This customer is near a boundary: another segment is almost as close.")
    show(vis.clusters_3d(r["labelled"], profiles, new_point=inputs))
    st.write("**Distance to each segment centre** (scaled units, smaller is closer)")
    table(profiles[["cluster", "segment"]].assign(distance=distances.round(3)))
    st.caption("Inputs are limited to the ranges seen in the training data.")


def bulk():
    st.header("Bulk Segmentation (CSV Upload)")
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{c}`" for c in config.FEATURES))
    sample = config.ROOT / "data" / "sample_new_customers.csv"
    st.download_button("Download a sample file (made-up test rows)", sample.read_bytes(), sample.name, "text/csv")
    upload = st.file_uploader("Customer file", type="csv")
    if upload is None:
        return
    try:
        result, skipped = assign_many(pd.read_csv(upload), r["scaler"], r["centres"])
    except (ValueError, UnicodeDecodeError) as error:
        st.error(f"Could not use this file. {error}")
        return
    if result.empty:
        st.error("No valid rows found.")
        return
    result["Segment"] = result["Cluster"].map(profiles.set_index("cluster")["segment"])
    outside = sum((~result[c].astype(float).between(df[c].min(), df[c].max())).sum() for c in config.FEATURES)
    kpis(("Customers assigned", len(result)), ("Segments found", result["Cluster"].nunique()), ("Rows skipped", skipped))
    if outside:
        st.warning(f"{outside} values are outside the training range, so treat those assignments with caution.")
    table(result)
    st.bar_chart(result["Segment"].value_counts(), horizontal=True)
    st.download_button("Download results", result.to_csv(index=False), "segmented_customers.csv", "text/csv")


def demo():
    st.header("Watch K-Means Learn")
    st.write("Stars are centroids. Each step assigns customers to the nearest centroid, then moves it to "
             "their average.")
    left, right = st.columns(2)
    k = left.slider("Number of clusters", 2, 8, best_k)
    seed = right.slider("Starting position (random seed)", 0, 20, 3)
    X = r["X"]
    history = kmeans_steps(X, k, seed)
    plane = PCA(n_components=2).fit(X)
    points = plane.transform(X)
    play = st.button("▶ Play animation", type="primary")
    step = st.slider("Step", 1, len(history), 1) if len(history) > 1 else 1
    frame = st.empty()
    for number in (range(1, len(history) + 1) if play else [step]):
        centres, labels = history[number - 1]
        inertia = ((X - centres[labels]) ** 2).sum()
        figure = vis.kmeans_step(points, plane.transform(centres), labels,
                                 f"Step {number} of {len(history)}  |  inertia = {inertia:.1f}")
        frame.pyplot(figure, width="stretch")
        plt.close(figure)
        if play:
            time.sleep(0.8)
    st.caption("Teaching demo with random starting centroids on the 3 scaled features, shown on the PCA plane. "
               "Its result can differ from the final Scikit-learn model, which uses k-means++ and 10 restarts.")


PAGES = {
    "1. Project Overview": overview, "2. Dataset Overview": dataset,
    "3. Exploratory Data Analysis": eda, "4. Optimal K Analysis": optimal_k,
    "5. Elbow Method": elbow_page, "6. Silhouette Score": silhouette_page,
    "7. K-Means Results": clustering_results, "8. PCA Visualization": pca_page,
    "9. Segment Profiles": segment_profiles, "10. Business Recommendations": recommendations,
    "11. Final Insights": final_insights,
    "12. New Customer Predictor": predictor,
    "13. Bulk CSV Segmentation": bulk,
    "14. K-Means Live Demo": demo,
}
st.sidebar.title("📊 Navigation")
choice = st.sidebar.radio("Section", list(PAGES), label_visibility="collapsed")
st.sidebar.caption(f"Machine Learning Project · {config.UNIVERSITY}")
PAGES[choice]()
