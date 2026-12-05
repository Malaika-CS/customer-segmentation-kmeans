---
title: "Customer Intelligence & Segmentation System Using K-Means Clustering"
subtitle: "Machine Learning Course Project, BS Computer Science, 5th Semester"
author:
  - "Malaika Zahoor (FA24B1-CS-072)"
  - "Tehreem Fayyaz (FA24B1-CS-086)"
  - "Shiza Bibi (FA24B1-CS-066)"
  - "Zukha Saeed (FA24B1-CS-101)"
  - "Rimsha Ulfat (FA24B1-CS-063)"
  - "Instructor: Dr Nausheen Saba"
  - "Fatima Jinnah Women University"
date: "December 2026"
---

# Abstract

This project groups mall customers into segments using K-Means clustering. The dataset has 200 records. Age, annual income and spending score were standardised and K was tested from 2 to 10 with the Elbow Method and the Silhouette Score. The highest mean silhouette score, 0.428, occurred at K = 6, which was used for the final model. PCA reduced the three features to two components retaining 77.6% of the variance for visualisation. The six segments were profiled and matched with proposed marketing strategies.

# Introduction

Customers differ in age, income and spending behaviour. Customer segmentation divides them into groups of similar members so that a business can treat each group suitably. Because no correct group labels exist in advance, this is an unsupervised learning task. K-Means is a widely used traditional Machine Learning algorithm for it.

# Problem Statement

A mall has basic customer information but no defined customer groups. Treating all customers alike can waste marketing effort. The problem is to discover meaningful groups from the data and describe them in business terms.

# Project Objectives

1. Inspect, clean and explore the customer data.
2. Segment customers with K-Means.
3. Choose K using the Elbow Method and the Silhouette Score.
4. Visualise the clusters in two dimensions with PCA.
5. Interpret each segment and recommend marketing strategies.
6. Present the results in an interactive Streamlit dashboard.

# Dataset Description

The Mall Customer Segmentation Data is a public dataset distributed on Kaggle [1]. It has 200 rows and 5 columns. It is widely used for teaching, and its collection method is not documented in the sources consulted; at least one analysis describes it as a mock dataset [2]. Results should therefore be read as a demonstration of method rather than evidence about a particular mall.

| Column | Type | Description |
|---|---|---|
| CustomerID | Integer | Identifier |
| Gender | Text | Male or Female |
| Age | Integer | 18 to 70 years |
| Annual Income (k$) | Integer | 15 to 137 thousand dollars |
| Spending Score (1-100) | Integer | Score assigned by the mall; observed 1 to 99 |

# Methodology

Load data → check quality → exploratory analysis → select and scale features → evaluate K = 2 to 10 → select K → train final model → PCA visualisation → profile segments → recommend actions.

# Data Preprocessing

| Check | Result |
|---|---|
| Rows | 200 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Duplicate CustomerIDs | 0 |
| Model features numeric | Yes |

**Feature selection.** Age, Annual Income and Spending Score were used. CustomerID carries no behavioural meaning. Gender is categorical and was kept only for describing the segments, since Euclidean distance and cluster means are poorly suited to a binary code.

**Feature scaling.** Each feature was standardised to mean 0 and standard deviation 1 using the formula below. K-Means is distance based, so a feature with a larger numeric spread would otherwise have more influence.

![](visualizations/eq_zscore.png){height=0.5in}

## Exploratory Data Analysis

| Statistic | Age | Income (k\$) | Spending score |
|---|---|---|---|
| Mean | 38.85 | 60.56 | 50.20 |
| Standard deviation | 13.97 | 26.26 | 25.82 |
| Minimum | 18 | 15 | 1 |
| Median | 36 | 61.5 | 50 |
| Maximum | 70 | 137 | 99 |

![Age distribution](visualizations/01_age_distribution.png){width=5.5in}

Half of the customers are aged between 28.75 and 49, and the distribution has a longer tail towards older ages.

![Income distribution](visualizations/02_income_distribution.png){width=5.5in}

Most incomes are in the lower and middle range, with few customers above 110 k\$.

![Spending score distribution](visualizations/03_spending_distribution.png){width=5.5in}

Scores are most frequent around 40 to 60, with further customers at both low and high ends.

![Income versus spending](visualizations/04_income_vs_spending.png){width=5.5in}

There is almost no linear relationship between income and spending score, yet the plot shows a dense central group and four outer groups.

![Correlation](visualizations/05_correlation.png){width=4.5in}

Age and spending score have a correlation of -0.33. The other correlations are close to zero. The data contains 112 female and 88 male customers.

# K-Means Algorithm Explanation

K-Means divides n points into K clusters by minimising the within-cluster sum of squares:

![](visualizations/eq_inertia.png){height=0.7in}

Here C~k~ is the set of points in cluster k and μ~k~ is its centroid.

1. Choose K initial centroids (k-means++ spreads them apart [4]).
2. Assign each point to its nearest centroid using Euclidean distance.
3. Move each centroid to the mean of its assigned points.
4. Repeat steps 2 and 3 until the centroids stop changing.

The algorithm can stop at a local minimum, so it was run 10 times (`n_init=10`) and the best run kept. `random_state=42` makes the results reproducible in the same software environment.

# Elbow Method

Inertia is the value of J. It decreases as K increases, so the aim is to find where the improvement slows [6].

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 389.39 | 0.3355 |
| 3 | 295.21 | 0.3578 |
| 4 | 205.23 | 0.4040 |
| 5 | 168.25 | 0.4166 |
| 6 | 133.87 | **0.4284** |
| 7 | 117.01 | 0.4172 |
| 8 | 103.87 | 0.4082 |
| 9 | 93.09 | 0.4177 |
| 10 | 82.39 | 0.4066 |

![Elbow curve](visualizations/07_elbow.png){width=5.5in}

The point farthest from the straight line joining the ends of the rescaled curve is K = 4. The bend is gradual: inertia still falls noticeably up to K = 6 (by 36.98 at K = 5 and 34.38 at K = 6), and the gains are smaller afterwards (16.86 at K = 7). The Elbow Method therefore indicates a range of about 4 to 6 rather than one clear answer.

# Silhouette Score

For each point i, let a(i) be the mean distance to its own cluster and b(i) the mean distance to the nearest other cluster. The silhouette value is:

![](visualizations/eq_silhouette.png){height=0.55in}

It lies between -1 and 1 [5].

![Silhouette comparison](visualizations/08_silhouette_scores.png){width=5.5in}

K = 6 has the highest mean score, 0.4284, and was selected. The margin is small (K = 9 scores 0.4177 and K = 5 scores 0.4166), so this is the preferred choice and not a uniquely correct one.

![Per-customer silhouette values](visualizations/09_silhouette_plot.png){width=5.5in}

A score of 0.43 indicates moderate separation. Most customers have positive values; a few have negative values and lie near cluster boundaries.

## Why the Elbow Method gives K = 4 and the Silhouette Score gives K = 6

**They measure different things.** Inertia measures only compactness: distance from each customer to its own centroid. It always tends to fall as K grows, so it has no best value, only a point where improvement slows. The silhouette value compares that compactness with the distance to the nearest other cluster, so it can reach a maximum.

**The elbow result depends on the tested range.** The farthest-from-line rule joins the first and last points of the curve, so changing the largest K changes the line:

| Tested range | Elbow K |
|------|------|
| 2 to 7, 8, 9 or 10 | 4 |
| 2 to 11 | 5 |
| 2 to 12, 13, 14 or 15 | 6 |

**The silhouette choice is mostly stable.** Over 20 random seeds, K = 6 had the highest score 19 times and K = 8 once. This tests sensitivity to initialisation only, not to a new sample of customers.

**What changes between the two solutions.** The K = 4 model has silhouette 0.4040 against 0.4284 for K = 6. Its four groups compare with the final clusters as follows (number of customers):

| K = 4 group (age, income, score) | C1 | C2 | C3 | C4 | C5 | C6 |
|------------------------------------|-----|-----|-----|-----|-----|-----|
| A (54.0, 47.7, 40.0) | 0 | 17 | 45 | 2 | 0 | 1 |
| B (32.9, 86.1, 81.5) | 0 | 0 | 0 | 1 | 39 | 0 |
| C (25.4, 40.0, 60.3) | 23 | 4 | 0 | 30 | 0 | 0 |
| D (39.4, 86.5, 19.6) | 0 | 0 | 0 | 6 | 0 | 32 |

With K = 4, most of cluster 2 (low income, low score) is merged with cluster 3, and cluster 1 (young, low income, high score) is merged with much of cluster 4. K = 6 separates these groups, which call for different marketing.

**Decision.** K = 6 was selected using the stated rule (highest mean silhouette score), supported by the more detailed segments. K = 4 remains a defensible, simpler alternative, and the advantage of K = 6 is modest.

## Effect of feature selection

| Feature set | Best K | Silhouette |
|---|---|---|
| Age, Income, Spending | 6 | 0.4284 |
| Income, Spending | 5 | 0.5547 |

The two-feature model, common in tutorials, gives tighter clusters. The three-feature model was retained so that age informs the segments and PCA performs a real reduction. Scores computed in different feature spaces are not strictly comparable.

# Principal Component Analysis

PCA finds perpendicular directions of greatest variance [7]. It was applied to the scaled features **after** clustering, for visualisation only.

| Component | Explained variance | Age | Income | Spending |
|---|---|---|---|---|
| PC1 | 44.27% | 0.706 | -0.048 | -0.706 |
| PC2 | 33.31% | 0.030 | 0.999 | -0.038 |

Together they retain 77.57% of the variance; 22.43% is not visible in the 2D plot. PC1 contrasts age with spending score, and PC2 is almost entirely income.

![PCA explained variance](visualizations/12_pca_variance.png){width=4.5in}

![PCA cluster view](visualizations/11_pca_clusters.png){width=6in}

# Implementation

Python with Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn [3] and Streamlit.

| File | Responsibility |
|---|---|
| `src/preprocessing.py` | Loading, checks, scaling |
| `src/clustering.py` | K-Means training and cluster numbering |
| `src/evaluation.py` | Inertia, silhouette, selection of K |
| `src/pca_analysis.py` | PCA |
| `src/k_comparison.py` | Elbow versus silhouette checks |
| `src/business_analysis.py` | Profiles, names, strategies |
| `src/visualization.py` | Charts |
| `src/predictor.py` | Segment for new customers |
| `src/kmeans_demo.py` | Step-by-step animation of K-Means |
| `src/pipeline.py` | Runs the steps in order |
| `main.py` | Saves results and charts |
| `app.py` | Dashboard |

Core of the final model:

```python
model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit(X)
```

## New customer assignment

The dashboard accepts the age, income and spending score of a new customer, scales them with the training scaler and assigns the nearest centroid, as K-Means does. It warns when the nearest distance is more than 0.8 times the second nearest. This threshold is a design choice, not a probability. A spending score must already be known, so it applies to customers the mall has scored.

The dashboard can also assign every row of an uploaded CSV file, and animates K-Means iterations as a teaching aid. The animation uses a simple NumPy version with random starting centroids and is separate from the final model.

# Experimental Results

The final model uses K = 6, with inertia 133.87 and mean silhouette score 0.4284. Labelled records are saved in `outputs/clustered_customers.csv`.

![Clusters on income and spending](visualizations/10_clusters_income_spending.png){width=6in}

![Cluster sizes](visualizations/13_cluster_sizes.png){width=5.5in}

![3D view of the segments](visualizations/15_clusters_3d.png){width=5.5in}

# Cluster Analysis

| C | Segment | n | Share | Age | Income | Score | Female |
|---|------------|---|----|----|----|----|----|
| 1 | Young Enthusiastic Budget Spenders | 23 | 11.5% | 25.0 | 25.3 | 77.6 | 56.5% |
| 2 | Budget-Conscious Customers | 21 | 10.5% | 45.5 | 26.3 | 19.4 | 61.9% |
| 3 | Mature Moderate Customers | 45 | 22.5% | 56.3 | 54.3 | 49.1 | 57.8% |
| 4 | Young Moderate Customers | 39 | 19.5% | 26.8 | 57.1 | 48.1 | 64.1% |
| 5 | Affluent High Spenders | 39 | 19.5% | 32.7 | 86.5 | 82.1 | 53.8% |
| 6 | Affluent Careful Spenders | 33 | 16.5% | 41.9 | 88.9 | 17.0 | 42.4% |

![Segment averages](visualizations/14_segment_heatmap.png){width=6in}

Clusters 3 and 4 have similar income and spending and differ mainly in age, which explains their overlap on the income and spending chart.

In this table n is the number of customers, Income is in thousand dollars and Score is the spending score.

**Naming rule.** A segment average more than 0.5 standard deviations above the overall mean is called High, more than 0.5 below is Low, otherwise Medium. Names follow from these levels; the 0.5 threshold is a design choice.

# Business Interpretation

- **Cluster 1:** young, low income, high spending score. Engaged despite limited income.
- **Cluster 2:** low income and low spending score. Likely to respond to value, to be confirmed by testing.
- **Cluster 3:** oldest group, middle income and spending. The largest segment.
- **Cluster 4:** young, middle income and spending.
- **Cluster 5:** high income and high spending score. A priority for retention.
- **Cluster 6:** highest average income but lowest spending score. A possible growth opportunity.

The data does not record purchases or revenue, so no claim is made about which segment earns the mall the most.

# Marketing Recommendations

| Segment | Strategy | Suggested actions |
|---|---|---|
| Young Enthusiastic Budget Spenders | Engage with affordable trends | Social media, bundles and points; avoid pushing overspending |
| Budget-Conscious Customers | Offer everyday value | Discount days, coupons, essential bundles |
| Mature Moderate Customers | Grow visits and basket size | Seasonal promotions, cross-selling, simple loyalty |
| Young Moderate Customers | Grow visits and basket size | The same, delivered through digital channels |
| Affluent High Spenders | Retain and reward | Premium loyalty tier, early access, personal offers |
| Affluent Careful Spenders | Convert with value and quality | Surveys, quality messaging, curated events |

These are hypotheses. Each should be tested, for example by comparing a targeted campaign with a control group.

# Limitations

- Small sample (200) with undocumented collection method.
- Only three numeric features; no purchase history, location or time data.
- The formula behind the spending score is unknown.
- K-Means assumes compact, roughly spherical clusters and is sensitive to outliers and scaling.
- Moderate silhouette score; some customers are borderline.
- Only initialisation sensitivity was checked; stability on new samples was not tested.

# Future Improvements

- Collect transaction data such as recency, frequency and monetary value.
- Use a larger, documented dataset.
- Test stability on resampled data.
- Validate recommendations with controlled campaigns.
- Collect feedback on new-customer assignments and retrain periodically.

# Conclusion

K-Means on three standardised features produced six interpretable customer segments. The Silhouette Score selected K = 6, while the farthest-from-line elbow rule gave K = 4 on the tested range; the difference is analysed in the Silhouette Score section. PCA displayed the result in two dimensions with 77.6% of variance retained. The segments give a practical starting point for targeted marketing, within the limitations stated.

# References

1. V. Choudhary, "Mall Customer Segmentation Data," Kaggle. <https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python>
2. P. Wong, "Customer segmentation analysis." <https://philipkfw.github.io/html/customer-segmentation-analysis.html>
3. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, 12, 2825-2830, 2011.
4. D. Arthur and S. Vassilvitskii, "k-means++: The advantages of careful seeding," *Proc. ACM-SIAM SODA*, 1027-1035, 2007.
5. P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, 20, 53-65, 1987.
6. R. L. Thorndike, "Who belongs in the family?" *Psychometrika*, 18, 267-276, 1953.
7. I. T. Jolliffe and J. Cadima, "Principal component analysis: a review and recent developments," *Philosophical Transactions of the Royal Society A*, 374, 20150202, 2016.
