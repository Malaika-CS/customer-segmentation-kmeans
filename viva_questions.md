# Viva preparation

**Why is this unsupervised learning?** The data has no segment labels; the algorithm finds groups itself.

**Why scale the features?** K-Means uses distances, so features with a larger spread would dominate.

**What is inertia?** Sum of squared distances from points to their cluster centroid.

**Why not pick the K with the lowest inertia?** Inertia keeps falling as K grows.

**Your elbow says 4 but you chose 6. Why?** Inertia measures only compactness; silhouette measures compactness and separation. The elbow rule also depends on the tested range (4 up to a maximum of 10, 5 at 11, 6 from 12 to 15). Silhouette is highest at 6 (0.428 against 0.404 at K = 4) and was best in 19 of 20 seeds. K = 6 also separates groups that K = 4 merges. K = 4 is still a defensible simpler choice.

**Is 0.43 good?** It is moderate. Clusters are meaningful but overlap in places.

**Two features give 0.55. Why use three?** To include age and to make PCA a real 3-to-2 reduction. Scores from different feature spaces are not directly comparable.

**Did you cluster on PCA components?** No. Clustering used the three scaled features; PCA is only for drawing.

**What does random_state do?** Fixes the random centroid initialisation so results repeat.

**What is n_init?** Number of restarts; the run with the lowest inertia is kept.

**Why exclude Gender?** It is binary; Euclidean distance and means are poorly suited to it.

**What are K-Means weaknesses?** K must be chosen, it is sensitive to outliers and scale, and it prefers spherical clusters.

**Are the cluster names produced by K-Means?** No. They come from rules applied to cluster averages.

**How does the predictor work?** It scales the new input with the same scaler and picks the nearest centroid. The model is not retrained.

**What is special about your project?** It checks why Elbow and Silhouette differ, and it can assign a new customer to a segment with a suggested strategy.
