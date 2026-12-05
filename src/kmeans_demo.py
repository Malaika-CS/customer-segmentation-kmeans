"""K-Means written step by step with NumPy, only to animate how it works.

The final model of the project uses Scikit-learn (see clustering.py).
"""
import numpy as np


def kmeans_steps(X, k, seed=0, max_iter=30):
    """Return a list of (centres, labels), one entry per iteration."""
    rng = np.random.default_rng(seed)
    centres = X[rng.choice(len(X), size=k, replace=False)]
    history = []
    for _ in range(max_iter):
        distances = np.linalg.norm(X[:, None, :] - centres[None, :, :], axis=2)
        labels = distances.argmin(axis=1)                      # 1. assign
        history.append((centres, labels))
        updated = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centres[j]
                            for j in range(k)])                # 2. move centres
        if np.allclose(updated, centres):
            break
        centres = updated
    return history
