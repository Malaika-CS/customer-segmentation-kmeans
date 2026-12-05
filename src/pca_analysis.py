"""Principal Component Analysis, used only to draw the clusters in 2D."""
import pandas as pd
from sklearn.decomposition import PCA

from src import config


def apply_pca(X, centres):
    """Project scaled data and cluster centres onto two principal components."""
    pca = PCA(n_components=2)
    points = pca.fit_transform(X)
    loadings = pd.DataFrame(pca.components_.T, index=config.FEATURES, columns=["PC1", "PC2"])
    return {"points": points, "centres": pca.transform(centres),
            "variance": pca.explained_variance_ratio_, "loadings": loadings}
