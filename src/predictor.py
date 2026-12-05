"""Assign a new customer to one of the final K-Means segments."""
import numpy as np
import pandas as pd

from src import config


def assign_customer(age, income, spending, scaler, centres):
    """Scale the input like the training data and find the nearest centroid.

    `centres` are the scaled centroids in final cluster order (cluster 1 first).
    Returns the cluster number and the distance to every centroid.
    """
    row = pd.DataFrame([[age, income, spending]], columns=config.FEATURES)
    point = scaler.transform(row)[0]
    distances = np.linalg.norm(centres - point, axis=1)
    return int(distances.argmin()) + 1, distances


def is_borderline(distances, ratio=0.8):
    """True when the second nearest centroid is almost as close as the nearest."""
    first, second = np.sort(distances)[:2]
    return bool(first / second > ratio)


def assign_many(frame, scaler, centres):
    """Assign every valid row of an uploaded table. Returns (result, rows_skipped)."""
    missing = [c for c in config.FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    values = frame[config.FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(values).all(axis=1)
    result = frame[valid].copy()
    result["Cluster"] = [assign_customer(*row, scaler, centres)[0] for row in values[valid].to_numpy()]
    return result, int((~valid).sum())
