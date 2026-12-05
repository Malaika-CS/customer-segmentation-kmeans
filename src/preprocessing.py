"""Dataset loading, inspection, cleaning and feature scaling."""
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import config


def load_data(path=config.DATA_PATH):
    """Read the CSV file and check that the expected columns exist."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    # Some copies of this dataset call the Gender column "Genre".
    df = df.rename(columns={"Genre": config.GENDER})
    missing = {"CustomerID", config.GENDER, *config.FEATURES} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


def inspect_data(df):
    """One row per column: data type, missing values and unique values."""
    return pd.DataFrame({
        "data_type": df.dtypes.astype(str),
        "missing_values": df.isna().sum(),
        "unique_values": df.nunique(),
    })


def clean_data(df):
    """Remove duplicate rows and rows with missing model features."""
    report = {
        "rows_before": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["CustomerID"].duplicated().sum()),
    }
    clean = df.drop_duplicates().dropna(subset=config.FEATURES).reset_index(drop=True)
    for column in config.FEATURES:
        if not pd.api.types.is_numeric_dtype(clean[column]):
            raise TypeError(f"Column '{column}' must be numeric.")
    report["rows_after"] = len(clean)
    return clean, report


def scale_features(df, features=config.FEATURES):
    """Standardise features to mean 0 and standard deviation 1."""
    scaler = StandardScaler()
    return scaler.fit_transform(df[features]), scaler
