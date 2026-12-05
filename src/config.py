"""Project-wide settings. All paths are relative to the project folder."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Mall_Customers.csv"
OUTPUT_DIR = ROOT / "outputs"
VIS_DIR = ROOT / "visualizations"

TEAM = [("Malaika Zahoor", "FA24B1-CS-072"), ("Tehreem Fayyaz", "FA24B1-CS-086"),
        ("Shiza Bibi", "FA24B1-CS-066"), ("Zukha Saeed", "FA24B1-CS-101"),
        ("Rimsha Ulfat", "FA24B1-CS-063")]
INSTRUCTOR = "Dr Nausheen Saba"
UNIVERSITY = "Fatima Jinnah Women University"

AGE = "Age"
INCOME = "Annual Income (k$)"
SPENDING = "Spending Score (1-100)"
GENDER = "Gender"

FEATURES = [AGE, INCOME, SPENDING]   # features used by the final model
K_RANGE = range(2, 11)               # values of K that are tested
RANDOM_STATE = 42                    # makes results reproducible
N_INIT = 10                          # K-Means restarts; the best run is kept
