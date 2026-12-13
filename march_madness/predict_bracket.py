"""
Train a model on the combined bracket dataset and predict outcomes for matchups.
Uses seed differential, historical upset rate, and team stats (when available) to
predict P(favorite wins). Can be used to fill a bracket by predicting each game.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import COMBINED_DATASET_FILE, PROCESSED_DIR, TEAM_STATS_FILE, UPSET_RATES_FILE


# Features for modeling (all numeric; target = favorite_won)
FEATURE_COLS = [
    "high_seed",
    "low_seed",
    "seed_differential",
    "hist_upset_rate",
    "high_seed_pts_per_g",
    "low_seed_pts_per_g",
    "high_seed_opp_pts_per_g",
    "low_seed_opp_pts_per_g",
    "high_seed_srs",
    "low_seed_srs",
    "high_seed_fg_pct",
    "low_seed_fg_pct",
]
TARGET_COL = "favorite_won"


def load_dataset() -> pd.DataFrame:
    """Load the combined bracket dataset."""
    path = Path(COMBINED_DATASET_FILE)
    if not path.exists():
        raise FileNotFoundError(f"Run build_dataset first to create {path}")
    return pd.read_csv(path)


def get_feature_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Return X, y, and list of feature names (only those present)."""
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df[TARGET_COL].values
    # Impute missing stats (e.g. teams without scraped stats)
    imp = SimpleImputer(strategy="median")
    X_imputed = imp.fit_transform(X)
    return X_imputed, y, available


def train_model(
    df: pd.DataFrame,
    model_type: str = "logistic",
) -> tuple[Pipeline, list[str]]:
    """
    Train a classifier to predict favorite_won (1 = higher seed wins, 0 = upset).
    Returns fitted pipeline and feature names (use same list for predict_matchup).
    """
    X, y, feature_names = get_feature_matrix(df)
    if X.shape[0] < 10:
        raise ValueError("Not enough samples. Scrape more years of bracket data.")

    steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
    if model_type == "forest":
        steps.append(("clf", RandomForestClassifier(n_estimators=100, random_state=42)))
    else:
        steps.append(("clf", LogisticRegression(max_iter=1000, random_state=42)))

    pipe = Pipeline(steps)
    pipe.fit(X, y)
    pipe.feature_names_ = feature_names  # so predict_matchup can use same columns

    # Cross-validation score
    scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    print(f"CV accuracy (5-fold): {scores.mean():.3f} (+/- {scores.std() * 2:.3f})")
    return pipe, feature_names


def predict_matchup(
    pipeline: Pipeline,
    high_seed: int,
    low_seed: int,
    hist_upset_rate: float,
    high_seed_pts_per_g: float | None = None,
    low_seed_pts_per_g: float | None = None,
    high_seed_opp_pts_per_g: float | None = None,
    low_seed_opp_pts_per_g: float | None = None,
    high_seed_srs: float | None = None,
    low_seed_srs: float | None = None,
    high_seed_fg_pct: float | None = None,
    low_seed_fg_pct: float | None = None,
    feature_names: list[str] | None = None,
) -> float:
    """
    Predict P(favorite wins) for one matchup. high_seed = better seed (e.g. 1), low_seed = worse (e.g. 16).
    Returns probability that the higher seed (favorite) wins.
    Use feature_names from train_model() so columns match training; defaults to pipeline.feature_names_ or FEATURE_COLS.
    """
    seed_diff = low_seed - high_seed
    row = {
        "high_seed": high_seed,
        "low_seed": low_seed,
        "seed_differential": seed_diff,
        "hist_upset_rate": hist_upset_rate,
        "high_seed_pts_per_g": high_seed_pts_per_g,
        "low_seed_pts_per_g": low_seed_pts_per_g,
        "high_seed_opp_pts_per_g": high_seed_opp_pts_per_g,
        "low_seed_opp_pts_per_g": low_seed_opp_pts_per_g,
        "high_seed_srs": high_seed_srs,
        "low_seed_srs": low_seed_srs,
        "high_seed_fg_pct": high_seed_fg_pct,
        "low_seed_fg_pct": low_seed_fg_pct,
    }
    cols = feature_names or getattr(pipeline, "feature_names_", None) or FEATURE_COLS
    X = np.array([[row.get(c, np.nan) for c in cols]])
    proba = pipeline.predict_proba(X)[0]
    return float(proba[1])


def load_upset_rates() -> pd.DataFrame:
    """Load upset rates by seed differential."""
    path = Path(UPSET_RATES_FILE)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def get_hist_upset_rate(high_seed: int, low_seed: int, rates_df: pd.DataFrame) -> float:
    """Look up historical upset rate for this seed pair. Default 0.5 if not found."""
    diff = low_seed - high_seed
    row = rates_df[rates_df["seed_differential"] == diff]
    if len(row) > 0:
        return float(row["upset_rate"].iloc[0])
    return 0.5


def run_full_pipeline(model_type: str = "logistic") -> Pipeline:
    """Load data, train model, and return fitted pipeline for use in bracket filling."""
    df = load_dataset()
    pipeline, _ = train_model(df, model_type=model_type)
    return pipeline


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train bracket prediction model")
    parser.add_argument("--model", choices=["logistic", "forest"], default="logistic")
    args = parser.parse_args()
    pipe = run_full_pipeline(model_type=args.model)
    # Example: predict 1 vs 16
    rates = load_upset_rates()
    p = predict_matchup(pipe, 1, 16, get_hist_upset_rate(1, 16, rates))
    print(f"Example: P(1-seed beats 16-seed) ≈ {p:.2f}")
