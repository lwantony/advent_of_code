"""
Compute historical upset rates from past NCAA tournament results.
An upset = lower-seeded team (higher seed number) beats higher-seeded team (lower seed number).
Produces tabular rates by seed differential and optionally by round.
"""

from pathlib import Path

import pandas as pd

from config import (
    BRACKET_RESULTS_FILE,
    DATA_DIR,
    PROCESSED_DIR,
    UPSET_HISTORY_END,
    UPSET_HISTORY_START,
    UPSET_RATES_FILE,
)


def load_bracket_results(years: list[int] | None = None) -> pd.DataFrame | None:
    """Load scraped bracket CSVs from data/raw/."""
    years = years or list(range(UPSET_HISTORY_START, UPSET_HISTORY_END + 1))
    dfs = []
    for y in years:
        path = Path(BRACKET_RESULTS_FILE.format(year=y))
        if path.exists():
            df = pd.read_csv(path)
            df["year"] = df["year"].astype(int)
            dfs.append(df)
    if not dfs:
        return None
    return pd.concat(dfs, ignore_index=True)


def compute_upset_rates(games: pd.DataFrame) -> pd.DataFrame:
    """
    From game-level results (winner_seed, loser_seed, upset), compute:
    - upset_rate_overall: P(upset) overall
    - upset_rate_by_seed_diff: P(upset) when seed_differential = |winner_seed - loser_seed|
      (e.g. 15 for 1-vs-16). upset = True when lower-seeded team (underdog) wins.
    """
    games = games.copy()
    # Magnitude of seed gap: high_seed = better (1), low_seed = worse (16) -> diff = 15
    games["seed_diff"] = games[["winner_seed", "loser_seed"]].max(axis=1) - games[["winner_seed", "loser_seed"]].min(axis=1)

    overall = games["upset"].mean()
    overall_count = len(games)

    by_diff = (
        games.groupby("seed_diff", as_index=False)
        .agg(upset_count=("upset", "sum"), total=("upset", "count"))
        .assign(upset_rate=lambda x: x["upset_count"] / x["total"])
    )
    by_diff = by_diff.rename(columns={"seed_diff": "seed_differential"})

    # Also round-based: approximate round from seed sum (first round: 1v16,2v15,...; second: etc.)
    # For simplicity we aggregate by seed_differential only; round can be added if bracket order is parsed
    return by_diff.assign(
        overall_upset_rate=overall,
        total_games=overall_count,
    )


def build_upset_lookup_table(rates_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a table that maps (high_seed, low_seed) -> historical P(low_seed wins).
    high_seed = better seed (e.g. 1), low_seed = worse seed (e.g. 16).
    So seed_differential = low_seed - high_seed (e.g. 15 for 1 vs 16).
    P(upset) = P(lower-seeded team wins) = rate we computed for that differential.
    """
    return rates_df[["seed_differential", "upset_rate", "total"]].copy()


def run(years: list[int] | None = None) -> pd.DataFrame:
    """Load bracket results, compute upset rates, save to data/processed/upset_rates.csv."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

    games = load_bracket_results(years)
    if games is None or len(games) == 0:
        print("No bracket result files found. Run scrape_bracket_results first.")
        return pd.DataFrame()

    rates = compute_upset_rates(games)
    path = Path(UPSET_RATES_FILE)
    rates.to_csv(path, index=False)
    print(f"Upset rates saved to {path}")
    print(rates.to_string())
    return rates


if __name__ == "__main__":
    run()
