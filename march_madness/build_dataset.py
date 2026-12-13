"""
Combine team stats, historical upset rates, and (optionally) matchup history into
a single tabular dataset for training a bracket prediction model.
Each row = one potential matchup with features for both teams and historical upset rate.
"""

from pathlib import Path

import pandas as pd

from config import (
    COMBINED_DATASET_FILE,
    CURRENT_SEASON_YEAR,
    DATA_DIR,
    PROCESSED_DIR,
    TEAM_STATS_FILE,
    UPSET_RATES_FILE,
)
from upset_rates import load_bracket_results, compute_upset_rates


def load_team_stats(year: int) -> pd.DataFrame | None:
    """Load team stats CSV for a season."""
    path = Path(TEAM_STATS_FILE.format(year=year))
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_upset_rates() -> pd.DataFrame | None:
    """Load processed upset rates (seed_differential -> upset_rate)."""
    path = Path(UPSET_RATES_FILE)
    if not path.exists():
        return None
    return pd.read_csv(path)


def normalize_school_name_for_join(name: str) -> str:
    """Normalize team name for joining (lowercase, strip)."""
    if pd.isna(name):
        return ""
    return str(name).strip().lower()


def build_matchup_dataset(
    team_stats_year: int | None = None,
    bracket_years: list[int] | None = None,
) -> pd.DataFrame:
    """
    Build a tabular dataset from historical bracket games:
    - For each past game we have winner_team, loser_team, winner_seed, loser_seed, upset.
    - Join team stats for winner and loser from the SAME season (game year = season year).
    - Join upset rate for the seed differential.
    - Target = 1 if higher-seed won (favorite won), 0 if upset (underdog won).
    So each row = one historical game with features from both teams + seed_diff_upset_rate.
    """
    games = load_bracket_results(bracket_years)
    if games is None or len(games) == 0:
        print("No bracket games found. Run scrape_bracket_results first.")
        return pd.DataFrame()

    upset_rates = load_upset_rates()
    if upset_rates is None or len(upset_rates) == 0:
        print("No upset rates found. Run upset_rates.run() first.")
        upset_rates = pd.DataFrame(columns=["seed_differential", "upset_rate", "total"])

    # We'll build one row per game: team_a (higher seed), team_b (lower seed), then features
    rows = []
    for _, g in games.iterrows():
        year = int(g["year"])
        winner_seed = int(g["winner_seed"])
        loser_seed = int(g["loser_seed"])
        # Higher seed = lower number = "favorite"
        high_seed, low_seed = min(winner_seed, loser_seed), max(winner_seed, loser_seed)
        seed_diff = low_seed - high_seed
        favorite_won = winner_seed < loser_seed  # winner had better seed
        # Get upset rate for this seed differential
        ur = upset_rates[upset_rates["seed_differential"] == seed_diff]
        hist_upset_rate = float(ur["upset_rate"].iloc[0]) if len(ur) > 0 else 0.5

        # Load team stats for this year (both teams)
        team_stats = load_team_stats(year)
        if team_stats is None:
            # Still add a row with seed info and hist rate, no team stats
            rows.append({
                "year": year,
                "high_seed": high_seed,
                "low_seed": low_seed,
                "seed_differential": seed_diff,
                "hist_upset_rate": hist_upset_rate,
                "favorite_won": int(favorite_won),
                "high_seed_pts_per_g": None,
                "low_seed_pts_per_g": None,
                "high_seed_opp_pts_per_g": None,
                "low_seed_opp_pts_per_g": None,
                "high_seed_srs": None,
                "low_seed_srs": None,
            })
            continue

        # Normalize keys for join: games have winner_key/loser_key (school_key from URL)
        winner_key = (g.get("winner_key") or "").strip().lower()
        loser_key = (g.get("loser_key") or "").strip().lower()
        if "school_key" in team_stats.columns:
            team_stats["_key"] = team_stats["school_key"].str.strip().str.lower()
        else:
            team_stats["_key"] = team_stats.get("school_name", "").apply(normalize_school_name_for_join)

        winner_stats = team_stats[team_stats["_key"] == winner_key]
        loser_stats = team_stats[team_stats["_key"] == loser_key]
        if winner_stats.empty:
            winner_stats = team_stats[team_stats["school_name"].str.strip().str.lower() == (g.get("winner_team") or "").strip().lower()]
        if loser_stats.empty:
            loser_stats = team_stats[team_stats["school_name"].str.strip().str.lower() == (g.get("loser_team") or "").strip().lower()]

        def get_stat(df: pd.DataFrame, col: str):
            if df.empty or col not in df.columns:
                return None
            return float(df[col].iloc[0])

        high_seed_team = winner_key if winner_seed == high_seed else loser_key
        low_seed_team = loser_key if winner_seed == high_seed else winner_key
        high_stats = winner_stats if winner_seed == high_seed else loser_stats
        low_stats = loser_stats if winner_seed == high_seed else winner_stats

        rows.append({
            "year": year,
            "high_seed": high_seed,
            "low_seed": low_seed,
            "seed_differential": seed_diff,
            "hist_upset_rate": hist_upset_rate,
            "favorite_won": int(favorite_won),
            "high_seed_pts_per_g": get_stat(high_stats, "pts_per_g"),
            "low_seed_pts_per_g": get_stat(low_stats, "pts_per_g"),
            "high_seed_opp_pts_per_g": get_stat(high_stats, "opp_pts_per_g"),
            "low_seed_opp_pts_per_g": get_stat(low_stats, "opp_pts_per_g"),
            "high_seed_srs": get_stat(high_stats, "srs"),
            "low_seed_srs": get_stat(low_stats, "srs"),
            "high_seed_fg_pct": get_stat(high_stats, "fg_pct"),
            "low_seed_fg_pct": get_stat(low_stats, "fg_pct"),
        })

    df = pd.DataFrame(rows)
    return df


def run(team_stats_year: int | None = None, bracket_years: list[int] | None = None) -> pd.DataFrame:
    """Build combined dataset and save to data/processed/bracket_dataset.csv."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(PROCESSED_DIR).mkdir(parents=True, exist_ok=True)

    df = build_matchup_dataset(
        team_stats_year=team_stats_year or CURRENT_SEASON_YEAR,
        bracket_years=bracket_years,
    )
    if df.empty:
        return df
    path = Path(COMBINED_DATASET_FILE)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} matchup rows to {path}")
    return df


if __name__ == "__main__":
    run()
