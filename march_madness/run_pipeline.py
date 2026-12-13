"""
End-to-end pipeline: scrape team stats and bracket results, compute upset rates,
build the combined dataset, and train the bracket prediction model.
Run this once to populate data/ and train the model; then use predict_bracket for predictions.
"""

import argparse
from pathlib import Path

from config import (
    CURRENT_SEASON_YEAR,
    DATA_DIR,
    UPSET_HISTORY_END,
    UPSET_HISTORY_START,
)


def main():
    parser = argparse.ArgumentParser(description="March Madness data + model pipeline")
    parser.add_argument("--skip-scrape", action="store_true", help="Skip scraping; use existing CSVs")
    parser.add_argument("--bracket-years", type=str, default=None, help="Comma-separated years for brackets, e.g. 2015,2016,...,2024")
    parser.add_argument("--stats-year", type=int, default=None, help=f"Year for team stats (default {CURRENT_SEASON_YEAR})")
    parser.add_argument("--train", action="store_true", help="Train the prediction model after building dataset")
    parser.add_argument("--model", choices=["logistic", "forest"], default="logistic")
    args = parser.parse_args()

    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)

    if not args.skip_scrape:
        print("=== 1. Scraping team stats ===")
        from scrape_team_stats import run as scrape_team_stats
        scrape_team_stats(args.stats_year or CURRENT_SEASON_YEAR)

        print("\n=== 2. Scraping bracket results ===")
        from scrape_bracket_results import run as scrape_brackets
        if args.bracket_years:
            years = [int(y.strip()) for y in args.bracket_years.split(",")]
        else:
            years = list(range(UPSET_HISTORY_START, UPSET_HISTORY_END + 1))
        scrape_brackets(years)
    else:
        print("Skipping scrape (--skip-scrape). Using existing data/raw/*.csv")

    print("\n=== 3. Computing upset rates ===")
    from upset_rates import run as upset_rates_run
    if args.bracket_years:
        years = [int(y.strip()) for y in args.bracket_years.split(",")]
    else:
        years = None
    upset_rates_run(years)

    print("\n=== 4. Building combined dataset ===")
    from build_dataset import run as build_dataset_run
    build_dataset_run(
        team_stats_year=args.stats_year or CURRENT_SEASON_YEAR,
        bracket_years=years if args.bracket_years else None,
    )

    if args.train:
        print("\n=== 5. Training prediction model ===")
        from predict_bracket import run_full_pipeline
        run_full_pipeline(model_type=args.model)
        print("Done. Use predict_bracket.predict_matchup() for individual games.")
    else:
        print("\nRun with --train to train the model.")


if __name__ == "__main__":
    main()
