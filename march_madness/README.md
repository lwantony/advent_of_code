# March Madness Bracket Predictor

Python pipeline that scrapes team standings and stats, computes historical upset rates, and builds a tabular dataset to train a bracket prediction model.

## Setup

```bash
cd march_madness
pip install -r requirements.txt
```

## Data Sources

- **Team stats & standings**: [Sports-Reference.com](https://www.sports-reference.com/cbb/seasons/men/) — per-game and advanced stats by school.
- **Bracket results**: [Sports-Reference.com NCAA postseason](https://www.sports-reference.com/cbb/postseason/men/) — game results with seeds and scores for computing upsets.

Scraping is rate-limited (2 seconds between requests). Respect the site’s terms of use.

## Pipeline

1. **Scrape team stats** — `scrape_team_stats.py`  
   Fetches the school stats table for a given season (e.g. current year).

2. **Scrape bracket results** — `scrape_bracket_results.py`  
   Fetches tournament pages for multiple years and extracts winner/loser, seeds, and scores.  
   An **upset** = lower-seeded team (higher seed number) beats the higher-seeded team.

3. **Upset rates** — `upset_rates.py`  
   Aggregates historical games by seed differential and computes P(upset) for each (e.g. 1 vs 16, 2 vs 15).

4. **Build dataset** — `build_dataset.py`  
   Combines bracket games with team stats (joined by year and school) and historical upset rate into one table.  
   Each row = one past game with features for both teams and target = favorite won (1) or upset (0).

5. **Predict** — `predict_bracket.py`  
   Trains a classifier (logistic regression or random forest) on the combined dataset and exposes `predict_matchup(high_seed, low_seed, ...)` for P(favorite wins).

## Run Everything

```bash
# Scrape, build dataset, and train model (may take a few minutes due to rate limiting)
python run_pipeline.py --train

# Use existing CSVs only (no scraping)
python run_pipeline.py --skip-scrape --train

# Custom bracket years and stats year
python run_pipeline.py --bracket-years 2015,2016,2017,2018,2019,2020,2021,2022,2023,2024 --stats-year 2024 --train --model forest
```

## Outputs

| Path | Description |
|------|-------------|
| `data/raw/team_stats_YYYY.csv` | Team stats for one season |
| `data/raw/bracket_results_YYYY.csv` | Game-level bracket results (winner/loser, seeds, upset flag) |
| `data/processed/upset_rates.csv` | Historical upset rate by seed differential |
| `data/processed/bracket_dataset.csv` | Combined tabular dataset for modeling |

## Example: Predict One Game

```python
from predict_bracket import run_full_pipeline, predict_matchup, load_upset_rates, get_hist_upset_rate

pipe = run_full_pipeline(model_type="logistic")
rates = load_upset_rates()
p = predict_matchup(pipe, 1, 16, get_hist_upset_rate(1, 16, rates))
print(f"P(1-seed beats 16-seed) ≈ {p:.2f}")
```

## Config

Edit `config.py` to change:

- `UPSET_HISTORY_START` / `UPSET_HISTORY_END` — years of bracket data to scrape
- `CURRENT_SEASON_YEAR` — season used for team stats
- `REQUEST_DELAY_SECONDS` — delay between requests (be polite)
