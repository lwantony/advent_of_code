"""Configuration for March Madness scrapers and data sources."""

# Sports-Reference.com (respect rate limits; use a descriptive User-Agent)
BASE_URL = "https://www.sports-reference.com"
SCHOOL_STATS_URL = "https://www.sports-reference.com/cbb/seasons/men/{year}-school-stats.html"
TOURNAMENT_URL = "https://www.sports-reference.com/cbb/postseason/men/{year}-ncaa.html"

# Years to scrape for historical upset rates (tournament results)
UPSET_HISTORY_START = 2018
UPSET_HISTORY_END = 2025

# Current season year for team stats
CURRENT_SEASON_YEAR = 2026

# Request settings (be polite to the server)
REQUEST_DELAY_SECONDS = 2
USER_AGENT = "MarchMadnessPredictor/1.0 (Educational project; rate-limited)"

# Output paths
DATA_DIR = "data"
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
TEAM_STATS_FILE = "data/raw/team_stats_{year}.csv"
BRACKET_RESULTS_FILE = "data/raw/bracket_results_{year}.csv"
UPSET_RATES_FILE = "data/processed/upset_rates.csv"
COMBINED_DATASET_FILE = "data/processed/bracket_dataset.csv"
