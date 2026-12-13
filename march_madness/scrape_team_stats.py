"""
Scrape team standings and season stats from Sports-Reference.com (college basketball).
Saves per-game and advanced stats to CSV for use in bracket modeling.
"""

import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import (
    DATA_DIR,
    RAW_DIR,
    REQUEST_DELAY_SECONDS,
    SCHOOL_STATS_URL,
    TEAM_STATS_FILE,
    USER_AGENT,
)


def fetch_page(url: str) -> str | None:
    """Fetch HTML with rate limiting and polite User-Agent."""
    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as e:
        print(f"Request failed for {url}: {e}")
        return None


def parse_school_stats_table(html: str) -> pd.DataFrame | None:
    """
    Parse the school stats table from Sports-Reference.
    Handles both 'school_stats' (per-game) and 'advanced' (advanced stats) if present.
    """
    soup = BeautifulSoup(html, "lxml")

    # Primary table: school stats (per game)
    table = soup.find("table", id="school_stats")
    if not table:
        return None

    rows = table.find("tbody").find_all("tr") if table.find("tbody") else []
    records = []
    for tr in rows:
        if tr.get("class") and "thead" in tr.get("class", []):
            continue
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        row_dict = {}
        for c in cells:
            attr = c.get("data-stat")
            if attr:
                a = c.find("a", href=re.compile(r"/cbb/schools/"))
                if a and attr == "school_name":
                    row_dict["school_name"] = a.get_text(strip=True)
                    # Normalize team key from URL for joining (e.g. connecticut -> Connecticut)
                    href = a.get("href", "")
                    row_dict["school_key"] = href.split("/")[3] if "/schools/" in href else ""
                else:
                    row_dict[attr] = c.get_text(strip=True)
        if row_dict:
            records.append(row_dict)

    if not records:
        return None
    df = pd.DataFrame(records)
    # Numeric columns (Sports-Reference uses these data-stat names)
    numeric_cols = [
        "g", "wins", "losses", "wins_conf", "losses_conf", "pts_per_g", "opp_pts_per_g",
        "srs", "sos", "fg_per_g", "fga_per_g", "fg_pct", "fg2_per_g", "fg2a_per_g",
        "fg2_pct", "fg3_per_g", "fg3a_per_g", "fg3_pct", "ft_per_g", "fta_per_g",
        "ft_pct", "orb_per_g", "trb_per_g", "ast_per_g", "stl_per_g", "blk_per_g",
        "tov_per_g", "pf_per_g",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace("", None), errors="coerce")
    return df


def scrape_team_stats(year: int) -> pd.DataFrame | None:
    """Scrape team stats for a given season year. Returns DataFrame or None."""
    url = SCHOOL_STATS_URL.format(year=year)
    print(f"Fetching team stats for {year}: {url}")
    html = fetch_page(url)
    if not html:
        return None
    time.sleep(REQUEST_DELAY_SECONDS)
    df = parse_school_stats_table(html)
    if df is not None:
        df["season_year"] = year
    return df


def save_team_stats(df: pd.DataFrame, year: int) -> Path:
    """Save team stats to data/raw/team_stats_{year}.csv."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(TEAM_STATS_FILE.format(year=year))
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows to {path}")
    return path


def run(year: int | None = None) -> pd.DataFrame | None:
    """Scrape and save team stats for the given year (default from config)."""
    from config import CURRENT_SEASON_YEAR
    y = year or CURRENT_SEASON_YEAR
    df = scrape_team_stats(y)
    if df is not None:
        save_team_stats(df, y)
    return df


if __name__ == "__main__":
    run()
