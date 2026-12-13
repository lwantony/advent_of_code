"""
Scrape NCAA tournament bracket results from Sports-Reference.com.
Extracts game results with seeds and scores to compute winners/losers and upset flags.
"""

import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import (
    BRACKET_RESULTS_FILE,
    DATA_DIR,
    RAW_DIR,
    REQUEST_DELAY_SECONDS,
    TOURNAMENT_URL,
    USER_AGENT,
)


def fetch_page(url: str) -> str | None:
    """Fetch HTML with rate limiting."""
    headers = {"User-Agent": USER_AGENT}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as e:
        print(f"Request failed for {url}: {e}")
        return None


def _team_key_from_href(href: str) -> str:
    """Extract school key from Sports-Reference href (e.g. /cbb/schools/connecticut/men/2024.html -> connecticut)."""
    if not href or "/schools/" not in href:
        return ""
    parts = href.split("/")
    try:
        idx = parts.index("schools")
        return parts[idx + 1] if idx + 1 < len(parts) else ""
    except ValueError:
        return ""


def _parse_bracket_games_regex(html: str, year: int) -> list[dict]:
    """Fallback: extract seed, team, score, boxscore from HTML with regex (same boxscore = same game)."""
    # Pattern: optional whitespace, seed (1-2 digits), then <a href="/cbb/schools/.../men/...">Team</a> then <a href="/cbb/boxscores/...">score</a>
    # We match each "seed school_link score_link" and group by score_link href
    pattern = re.compile(
        r'(\d{1,2})\s*<a\s+href="(/cbb/schools/[^"]+)"[^>]*>([^<]+)</a>\s*<a\s+href="(/cbb/boxscores/[^"]+)"[^>]*>(\d+)</a>',
        re.IGNORECASE,
    )
    matches = pattern.findall(html)
    games = []
    for m in matches:
        seed, school_href, team_name, box_href, score = m
        games.append({
            "boxscore_href": box_href,
            "seed": int(seed),
            "team_name": team_name.strip(),
            "school_key": school_href.split("/")[3] if "/schools/" in school_href else "",
            "score": int(score),
            "year": year,
        })
    return games


def parse_bracket_games(html: str, year: int) -> list[dict]:
    """
    Parse bracket page for game results. Each game has two rows: seed, team link, score link.
    Pairs rows that share the same boxscore URL into games; computes winner/loser and upset flag.
    """
    # Try regex first (reliable for Sports-Reference markup)
    games = _parse_bracket_games_regex(html, year)

    if not games:
        # Fallback: BeautifulSoup – find boxscore links with numeric text, then find preceding school link and seed
        soup = BeautifulSoup(html, "lxml")
        boxscore_links = soup.find_all("a", href=re.compile(r"/cbb/boxscores/\d{4}-\d{2}-\d{2}"))
        for link in boxscore_links:
            href = link.get("href", "")
            score_text = link.get_text(strip=True)
            if not score_text.isdigit():
                continue
            score = int(score_text)
            parent = link.parent
            for _ in range(6):
                if parent is None:
                    break
                school_a = parent.find("a", href=re.compile(r"/cbb/schools/.*/men/"))
                if school_a:
                    team_name = school_a.get_text(strip=True)
                    # Find seed: often a direct text sibling or in a span before the link
                    seed = None
                    prev = school_a.find_previous()
                    while prev and seed is None:
                        t = getattr(prev, "get_text", lambda: str(prev))()
                        if isinstance(prev, str):
                            t = prev
                        m = re.search(r"\b(\d{1,2})\s*$", str(t).strip())
                        if m and 1 <= int(m.group(1)) <= 16:
                            seed = int(m.group(1))
                        prev = getattr(prev, "find_previous", lambda: None)() if prev != school_a else None
                    if seed is not None:
                        games.append({
                            "boxscore_href": href,
                            "seed": seed,
                            "team_name": team_name,
                            "school_key": _team_key_from_href(school_a.get("href", "")),
                            "score": score,
                            "year": year,
                        })
                    break
                parent = parent.parent

    # Group by boxscore_href and build one row per game
    by_game: dict[str, list[dict]] = {}
    for g in games:
        by_game.setdefault(g["boxscore_href"], []).append(g)

    result_rows = []
    for href, pair in by_game.items():
        if len(pair) != 2:
            continue
        a, b = pair[0], pair[1]
        if a["score"] > b["score"]:
            winner, loser = a, b
        else:
            loser, winner = a, b
        result_rows.append({
            "year": year,
            "winner_seed": winner["seed"],
            "winner_team": winner["team_name"],
            "winner_key": winner["school_key"],
            "winner_score": winner["score"],
            "loser_seed": loser["seed"],
            "loser_team": loser["team_name"],
            "loser_key": loser["school_key"],
            "loser_score": loser["score"],
            "upset": loser["seed"] < winner["seed"],
        })
    return result_rows


def scrape_bracket_year(year: int) -> pd.DataFrame | None:
    """Scrape one year of bracket results."""
    url = TOURNAMENT_URL.format(year=year)
    print(f"Fetching bracket for {year}: {url}")
    html = fetch_page(url)
    if not html:
        return None
    time.sleep(REQUEST_DELAY_SECONDS)
    rows = parse_bracket_games(html, year)
    if not rows:
        return None
    return pd.DataFrame(rows)


def save_bracket_results(df: pd.DataFrame, year: int) -> Path:
    """Save bracket results to data/raw/bracket_results_{year}.csv."""
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    path = Path(BRACKET_RESULTS_FILE.format(year=year))
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} games to {path}")
    return path


def run(years: list[int] | None = None) -> pd.DataFrame | None:
    """Scrape bracket results for given years. Returns combined DataFrame."""
    from config import UPSET_HISTORY_END, UPSET_HISTORY_START
    years = years or list(range(UPSET_HISTORY_START, UPSET_HISTORY_END + 1))
    all_dfs = []
    for y in years:
        df = scrape_bracket_year(y)
        if df is not None and len(df) > 0:
            save_bracket_results(df, y)
            all_dfs.append(df)
    if not all_dfs:
        return None
    combined = pd.concat(all_dfs, ignore_index=True)
    return combined


if __name__ == "__main__":
    run()
