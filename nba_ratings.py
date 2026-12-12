"""
NBA player rating app.

Fetches per-game stats from NBA.com (via the nba_api package), rates every
player 1-10 in 10 categories using dense ranking, and writes index.html: a
single self-contained, phone-friendly, sortable table.

Setup (once):   pip install nba_api pandas
Run:            python nba_ratings.py
Then open:      index.html
"""
import json
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
SEASON = "2026-27"

# Where the stats come from: "espn" (works from GitHub's servers) or
# "nba" (NBA.com, which blocks cloud servers but works from your own computer).
DATA_SOURCE = "espn"
ESPN_SEASON = 2027   # ESPN names a season by the year it ENDS (2026-27 -> 2027)

# "Qualified players only" view (the on/off switch on the page).
# A player must meet BOTH of these to appear in that view:
MIN_GP_PCT = 0.50   # at least 50% of their team's games played
MIN_MPG = 15.0      # at least 15 minutes per game
# In that view, a shooting % is only rated if the player takes at least this
# many attempts per game; otherwise that category gets a 1.
MIN_ATTEMPTS_PER_GAME = {"FG_PCT": 3.0, "FT_PCT": 1.0, "FG3_PCT": 1.0}

# (key, label, source column, lower_is_better, display format)
CATEGORIES = [
    ("ppg", "PPG", "PTS", False, "1d"),
    ("rpg", "RPG", "REB", False, "1d"),
    ("apg", "APG", "AST", False, "1d"),
    ("spg", "SPG", "STL", False, "1d"),
    ("bpg", "BPG", "BLK", False, "1d"),
    ("fgp", "FG%", "FG_PCT", False, "pct"),
    ("ftp", "FT%", "FT_PCT", False, "pct"),
    ("tpp", "3P%", "FG3_PCT", False, "pct"),
    ("dur", "GP%", "DUR", False, "pct"),   # games played / team games played
    ("tov", "TO", "TOV", True, "1d"),      # inverted: fewer turnovers = better
]


# More stats people can switch on in the "Custom" panel. Same shape as above plus
# emoji, title and a group name.  (key, label, column, lower_is_better, format, emoji, title, group)
EXTRA_STATS = [
    ("tpm", "3PM", "FG3M", False, "1d", "🏹", "3-pointers made per game", "Shooting"),
    ("tpa", "3PA", "FG3A", False, "1d", "🚀", "3-pointers attempted per game", "Shooting"),
    ("ftm", "FTM", "FTM", False, "1d", "✔️", "Free throws made per game", "Shooting"),
    ("fta", "FTA", "FTA", False, "1d", "🙌", "Free throws attempted per game", "Shooting"),
    ("fgm", "FGM", "FGM", False, "1d", "🏀", "Field goals made per game", "Shooting"),
    ("fga", "FGA", "FGA", False, "1d", "📤", "Field goals attempted per game", "Shooting"),
    ("ts", "TS%", "TS", False, "pct", "💎", "True shooting %", "Shooting"),
    ("efg", "eFG%", "EFG", False, "pct", "📈", "Effective field goal %", "Shooting"),
    ("oreb", "OREB", "OREB", False, "1d", "🔁", "Offensive rebounds per game", "Rebounding"),
    ("dreb", "DREB", "DREB", False, "1d", "🧤", "Defensive rebounds per game", "Rebounding"),
    ("pra", "PRA", "PRA", False, "1d", "⭐", "Points + rebounds + assists per game", "Scoring"),
    ("atr", "A/TO", "ATR", False, "2d", "🧠", "Assist-to-turnover ratio", "Playmaking"),
    ("stk", "STK", "STK", False, "1d", "🕸️", "Steals + blocks per game", "Defense"),
    ("pf", "PF", "PF", True, "1d", "🚩", "Fewest fouls per game", "Defense"),
    ("min", "MPG", "MIN", False, "1d", "⏱️", "Minutes per game", "Other"),
    # season totals
    ("tpts", "Tot PTS", "T_PTS", False, "int", "🔥", "Total points", "Totals"),
    ("treb", "Tot REB", "T_REB", False, "int", "💪", "Total rebounds", "Totals"),
    ("tast", "Tot AST", "T_AST", False, "int", "🤝", "Total assists", "Totals"),
    ("tstl", "Tot STL", "T_STL", False, "int", "🖐️", "Total steals", "Totals"),
    ("tblk", "Tot BLK", "T_BLK", False, "int", "🛡️", "Total blocks", "Totals"),
    ("ttov", "Tot TO", "T_TOV", True, "int", "🔒", "Fewest total turnovers", "Totals"),
    ("t3pm", "Tot 3PM", "T_3PM", False, "int", "🏹", "Total 3-pointers made", "Totals"),
    ("t3pa", "Tot 3PA", "T_3PA", False, "int", "🚀", "Total 3-pointers attempted", "Totals"),
    ("tfgm", "Tot FGM", "T_FGM", False, "int", "🏀", "Total field goals made", "Totals"),
    ("tfga", "Tot FGA", "T_FGA", False, "int", "📤", "Total field goals attempted", "Totals"),
    ("tftm", "Tot FTM", "T_FTM", False, "int", "✔️", "Total free throws made", "Totals"),
    ("tfta", "Tot FTA", "T_FTA", False, "int", "🙌", "Total free throws attempted", "Totals"),
    ("tpf", "Tot PF", "T_PF", True, "int", "🚩", "Fewest total fouls", "Totals"),
    ("tmin", "Tot MIN", "T_MIN", False, "int", "⏱️", "Total minutes played", "Totals"),
    ("gp", "GP", "GP", False, "int", "📅", "Games played", "Totals"),
    ("dd", "DD", "DD", False, "int", "✌️", "Double-doubles (season total)", "Totals"),
    ("td", "TD", "TD", False, "int", "🤯", "Triple-doubles (season total)", "Totals"),
]
STAT_GROUP = {"ppg": "Scoring", "rpg": "Rebounding", "apg": "Playmaking", "spg": "Defense",
              "bpg": "Defense", "fgp": "Shooting", "ftp": "Shooting", "tpp": "Shooting",
              "dur": "Other", "tov": "Playmaking"}
ALL_STATS = CATEGORIES + [(k, l, c, lo, kd) for k, l, c, lo, kd, *_ in EXTRA_STATS]


def _decimals(kind):
    return 3 if kind == "pct" else 0 if kind == "int" else 2 if kind == "2d" else 1


# Emoji + full title shown on the front page for each category.
CATEGORY_INFO = {
    "ppg": ("🔥", "Points per game"),
    "rpg": ("💪", "Rebounds per game"),
    "apg": ("🤝", "Assists per game"),
    "spg": ("🖐️", "Steals per game"),
    "bpg": ("🛡️", "Blocks per game"),
    "fgp": ("🎯", "Field goal %"),
    "ftp": ("💸", "Free throw %"),
    "tpp": ("👌", "3-point %"),
    "dur": ("🔋", "Durability (games played %)"),
    "tov": ("🔒", "Fewest turnovers per game"),
}


# Team names so you can search "lakers", "los angeles lakers", "LAL", etc.
# (code, full name, extra search words, other codes ESPN / NBA.com may use)
_TEAMS = [
    ("ATL", "Atlanta Hawks", "", ()), ("BOS", "Boston Celtics", "", ()),
    ("BKN", "Brooklyn Nets", "", ("BRK",)), ("CHA", "Charlotte Hornets", "", ("CHO",)),
    ("CHI", "Chicago Bulls", "", ()), ("CLE", "Cleveland Cavaliers", "cavs", ()),
    ("DAL", "Dallas Mavericks", "mavs", ()), ("DEN", "Denver Nuggets", "", ()),
    ("DET", "Detroit Pistons", "", ()), ("GSW", "Golden State Warriors", "", ("GS",)),
    ("HOU", "Houston Rockets", "", ()), ("IND", "Indiana Pacers", "", ()),
    ("LAC", "Los Angeles Clippers", "la clippers", ()),
    ("LAL", "Los Angeles Lakers", "la lakers", ()),
    ("MEM", "Memphis Grizzlies", "", ()), ("MIA", "Miami Heat", "", ()),
    ("MIL", "Milwaukee Bucks", "", ()), ("MIN", "Minnesota Timberwolves", "wolves", ()),
    ("NOP", "New Orleans Pelicans", "pels", ("NO",)), ("NYK", "New York Knicks", "", ("NY",)),
    ("OKC", "Oklahoma City Thunder", "", ()), ("ORL", "Orlando Magic", "", ()),
    ("PHI", "Philadelphia 76ers", "sixers", ()), ("PHX", "Phoenix Suns", "", ("PHO",)),
    ("POR", "Portland Trail Blazers", "blazers", ()), ("SAC", "Sacramento Kings", "", ()),
    ("SAS", "San Antonio Spurs", "", ("SA",)), ("TOR", "Toronto Raptors", "", ()),
    ("UTA", "Utah Jazz", "", ("UTAH",)), ("WAS", "Washington Wizards", "", ("WSH",)),
]
TEAM_ABBR = {name: canon for canon, name, _extra, _others in _TEAMS}   # "Boston Celtics" -> "BOS"
# ESPN's logo files are named by its own short codes (gs, ny, sa, no, utah, wsh).
_LOGO = {"GSW": "gs", "NYK": "ny", "SAS": "sa", "NOP": "no", "UTA": "utah", "WAS": "wsh"}
TEAM_LOOKUP = {code: {"n": name, "a": extra, "l": _LOGO.get(canon, canon.lower())}
               for canon, name, extra, others in _TEAMS
               for code in (canon, *others)}


ESPN_PHOTO = "https://a.espncdn.com/i/headshots/nba/players/full/{}.png"


# ---------------------------------------------------------------- positions
def to_groups(pos):
    """'PG' -> 'G', 'PF' -> 'F', 'C' -> 'C', 'G-F' -> 'GF'. Unknown -> ''."""
    if not pos:
        return ""
    t = str(pos).upper()
    found = set()
    if "GUARD" in t:
        found.add("G")
    if "FORWARD" in t:
        found.add("F")
    if "CENTER" in t:
        found.add("C")
    for tok in re.split(r"[^A-Z]+", t):
        if tok in ("PG", "SG", "G"):
            found.add("G")
        elif tok in ("SF", "PF", "F"):
            found.add("F")
        elif tok == "C":
            found.add("C")
        elif tok in ("GF", "FG"):
            found.update("GF")
        elif tok in ("FC", "CF"):
            found.update("FC")
    return "".join(c for c in "GFC" if c in found)


# ---------------------------------------------------------------- scoring
def tier_score(rank):
    """Dense rank -> 1-10 score. Unranked (NaN) -> 1."""
    if pd.isna(rank):
        return 1
    rank = int(rank)
    if rank == 1:
        return 10
    if rank <= 5:
        return 9
    if rank >= 41:
        return 1
    return 8 - (rank - 6) // 5  # 6-10 -> 8, 11-15 -> 7, ... 36-40 -> 2


def rate_column(series, lower_is_better=False):
    """Dense ranking: tied values share a rank, next value is rank + 1."""
    ranks = series.rank(method="dense", ascending=lower_is_better)
    return ranks.apply(tier_score)


def fmt(value, kind):
    if pd.isna(value):
        return "—"
    return f"{value * 100:.1f}%" if kind == "pct" else f"{value:.1f}"


def compute_ratings(players, teams, qualified_only=False):
    """players / teams are the raw NBA.com per-game DataFrames.
    qualified_only=True drops low-games / low-minutes players BEFORE ranking."""
    df = players.copy()
    if "PLAYER_ID" not in df:
        df["PLAYER_ID"] = df.index.astype(str)
    if "POS" not in df:
        df["POS"] = ""
    if "PHOTO" not in df:  # NBA.com headshots (used when DATA_SOURCE = "nba")
        df["PHOTO"] = df["PLAYER_ID"].map(
            lambda i: f"https://cdn.nba.com/headshots/nba/latest/1040x760/{i}.png")

    # Durability = games played / team games played (capped at 100%)
    team_gp = dict(zip(teams["TEAM_ID"], teams["GP"]))
    df["TEAM_GP"] = df["TEAM_ID"].map(team_gp)
    df["DUR"] = (df["GP"] / df["TEAM_GP"]).clip(upper=1.0)

    # Extra stats: "made" counts come from ESPN, or attempts x percentage if missing.
    for made, att, pct in (("FGM", "FGA", "FG_PCT"), ("FG3M", "FG3A", "FG3_PCT"), ("FTM", "FTA", "FT_PCT")):
        if made not in df:
            df[made] = np.nan
        df[made] = df[made].fillna(df[att] * df[pct].fillna(0))
    for col in ("OREB", "DREB", "PF", "DD", "TD"):
        if col not in df:
            df[col] = np.nan
    for tcol, pcol in (("T_PTS", "PTS"), ("T_REB", "REB"), ("T_AST", "AST"), ("T_STL", "STL"),
                       ("T_BLK", "BLK"), ("T_TOV", "TOV"), ("T_PF", "PF"), ("T_MIN", "MIN"),
                       ("T_FGM", "FGM"), ("T_FGA", "FGA"), ("T_FTM", "FTM"), ("T_FTA", "FTA"),
                       ("T_3PM", "FG3M"), ("T_3PA", "FG3A")):
        if tcol not in df:
            df[tcol] = np.nan
        df[tcol] = df[tcol].fillna(df[pcol] * df["GP"])
    df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
    df["STK"] = df["STL"] + df["BLK"]
    df["ATR"] = df["AST"] / df["TOV"].clip(lower=0.1)
    denom = 2 * (df["FGA"] + 0.44 * df["FTA"])
    df["TS"] = (df["PTS"] / denom).where(denom > 0)
    df["EFG"] = ((df["FGM"] + 0.5 * df["FG3M"]) / df["FGA"]).where(df["FGA"] > 0)

    # Qualified view: remove low-games / low-minutes players before ranking,
    # so everyone left is ranked only against other qualified players.
    if qualified_only:
        df = df[(df["DUR"] >= MIN_GP_PCT) & (df["MIN"] >= MIN_MPG)].copy()

    # NBA.com reports 0.0% for zero attempts; treat that as "no rating".
    for pct, att in (("FG_PCT", "FGA"), ("FT_PCT", "FTA"), ("FG3_PCT", "FG3A")):
        no_data = df[att] <= 0
        if qualified_only:
            no_data = no_data | (df[att] < MIN_ATTEMPTS_PER_GAME[pct])
        df.loc[no_data, pct] = np.nan
    if qualified_only:   # same shot minimum for the shooting-efficiency stats
        df.loc[df["FGA"] < MIN_ATTEMPTS_PER_GAME["FG_PCT"], ["TS", "EFG"]] = np.nan

    # Round to the precision shown on NBA.com so ties match what you see.
    for _, _, col, _, kind in ALL_STATS:
        df[col] = df[col].round(_decimals(kind))

    # Score each category, then total (equal weights, max 100).
    for key, _, col, lower, _ in CATEGORIES:
        df["s_" + key] = rate_column(df[col], lower)
    df["OVERALL"] = df[["s_" + c[0] for c in CATEGORIES]].sum(axis=1)

    rows = []
    for _, r in df.sort_values("OVERALL", ascending=False).iterrows():
        photo = r.get("PHOTO")
        if photo == ESPN_PHOTO.format(r["PLAYER_ID"]):
            photo = ""   # the page rebuilds this standard link itself
        rows.append({
            "id": str(r["PLAYER_ID"]),
            "pos": r["POS"] if isinstance(r["POS"], str) else "",
            "g": to_groups(r["POS"]) if isinstance(r["POS"], str) else "",
            "photo": photo if isinstance(photo, str) else "",
            "name": r["PLAYER_NAME"],
            "team": r["TEAM_ABBREVIATION"],
            "mpg": f"{r['MIN']:.1f}",
            "gp": int(r["GP"]),
            "overall": int(r["OVERALL"]),
            "s": {c[0]: int(r["s_" + c[0]]) for c in CATEGORIES},
            "v": {c[0]: fmt(r[c[2]], c[4]) for c in CATEGORIES},
            "n": {c[0]: (None if pd.isna(r[c[2]]) else float(r[c[2]])) for c in ALL_STATS},
        })
    return rows


# ---------------------------------------------------------------- fetching
# ESPN names for each stat we need (first match wins; case-insensitive).
ESPN_STATS = {
    "GP": ["gamesPlayed"],
    "MIN": ["avgMinutes", "minutesPerGame"],
    "PTS": ["avgPoints", "pointsPerGame"],
    "REB": ["avgRebounds", "reboundsPerGame"],
    "AST": ["avgAssists", "assistsPerGame"],
    "STL": ["avgSteals", "stealsPerGame"],
    "BLK": ["avgBlocks", "blocksPerGame"],
    "TOV": ["avgTurnovers", "turnoversPerGame"],
    "FGA": ["avgFieldGoalsAttempted"],
    "FG_PCT": ["fieldGoalPct"],
    "FTA": ["avgFreeThrowsAttempted"],
    "FT_PCT": ["freeThrowPct"],
    "FG3A": ["avgThreePointFieldGoalsAttempted"],
    "FG3_PCT": ["threePointFieldGoalPct", "threePointPct"],
}
# Optional: used when ESPN's feed has them, otherwise worked out or left blank.
ESPN_OPTIONAL = {
    "FGM": ["avgFieldGoalsMade"],
    "FG3M": ["avgThreePointFieldGoalsMade"],
    "FTM": ["avgFreeThrowsMade"],
    "OREB": ["avgOffensiveRebounds", "avgOffRebounds", "avgOffReb", "offensiveReboundsPerGame"],
    "DREB": ["avgDefensiveRebounds", "avgDefRebounds", "avgDefReb", "defensiveReboundsPerGame"],
    "PF": ["avgFouls", "avgPersonalFouls"],
    "DD": ["doubleDouble", "doubleDoubles"],
    "TD": ["tripleDouble", "tripleDoubles"],
    # season totals (ESPN's feed has these as plain names)
    "T_PTS": ["points"], "T_REB": ["rebounds"], "T_AST": ["assists"], "T_STL": ["steals"],
    "T_BLK": ["blocks"], "T_TOV": ["turnovers"], "T_PF": ["fouls"], "T_MIN": ["minutes"],
    "T_FGM": ["fieldGoalsMade"], "T_FGA": ["fieldGoalsAttempted"],
    "T_FTM": ["freeThrowsMade"], "T_FTA": ["freeThrowsAttempted"],
    "T_3PM": ["threePointFieldGoalsMade"], "T_3PA": ["threePointFieldGoalsAttempted"],
}
ESPN_URL = ("https://site.web.api.espn.com/apis/common/v3/sports/"
            "basketball/nba/statistics/byathlete")


def _raw_position(a):
    p = a.get("position")
    if isinstance(p, dict):
        p = p.get("abbreviation") or p.get("displayName") or p.get("name")
    if not p:
        p = a.get("positionAbbreviation")
    return str(p) if p else ""


def fetch_roster_positions():
    """Backup plan: read each team's roster page, which lists every position."""
    import time
    import requests

    base = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; nba-ratings)"}
    teams = requests.get(base + "/teams", headers=headers, timeout=30).json()
    ids = [t["team"]["id"] for t in teams["sports"][0]["leagues"][0]["teams"]]
    found = {}

    def record(a):
        pos = a.get("position")
        if isinstance(pos, dict):
            pos = pos.get("abbreviation") or pos.get("displayName") or pos.get("name")
        if pos and a.get("id"):
            found[str(a["id"])] = str(pos)

    for tid in ids:
        data = requests.get(f"{base}/teams/{tid}/roster", headers=headers, timeout=30).json()
        for a in data.get("athletes", []):
            if isinstance(a, dict) and "items" in a:   # grouped layout
                for b in a["items"]:
                    record(b)
            elif isinstance(a, dict):
                record(a)
        time.sleep(0.3)
    return found


def fill_positions(df):
    """Use positions from the stats feed; if most are missing, use rosters."""
    if (df["POS"].str.len() > 0).mean() >= 0.8:
        return df
    try:
        pos = fetch_roster_positions()
    except Exception as e:
        print("Warning: could not load player positions:", e)
        return df
    df["POS"] = [p if p else pos.get(str(i), "") for p, i in zip(df["POS"], df["PLAYER_ID"])]
    return df


def team_key(code):
    """One name per team, whether ESPN says 'GS' or NBA.com says 'GSW'."""
    code = str(code)
    return TEAM_LOOKUP.get(code.upper(), {}).get("n") or code


def fetch_team_games(season=None):
    """Real games played by each team, from ESPN's standings (wins + losses)."""
    import requests

    url = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; nba-ratings)"}
    data = requests.get(url, params={"season": season or ESPN_SEASON}, headers=headers,
                        timeout=30).json()
    games = {}

    def walk(node):
        for e in (node.get("standings") or {}).get("entries", []):
            team = e.get("team") or {}
            st = {x.get("name"): x.get("value") for x in e.get("stats", [])}
            gp = st.get("gamesPlayed")
            if gp is None and st.get("wins") is not None and st.get("losses") is not None:
                gp = st["wins"] + st["losses"]
            if gp is None:
                continue
            for name in (team.get("abbreviation"), team.get("displayName")):
                if name:
                    games[team_key(name)] = int(gp)
        for child in node.get("children", []):
            walk(child)

    walk(data)
    return games


def apply_team_games(players, teams, season=None):
    """Replace the 'most games any teammate played' guess with the real count."""
    try:
        real = fetch_team_games(season)
    except Exception as e:
        print("Warning: could not load team games from standings:", e)
        return teams
    guess = dict(zip(teams["TEAM_ID"], teams["GP"]))
    out, hits = [], 0
    for code in teams["TEAM_ID"]:
        gp = real.get(team_key(code))
        hits += gp is not None
        out.append(gp if gp is not None else guess[code])
    print(f"Team games from ESPN standings: {hits} of {len(out)} teams")
    return pd.DataFrame({"TEAM_ID": teams["TEAM_ID"], "GP": out})


def _page_names(page):
    """ESPN lists each stat group's names once at the top of the page."""
    top = {}
    for i, c in enumerate(page.get("categories", [])):
        top[c.get("name")] = c.get("names", [])
        top[i] = c.get("names", [])
    return top


def _cat_names(cat, top, i):
    """Names for one player's stat group (from the player, else from the page top)."""
    return cat.get("names") or top.get(cat.get("name")) or top.get(i) or []


def parse_espn(pages):
    """Turn ESPN's pages of JSON into the same tables the scoring code uses."""
    # Collect every stat name ESPN gave us, so a mismatch is easy to diagnose.
    available = set()
    for page in pages:
        top = _page_names(page)
        for item in page.get("athletes", []):
            for i, cat in enumerate(item.get("categories", [])):
                available.update(n.lower() for n in _cat_names(cat, top, i))

    if not available:  # structure isn't what we expected: show what we got
        first = (pages[0].get("athletes") or [{}])[0]
        cats = first.get("categories") or [{}]
        raise ValueError("Could not find stat names in ESPN's data. "
                         f"Page keys: {sorted(pages[0].keys())}. "
                         f"Player keys: {sorted(first.keys())}. "
                         f"First stat group keys: {sorted(cats[0].keys())}. "
                         f"Page 'categories' sample: {str(pages[0].get('categories'))[:300]}")

    keys = {}
    for col, candidates in ESPN_STATS.items():
        found = next((c.lower() for c in candidates if c.lower() in available), None)
        if found is None:
            raise ValueError(f"ESPN data has no stat for '{col}'. "
                             f"Stat names it does have: {sorted(available)}")
        keys[col] = found

    opt_keys = {col: next((c.lower() for c in names if c.lower() in available), None)
                for col, names in ESPN_OPTIONAL.items()}
    used = {c.lower() for names in ESPN_STATS.values() for c in names} | {k for k in opt_keys.values() if k}
    parse_espn.unused = sorted(available - used)
    rows = []
    for page in pages:
        top = _page_names(page)
        for item in page.get("athletes", []):
            a = item.get("athlete", {})
            flat = {}
            for i, cat in enumerate(item.get("categories", [])):
                for name, val in zip(_cat_names(cat, top, i), cat.get("values", [])):
                    flat[name.lower()] = val
            head = a.get("headshot")
            photo = head.get("href") if isinstance(head, dict) else None
            if not photo and a.get("id"):
                photo = ("https://a.espncdn.com/i/headshots/nba/players/full/"
                         f"{a['id']}.png")
            row = {
                "POS": _raw_position(a),
                "PHOTO": photo,
                "PLAYER_ID": a.get("id"),
                "PLAYER_NAME": a.get("displayName"),
                "TEAM_ABBREVIATION": a.get("teamShortName") or a.get("teamName") or "—",
            }
            for col, key in keys.items():
                row[col] = pd.to_numeric(flat.get(key), errors="coerce")
            for col, key in opt_keys.items():
                row[col] = pd.to_numeric(flat.get(key), errors="coerce") if key else np.nan
            rows.append(row)

    df = pd.DataFrame(rows).dropna(subset=["PLAYER_NAME", "GP"])
    df = df[df["GP"] > 0]
    df = df.sort_values("GP", ascending=False).drop_duplicates("PLAYER_ID")

    # ESPN gives percentages like 48.7; the scoring code wants 0.487.
    for pct in ("FG_PCT", "FT_PCT", "FG3_PCT"):
        if df[pct].max() > 1.5:
            df[pct] = df[pct] / 100.0

    # Team games played = the most games any player on that team has played.
    df["TEAM_ID"] = df["TEAM_ABBREVIATION"]
    teams = df.groupby("TEAM_ID", as_index=False)["GP"].max()
    return df.reset_index(drop=True), teams


def fetch_espn(season=None):
    import time
    import requests

    headers = {"User-Agent": "Mozilla/5.0 (compatible; nba-ratings)"}
    pages, page = [], 1
    while page <= 40:
        params = {"region": "us", "lang": "en", "contentorigin": "espn",
                  "isqualified": "false", "page": page, "limit": 50,
                  "season": season or ESPN_SEASON, "seasontype": 2,
                  "sort": "offensive.avgPoints:desc"}
        for attempt in range(3):
            try:
                r = requests.get(ESPN_URL, params=params, headers=headers, timeout=30)
                r.raise_for_status()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3)
        data = r.json()
        if not data.get("athletes"):
            break
        pages.append(data)
        total_pages = (data.get("pagination") or {}).get("pages")
        if total_pages and page >= total_pages:
            break
        page += 1
        time.sleep(0.5)
    if not pages:
        raise ValueError("ESPN returned no players")
    players, teams = parse_espn(pages)
    if season is None:
        print("Extra stats found in ESPN's feed:",
              [c for c in ESPN_OPTIONAL if players[c].notna().any()] or "none (they will be worked out)")
        print("Other stat names ESPN offers (not used yet):", getattr(parse_espn, "unused", []))
    players = fill_positions(players)
    return players, apply_team_games(players, teams, season)


def fetch():
    if DATA_SOURCE == "espn":
        return fetch_espn()
    return fetch_nba()


def fetch_nba():
    from nba_api.stats.endpoints import leaguedashplayerstats, leaguedashteamstats

    kw = dict(season=SEASON, season_type_all_star="Regular Season",
              per_mode_detailed="PerGame", timeout=60)
    players = leaguedashplayerstats.LeagueDashPlayerStats(**kw).get_data_frames()[0]
    teams = leaguedashteamstats.LeagueDashTeamStats(**kw).get_data_frames()[0]
    return players, teams


# ---------------------------------------------------------------- extras
# Injuries, this/next week's schedule, last-5-games form, and week-ago history.
# Each piece is optional: if one fails, the rest of the page still works.
ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
HISTORY_FILE = "history.json"   # nightly ratings snapshots (for rank-change arrows)
GAMES_FILE = "games.json"       # saved box scores (for last-5-games form)
HISTORY_KEEP_DAYS = 9
GAMES_KEEP_DAYS = 35
BACKFILL_DAYS = 80
FORM_GAMES = 5
FORM_KEYS = ["ppg", "rpg", "apg", "spg", "bpg", "tov"]
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; nba-ratings)"}


def _get_json(url, params=None, retries=2):
    import time
    import requests

    for attempt in range(retries + 1):
        try:
            r = requests.get(url, params=params, headers=_HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2)


def load_json_file(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def save_json_file(path, obj):
    Path(path).write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def _athlete_id(a):
    if not isinstance(a, dict):
        return None
    if a.get("id"):
        return str(a["id"])
    parts = [str(a.get("$ref") or ""), str(a.get("uid") or ""), str(a.get("guid") or "")]
    parts += [str(link.get("href") or "") for link in a.get("links", []) if isinstance(link, dict)]
    blob = " ".join(parts)
    m = (re.search(r"/athletes/(\d+)", blob) or re.search(r"a:(\d+)", blob)
         or re.search(r"/id/(\d+)", blob))
    return m.group(1) if m else None


def _athlete_name(a):
    if not isinstance(a, dict):
        return str(a or "")
    full = " ".join(x for x in (a.get("firstName"), a.get("lastName")) if x)
    return a.get("displayName") or a.get("fullName") or full or a.get("shortName") or ""


def _text(v):
    if isinstance(v, dict):
        return str(v.get("name") or v.get("description") or v.get("detail") or "")
    return str(v) if v else ""


def _collect_injuries(node, out):
    """Find every injury entry in ESPN's JSON, however deeply it is nested."""
    if isinstance(node, dict):
        a = node.get("athlete")
        if isinstance(a, dict):
            detail = _text(node.get("shortComment"))
            d = node.get("details")
            if not detail and isinstance(d, dict):
                detail = " ".join(x for x in (d.get("type"), d.get("detail")) if x)
            status = _text(node.get("status")) or _text(node.get("type"))
            if not status and detail:
                status = "Injured"
            out.append({"id": _athlete_id(a), "name": _athlete_name(a),
                        "s": status, "d": detail[:160]})
        for v in node.values():
            _collect_injuries(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect_injuries(v, out)


def fetch_injuries():
    """Injury entries from ESPN: league-wide report, else team by team."""
    import time

    recs = []
    data = _get_json(ESPN_SITE + "/injuries")
    _collect_injuries(data, recs)
    if not recs:  # backup: ask each team for its own report
        teams = _get_json(ESPN_SITE + "/teams")
        for t in teams["sports"][0]["leagues"][0]["teams"]:
            _collect_injuries(_get_json(f"{ESPN_SITE}/teams/{t['team']['id']}/injuries"), recs)
            time.sleep(0.2)
    if not recs:
        raise ValueError("no injury entries found in ESPN's data. What it sent: "
                         + json.dumps(data)[:300])
    return recs


def _norm_name(s):
    import unicodedata

    t = unicodedata.normalize("NFD", str(s)).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z ]", "", t)
    return " ".join(w for w in t.split() if w not in ("jr", "sr", "ii", "iii", "iv"))


def match_injuries(recs, rows):
    """{app player id: {"s": status, "d": detail}}, matched by id, else by name."""
    ids = {r["id"] for r in rows}
    by_name = {}
    for r in rows:
        by_name.setdefault(_norm_name(r["name"]), []).append(r["id"])
    out = {}
    for rec in recs:
        pid = rec["id"] if rec["id"] in ids else None
        if pid is None:
            cands = by_name.get(_norm_name(rec["name"]), [])
            pid = cands[0] if len(cands) == 1 else None
        if pid and rec["s"]:
            out[pid] = {"s": rec["s"], "d": rec["d"]}
    return out


def fetch_events(day, cache):
    """Games on one day (cached for this run): teams, finished?, season type."""
    import time

    key = day.strftime("%Y%m%d")
    if key not in cache:
        data = _get_json(ESPN_SITE + "/scoreboard", {"dates": key, "limit": 100})
        events = []
        for e in data.get("events", []):
            comp = (e.get("competitions") or [{}])[0]
            comps = []
            for c in comp.get("competitors", []):
                t = c.get("team") or {}
                comps.append({"t": team_key(t.get("abbreviation") or t.get("displayName") or ""),
                              "h": c.get("homeAway") == "home", "sc": c.get("score")})
            teams = [c["t"] for c in comps]
            status = (e.get("status") or {}).get("type") or {}
            events.append({"id": str(e.get("id")), "teams": teams, "comps": comps,
                           "done": bool(status.get("completed")),
                           "type": (e.get("season") or {}).get("type")})
        cache[key] = events
        time.sleep(0.2)
    return cache[key]


def build_schedule(today, cache):
    """Games per team for this week and next (Monday to Sunday)."""
    monday = today - timedelta(days=today.weekday())
    weeks = []
    for w in range(2):
        start = monday + timedelta(days=7 * w)
        end = start + timedelta(days=6)
        teams = {}
        for i in range(7):
            for ev in fetch_events(start + timedelta(days=i), cache):
                if ev["type"] not in (None, 2):
                    continue
                comps = ev.get("comps") or []
                for c in comps:
                    if not c["t"]:
                        continue
                    opp = next((o for o in comps if o is not c), None)
                    entry = {"s": 2 if ev["done"] else 1,
                             "o": TEAM_ABBR.get(opp["t"], opp["t"]) if opp else "",
                             "h": 1 if c["h"] else 0}
                    if ev["done"] and opp:
                        try:
                            mine, theirs = int(float(c["sc"])), int(float(opp["sc"]))
                            entry["w"] = 1 if mine > theirs else 0
                            entry["p"] = f"{mine}-{theirs}"
                        except (TypeError, ValueError):
                            pass
                    teams.setdefault(c["t"], [0] * 7)[i] = entry
        label = (f"{'This' if w == 0 else 'Next'} week: {start:%b} {start.day} to "
                 f"{end:%b} {end.day} (Mon to Sun)")
        weeks.append({"label": label, "teams": teams})
    return weeks


def fetch_boxscore(event_id):
    """{player id: [min, pts, reb, ast, stl, blk, tov, 3pm, team]} for one finished game."""
    data = _get_json(ESPN_SITE + "/summary", {"event": event_id})
    lines = {}
    for team in (data.get("boxscore") or {}).get("players", []):
        for block in team.get("statistics", []):
            labels = [str(x).upper() for x in (block.get("labels") or block.get("names") or [])]
            if "TOV" in labels and "TO" not in labels:
                labels[labels.index("TOV")] = "TO"
            idx = {k: (labels.index(k) if k in labels else None)
                   for k in ("MIN", "PTS", "REB", "AST", "STL", "BLK", "TO")}
            i3 = labels.index("3PT") if "3PT" in labels else None
            team_abbr = (team.get("team") or {}).get("abbreviation") or ""
            if idx["MIN"] is None or idx["PTS"] is None:
                raise ValueError(f"unexpected box score columns: {labels}")
            for a in block.get("athletes", []):
                stats = a.get("stats") or []
                pid = (a.get("athlete") or {}).get("id")
                if not pid or not stats or a.get("didNotPlay"):
                    continue

                def num(k):
                    i = idx[k]
                    if i is None or i >= len(stats):
                        return 0.0
                    m = re.match(r"-?\d+(\.\d+)?", str(stats[i]))
                    return float(m.group()) if m else 0.0

                if num("MIN") > 0:
                    made3 = 0.0
                    if i3 is not None and i3 < len(stats):
                        m3 = re.match(r"(\d+)-", str(stats[i3]))
                        made3 = float(m3.group(1)) if m3 else 0.0
                    lines[str(pid)] = [num(k) for k in ("MIN", "PTS", "REB", "AST", "STL", "BLK", "TO")] + [made3, team_abbr]
    return lines


def _matchup(ev):
    return [{"t": c["t"], "s": c.get("sc"), "h": 1 if c["h"] else 0} for c in ev.get("comps", [])]


def update_games(today, cache):
    """Save box scores of newly finished games (only fetches what's new)."""
    import time

    games = load_json_file(GAMES_FILE, {}).get("games", {})
    start = today - timedelta(days=BACKFILL_DAYS)
    if games and Path(TALLY_FILE).exists():   # first time with double-doubles: look back over the whole season
        start = max(start, date.fromisoformat(max(g["d"] for g in games.values())) - timedelta(days=1))
    new, first_error, day = 0, None, start
    while day <= today:
        for ev in fetch_events(day, cache):
            if ev["type"] not in (None, 2) or not ev["done"] or ev["id"] in games:
                continue
            try:
                lines = fetch_boxscore(ev["id"])
            except Exception as e:
                first_error = first_error or e
                continue
            if lines:
                games[ev["id"]] = {"d": day.isoformat(), "p": lines, "m": _matchup(ev)}
                new += 1
            time.sleep(0.25)
        day += timedelta(days=1)
    # games saved by an older version: add the matchup and each player's team (one time)
    old = [gid for gid, g in games.items()
           if "m" not in g or (g["p"] and len(next(iter(g["p"].values()))) < 9)]
    for gid in old[:400]:
        g = games[gid]
        try:
            ev = next((e for e in fetch_events(date.fromisoformat(g["d"]), cache) if e["id"] == gid), None)
            lines = fetch_boxscore(gid)
        except Exception as e:
            first_error = first_error or e
            continue
        if lines:
            g["p"] = lines
        if ev:
            g["m"] = _matchup(ev)
        time.sleep(0.25)
    update_tally(games)   # count every saved game before the old ones are dropped
    cutoff = (today - timedelta(days=GAMES_KEEP_DAYS)).isoformat()
    games = {k: v for k, v in games.items() if v["d"] >= cutoff}
    save_json_file(GAMES_FILE, {"games": games})
    print(f"Box scores saved: {len(games)} games ({new} new)")
    if first_error:
        print("Warning: some box scores could not be read:", first_error)
    return games


TALLY_FILE = "dd.json"


def update_tally(games):
    """Count double-doubles and triple-doubles from saved box scores (each game once)."""
    data = load_json_file(TALLY_FILE, {})
    seen, tally = set(data.get("seen", [])), data.get("t", {})
    for gid, g in games.items():
        if gid in seen:
            continue
        for pid, line in g["p"].items():
            _mins, pts, reb, ast, stl, blk, _tov = line[:7]
            big = sum(1 for v in (pts, reb, ast, stl, blk) if v >= 10)
            rec = tally.setdefault(pid, [0, 0])
            if big >= 2:
                rec[0] += 1
            if big >= 3:
                rec[1] += 1
        seen.add(gid)
    save_json_file(TALLY_FILE, {"seen": sorted(seen), "t": tally})
    return tally


def attach_double_doubles(df, tally):
    """Add DD / TD season totals, unless ESPN's feed already has them."""
    if ("DD" in df and df["DD"].notna().mean() >= 0.5) or not tally:
        return df
    df = df.copy()
    df["DD"] = df["PLAYER_ID"].map(lambda i: tally.get(str(i), [0, 0])[0]).astype(float)
    df["TD"] = df["PLAYER_ID"].map(lambda i: tally.get(str(i), [0, 0])[1]).astype(float)
    return df


def build_log(games, rows):
    """Each player's last 10 games: [date, opp, W/L, score, min, pts, reb, ast, stl, blk, tov, 3pm]."""
    ids = {r["id"] for r in rows}
    per = {}
    for gid, g in sorted(games.items(), key=lambda kv: (kv[1]["d"], kv[0])):
        m = {x["t"]: x for x in g.get("m", []) if x.get("t")}
        for pid, line in g["p"].items():
            if pid not in ids:
                continue
            team = team_key(line[8]) if len(line) > 8 and line[8] else None
            opp = res = score = None
            if team in m and len(m) == 2:
                other = next(v for k, v in m.items() if k != team)
                opp = ("" if m[team].get("h") else "@") + TEAM_ABBR.get(other["t"], other["t"])
                try:
                    mine, theirs = int(float(m[team]["s"])), int(float(other["s"]))
                    res, score = ("W" if mine > theirs else "L"), f"{mine}-{theirs}"
                except (TypeError, ValueError):
                    pass
            per.setdefault(pid, []).append(
                [g["d"][5:], opp, res, score] + list(line[:7]) + [line[7] if len(line) > 7 else None])
    return {pid: rows_[-10:] for pid, rows_ in per.items()}


def compute_form(rows_q, games):
    """Last-5-games production vs season, scored with the app's 1-10 tiers."""
    by_player = {}
    for g in sorted(games.values(), key=lambda g: g["d"]):
        for pid, line in g["p"].items():
            by_player.setdefault(pid, []).append(line)
    ids, last5, season = [], [], []
    for r in rows_q:
        recent = by_player.get(r["id"], [])[-FORM_GAMES:]
        sv = [r["n"][k] for k in FORM_KEYS]
        if len(recent) < FORM_GAMES or any(v is None for v in sv):
            continue
        ids.append(r["id"])
        last5.append([round(sum(x[i] for x in recent) / len(recent), 1) for i in range(1, 7)])
        season.append(sv)
    if len(ids) < 10:
        return {}
    dl = pd.DataFrame(last5, columns=FORM_KEYS)
    ds = pd.DataFrame(season, columns=FORM_KEYS)
    idx_l = sum(rate_column(dl[k], k == "tov") for k in FORM_KEYS)
    idx_s = sum(rate_column(ds[k], k == "tov") for k in FORM_KEYS)
    return {pid: {"a": last5[i], "l": int(idx_l[i]), "s": int(idx_s[i]),
                  "d": int(idx_l[i] - idx_s[i])} for i, pid in enumerate(ids)}


def make_snapshot(rows_all, rows_q):
    q = {r["id"]: r["overall"] for r in rows_q}
    keys = [c[0] for c in ALL_STATS]
    return {"k": keys,
            "p": {r["id"]: [r["overall"], q.get(r["id"])] + [r["n"].get(k) for k in keys]
                  for r in rows_all}}


def update_history(snapshot, today):
    hist = load_json_file(HISTORY_FILE, {})
    hist[today.isoformat()] = snapshot
    cutoff = (today - timedelta(days=HISTORY_KEEP_DAYS)).isoformat()
    hist = {k: v for k, v in hist.items() if k >= cutoff}
    save_json_file(HISTORY_FILE, hist)
    return hist


def pick_baseline(hist, today, back=7):
    """The saved snapshot closest to `back` days ago (or the oldest we have)."""
    older = sorted(k for k in hist if k < today.isoformat())
    if not older:
        return None
    target = (today - timedelta(days=back)).isoformat()
    ok = [k for k in older if k <= target]
    key = ok[-1] if ok else older[0]
    d = date.fromisoformat(key)
    snap = hist[key]
    if "p" not in snap:   # older file: only the first ten stats were saved
        snap = {"k": [c[0] for c in CATEGORIES], "p": snap}
    return {"days": (today - d).days, "date": f"{d:%b} {d.day}", "k": snap["k"], "p": snap["p"]}


PREV_FILE = "prev_season.json"


def build_previous_season():
    """Last season's final stats, rated the same way (saved after the first run)."""
    if DATA_SOURCE != "espn":
        return None
    year = ESPN_SEASON - 1
    settings = [MIN_GP_PCT, MIN_MPG, MIN_ATTEMPTS_PER_GAME, [c[0] for c in ALL_STATS], 3]
    cached = load_json_file(PREV_FILE, None)
    if cached and cached.get("season") == year and cached.get("settings") == settings:
        return cached
    players, teams = fetch_espn(year)
    out = {"season": year, "label": f"{year - 1}-{str(year)[2:]}", "settings": settings,
           "all": compute_ratings(players, teams),
           "q": compute_ratings(players, teams, qualified_only=True)}
    save_json_file(PREV_FILE, out)
    return out


def build_extras(rows_all, rows_q, today, cache=None, games=None):
    ex = {"inj": {}, "sched": [], "form": {}, "base": None, "log": {}}
    cache = {} if cache is None else cache
    try:
        recs = fetch_injuries()
        ex["inj"] = match_injuries(recs, rows_all)
        print(f"Injuries: {len(recs)} in ESPN's report, {len(ex['inj'])} matched to players in the app")
        if recs and not ex["inj"]:
            print("  Sample from the report (ids/names did not match):", recs[:3])
    except Exception as e:
        print("Warning: could not load injuries:", e)
    try:
        ex["sched"] = build_schedule(today, cache)
        print("Schedule: teams playing this week:", len(ex["sched"][0]["teams"]),
              "| next week:", len(ex["sched"][1]["teams"]))
    except Exception as e:
        print("Warning: could not load the schedule:", e)
    try:
        games = update_games(today, cache) if games is None else games
        ex["log"] = build_log(games, rows_all)
        print(f"Recent-games log built for {len(ex['log'])} players")
        ex["form"] = compute_form(rows_q, games)
        print(f"Hot/cold form calculated for {len(ex['form'])} players")
    except Exception as e:
        print("Warning: could not build hot/cold form:", e)
    try:
        if rows_all:
            hist = update_history(make_snapshot(rows_all, rows_q), today)
            d1, d7 = pick_baseline(hist, today, 1), pick_baseline(hist, today, 7)
            ex["base"] = {"d1": d1, "d7": d7} if (d1 or d7) else None
            print("History:", (f"yesterday's comparison = {d1['days']} day(s) ago, weekly comparison = {d7['days']} day(s) ago"
                               if ex["base"] else "first snapshot saved, arrows start tomorrow"))
    except Exception as e:
        print("Warning: could not save history:", e)
    return ex


# ---------------------------------------------------------------- output
HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NBA Player Ratings</title>
<style>
:root{--bg:#f3f4f8;--card:#fff;--fg:#14161c;--muted:#6b7280;--line:#e5e7eb;--head:#eceef3;--accent:#f97316;--accent2:#c2410c;--shadow:0 2px 10px rgba(20,22,28,.08)}
@media (prefers-color-scheme:dark){:root{--bg:#0d0f14;--card:#171a22;--fg:#eef0f5;--muted:#9aa3b2;--line:#262a35;--head:#232733;--accent2:#fb923c;--shadow:0 2px 12px rgba(0,0,0,.45)}}
*{box-sizing:border-box}
body{margin:0;font:15px/1.35 system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--fg)}
.top{background:linear-gradient(135deg,#1a2550,#0d1330 55%,#6b2a0f);color:#fff;padding:18px 14px 14px}
.top-in{max-width:1100px;margin:0 auto}
.top h1{margin:0;font-size:23px}
.th{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
@media (max-width:420px){.top h1{font-size:20px}}
.top .sub{color:#c7cbe0;font-size:12px;margin:3px 0 12px}
.ctl{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.sw{position:relative;flex:1;min-width:170px;max-width:340px}
.clr{position:absolute;right:6px;top:50%;transform:translateY(-50%);width:26px;height:26px;border-radius:50%;border:0;background:rgba(255,255,255,.25);color:#fff;font-size:17px;line-height:1;cursor:pointer;padding:0}
.cin .sw{max-width:none}
.cin .clr{background:var(--head);color:var(--fg)}
input[type=search]::-webkit-search-cancel-button,input[type=search]::-webkit-search-decoration{-webkit-appearance:none;appearance:none;display:none}
.ctl input[type=search]{width:100%;padding:9px 38px 9px 12px;border-radius:10px;border:0;background:rgba(255,255,255,.15);color:#fff;font-size:16px;outline:none}
.ctl input::placeholder{color:#c7cbe0}
.seg{display:flex;gap:4px;background:rgba(255,255,255,.12);padding:3px;border-radius:12px}
.seg button{border:0;background:none;color:#dfe2f3;padding:7px 9px;border-radius:9px;font-size:13.5px;font-weight:600;cursor:pointer}
.seg button.on{background:var(--accent);color:#fff}
.tg{display:flex;align-items:center;gap:6px;font-size:13px;color:#e6e8f5;cursor:pointer}
.tg input{accent-color:var(--accent);width:17px;height:17px}
.ssel select{background:rgba(255,255,255,.15);color:#fff;border:0;border-radius:10px;padding:7px 10px;font-size:14px;font-weight:600;margin-bottom:10px}
.ssel option{color:#000}
.wb{border:0;background:rgba(255,255,255,.15);color:#fff;padding:6px 11px;border-radius:10px;font-size:13px;font-weight:600;cursor:pointer;white-space:nowrap}
.wb.on{background:var(--accent)}
.pre{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 12px}
.ptabs{display:flex;gap:8px;margin:4px 0 12px}
.ptab{flex:1;border:1px solid var(--line);background:none;color:var(--fg);border-radius:12px;padding:9px 6px;font-weight:700;font-size:13px;cursor:pointer;text-align:center;line-height:1.2}
.ptab small{display:block;font-weight:500;color:var(--muted);font-size:11px;margin-top:2px}
.ptab.on{background:var(--accent);border-color:var(--accent);color:#fff}
.ptab.on small{color:#fff;opacity:.9}
.ck.off{opacity:.5}
.stabs{display:flex;gap:6px;margin:0 0 10px}
.stab{flex:1;border:1px solid var(--line);background:none;color:var(--fg);border-radius:10px;padding:6px 4px;font-weight:600;font-size:12.5px;cursor:pointer;line-height:1.2}
.stab small{display:block;font-weight:500;color:var(--muted);font-size:11px}
.stab.on{border-color:var(--accent);color:var(--accent2);background:rgba(249,115,22,.12)}
.gh2{font-weight:700;font-size:13px;color:var(--accent2);margin:12px 0 6px}
.up{display:inline-flex;align-items:center;gap:2px}
.del{border:0;background:var(--head);color:var(--fg);width:22px;height:22px;border-radius:50%;cursor:pointer;font-size:13px;line-height:1}
.svr{display:flex;gap:8px;margin:0 0 4px}
.svr input{flex:1;min-width:0;padding:8px 10px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--fg);font-size:16px;outline:none}
.svr .addbtn{flex:none;width:auto;margin:0;padding:7px 16px}
details.cd{border:1px solid var(--line);border-radius:12px;padding:8px 12px;margin:10px 0}
details.cd summary{cursor:pointer;font-weight:700;font-size:14px}
.cgp{margin:10px 0 4px}
.cgp>b{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.3px}
.ck{display:grid;grid-template-columns:auto 104px 1fr;gap:8px;align-items:center;padding:4px 0;font-size:14px}
.ck small{color:var(--muted);font-size:11.5px}
.ck>span{white-space:nowrap}
.ck input{width:18px;height:18px;accent-color:var(--accent)}
.wr{display:grid;grid-template-columns:auto 1fr auto 46px;grid-template-areas:"lab lab lab lab" "mn sl mx val";gap:2px 6px;align-items:start;padding:8px 0;font-size:14px;border-top:1px solid var(--line)}
.wr:first-of-type{border-top:0}
.wl{grid-area:lab;font-weight:600}
.mn{grid-area:mn}.sl{grid-area:sl;min-width:0}.mx{grid-area:mx}
.mm{border:1px solid var(--line);background:none;color:var(--fg);font-size:11px;font-weight:700;padding:0 7px;border-radius:8px;cursor:pointer;height:24px}
.mm:hover{background:var(--head)}
.sl input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:24px;margin:0;background:transparent}
.sl input[type=range]::-webkit-slider-runnable-track{height:6px;border-radius:3px;background:var(--head)}
.sl input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;box-sizing:border-box;width:18px;height:18px;border-radius:50%;background:var(--accent);border:2px solid var(--card);box-shadow:0 0 0 1px var(--accent);margin-top:-6px}
.sl input[type=range]::-moz-range-track{height:6px;border-radius:3px;background:var(--head)}
.sl input[type=range]::-moz-range-thumb{box-sizing:border-box;width:18px;height:18px;border-radius:50%;background:var(--accent);border:2px solid var(--card);box-shadow:0 0 0 1px var(--accent)}
.tk{display:flex;justify-content:space-between;padding:0 9px}
.tk span{width:0;display:flex;flex-direction:column;align-items:center;font-size:9px;color:var(--muted);white-space:nowrap}
.tk i{width:1px;height:5px;background:var(--muted);opacity:.6}
.wvb{grid-area:val;display:flex;flex-direction:column;align-items:flex-end;line-height:1.1}
.wv{font-size:20px;font-weight:800;color:var(--accent2)}
.wp{font-size:11px;color:var(--muted)}
.pos{display:flex;flex-wrap:nowrap;align-items:center;gap:4px;margin-top:10px;overflow-x:auto}
.pos .pl{color:#c7cbe0;font-size:11.5px;flex:none}
.pp{position:relative;cursor:pointer;flex:none}
.pp input{position:absolute;opacity:0;pointer-events:none}
.pp span{display:inline-block;padding:5px 7px;white-space:nowrap;border-radius:999px;background:rgba(255,255,255,.14);color:#e6e8f5;font-size:12.5px;font-weight:600;border:1px solid transparent}
.pp input:checked+span{background:var(--accent);color:#fff}
.pp input:focus-visible+span{border-color:#fff}
.main.wide{max-width:1500px}
.main.wide.mid{max-width:1280px}
.tc>.card{margin-bottom:12px}
@media (max-width:899px){   /* phones: one column, with the injury report after category strengths */
  #myteam .tw2{display:flex;flex-direction:column}
  #myteam .tw2>.tc{display:contents}
  #myteam .tw2 .icard{order:1}
}
@media (min-width:900px){
  #myteam .tw2{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start}
  #myteam .tc>.card:last-child{margin-bottom:0}
  #research .rs{grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:start}
  #research .rs>.tc{display:flex;flex-direction:column;gap:12px;min-width:0}
  #research .rs .tm{grid-template-columns:1fr;gap:8px;padding:12px 14px}
  #research .rs .tm.hd{padding:0 14px 4px}
  #research .rs .tm.hd>span{display:none}
  #research .rs .tm .wk{grid-template-columns:repeat(7,1fr);gap:5px}
}
.main{max-width:1100px;margin:0 auto;padding:12px;position:relative;touch-action:pan-y pinch-zoom}
.bwrap,.hwrap,.pos{touch-action:pan-x pan-y}
.hide{display:none}
.opts{display:flex;flex-wrap:wrap;gap:6px 16px;padding:4px 14px 2px;font-size:13px}
.opts input{accent-color:var(--accent);margin-right:4px}
.lnk{border:0;background:none;color:var(--accent2);font-weight:700;cursor:pointer;padding:0;font-size:inherit}
.tkb{border:0;background:none;font-size:18px;cursor:pointer;padding:0 4px;flex:none;line-height:1}
.tkm{color:#f59e0b;font-size:18px;padding:0 6px;flex:none}
.srow .nm{white-space:normal}
.srow.dim{opacity:.5}
.stale{background:#fef3c7;color:#92400e;padding:9px 14px;font-size:13px;text-align:center}
@media (prefers-color-scheme:dark){.stale{background:#3b2a07;color:#fcd34d}}
.park{position:absolute;left:12px;right:12px;top:0;height:0;overflow:hidden;visibility:hidden;pointer-events:none}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(310px,1fr))}
.stack{display:grid;gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);overflow:hidden}
.card.first{border-color:var(--accent)}
.ch{display:flex;align-items:center;gap:8px;padding:12px 14px 4px;font-weight:700;font-size:16px}
.ch .em{font-size:21px}
.ct{margin-left:auto;font-weight:500;color:var(--muted);font-size:13px}
.lead{display:flex;align-items:center;gap:12px;margin:6px 10px;padding:10px;border-radius:12px;background:linear-gradient(135deg,rgba(249,115,22,.20),rgba(249,115,22,.05));cursor:pointer}
.lead.static{cursor:default}
.lead:not(.static):hover{background:var(--head)}
.lead .nm{flex:1;min-width:0}
.lead .nm b{font-size:17px;display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.lead .nm small{color:var(--muted)}
.big{font-size:26px;font-weight:800;color:var(--accent2)}
.big small{font-size:12px;color:var(--muted);font-weight:600;margin-left:2px}
.row{display:flex;align-items:center;gap:10px;padding:6px 14px;cursor:pointer}
.row:hover{background:var(--head)}
.rk{width:18px;color:var(--muted);font-size:13px;text-align:right}
.row .nm{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row .nm small{color:var(--muted);margin-left:6px}
.row .val{font-weight:700}
.row .val small{color:var(--muted);font-weight:600}
.cf{display:block;width:100%;margin-top:6px;padding:11px;border:0;border-top:1px solid var(--line);background:none;color:var(--accent2);font-weight:700;font-size:14px;cursor:pointer}
.cf:hover{background:var(--head)}
.empty{padding:16px 14px;color:var(--muted)}
.st{border:0;background:none;color:var(--muted);font-size:21px;cursor:pointer;padding:0 4px;line-height:1;flex:none}
.st.on{color:#f59e0b}
.av{width:var(--s);height:var(--s);position:relative;overflow:hidden;display:inline-flex;align-items:center;justify-content:center;flex:none;font-weight:700;color:var(--muted);font-size:calc(var(--s)*.34)}
.av.ini{background:var(--head);border-radius:50%}
.av.tl img{object-fit:contain;object-position:center}
.th2{gap:8px}
.th2 .ttl{white-space:normal;line-height:1.15;font-size:15px}
.cnt2{font-size:11px;font-weight:500;color:var(--muted);flex:none}
.avg2{margin-left:auto;flex:none;font-weight:700;font-size:15px;color:var(--accent2);white-space:nowrap}
.avg2 small{color:var(--muted);font-weight:600}
.stsp{width:32px;flex:none}
.av img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;object-position:center bottom}
.wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:14px}
.wrap.mt{margin-top:12px}
.hwrap{position:sticky;top:0;z-index:6;overflow:hidden;background:var(--head);border:1px solid var(--line);border-bottom:0;border-radius:14px 14px 0 0}
.bwrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-top:0;border-radius:0 0 14px 14px}
.ft{table-layout:fixed;min-width:100%}
.hwrap th{border-bottom:1px solid var(--line)}
table{border-collapse:separate;border-spacing:0;width:max-content;min-width:100%}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:center;white-space:nowrap}
th{background:var(--head);position:sticky;top:0;cursor:pointer;user-select:none;z-index:2}
.static-th th,#myteam th{cursor:default}
#myteam th[data-tsort]{cursor:pointer}
.ilb{border:1px solid var(--line);background:none;color:var(--muted);font-size:10px;font-weight:800;padding:1px 5px;border-radius:6px;cursor:pointer;flex:none;margin-left:3px;line-height:1.4}
.ilb.on{background:#dc2626;border-color:#dc2626;color:#fff}
.ilb.lg{font-size:12px;padding:6px 10px;border-radius:10px;margin-left:6px;white-space:nowrap}
tr.il td{opacity:.55}
/* the name column stays solid (so scrolled numbers can't show through); only what's inside it fades */
tr.il td.nmc{opacity:1}
tr.il td.nmc>*{opacity:.55}
@media (max-width:700px){#mtb .st{display:none}}
tr.ilh td{text-align:left;font-size:12px;font-weight:700;color:var(--muted);background:var(--head);padding:6px 10px;position:static;border-right:0;opacity:1}
th:first-child,td:first-child{padding:4px 6px}
td.nmc,th:nth-child(2){position:sticky;left:0;z-index:1;text-align:left;background:var(--card);border-right:1px solid var(--line)}
th:nth-child(2){background:var(--head);z-index:3}
td.nmc{overflow:hidden}
.nmc .pc{min-width:0}
.nmt{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.ib{flex:none;transition:width .15s,height .15s,padding .15s,font-size .15s}
.bwrap.sc .nmc .ib{font-size:0;width:9px;height:9px;padding:0;border-radius:50%;margin-right:3px;vertical-align:0}
th{overflow:hidden;text-overflow:ellipsis;font-size:14px}
tbody tr{cursor:pointer}
tbody tr:hover td{background:var(--head)}
.pc{display:flex;align-items:center;gap:6px}
td small{display:block;color:var(--muted);font-size:10px}
td.sc b{display:block;border-radius:6px;padding:2px 0;min-width:30px}
td.o{font-weight:700}
.tot{display:grid;grid-template-columns:repeat(6,1fr);gap:6px;margin:8px 14px 2px}
.tot div{background:var(--head);border-radius:10px;padding:8px 2px;text-align:center}
.tot b{display:block;font-size:17px}
.tot small{color:var(--muted);font-size:11px}
@media (max-width:520px){.tot{grid-template-columns:repeat(3,1fr)}}
.cap{color:var(--muted);font-size:12px;margin:6px 14px 4px}
.prof{padding:4px 14px 12px}
.foot{max-width:1100px;margin:0 auto;padding:6px 14px 28px;color:var(--muted);font-size:12px}
.ov{position:fixed;inset:0;background:rgba(0,0,0,.55);display:none;align-items:flex-end;justify-content:center;z-index:50}
.ov.show{display:flex}
.sheet{position:relative;background:var(--card);width:100%;max-width:520px;max-height:90vh;overflow:auto;overscroll-behavior:contain;border-radius:20px 20px 0 0;padding:18px 16px 22px}
@media (min-width:600px){.ov{align-items:center}.sheet{border-radius:20px}}
.x{position:absolute;top:8px;right:10px;border:0;background:var(--head);color:var(--fg);width:32px;height:32px;border-radius:50%;font-size:20px;cursor:pointer;line-height:1}
.shh{display:flex;align-items:center;gap:12px;margin-bottom:12px;padding-right:34px}
.shh>div:nth-child(2){flex:1;min-width:0}
.shh .shn{font-size:18px}
@media (max-width:420px){.shh .av{--s:60px !important}}
.shn{font-size:20px;font-weight:800;overflow-wrap:anywhere;line-height:1.15}
#wsheet .shn{padding-right:40px}
.shs{color:var(--muted);font-size:13px}
.shov{margin-left:auto;flex:none;text-align:right;font-size:30px;font-weight:800;color:var(--accent2);line-height:1}
.shov small{display:block;white-space:normal;font-size:11px;color:var(--muted);font-weight:600}
.addbtn{display:block;width:100%;margin:0 0 12px;padding:10px;border-radius:12px;border:1px solid var(--accent);background:none;color:var(--accent2);font-weight:700;font-size:14px;cursor:pointer}
.addbtn:hover{background:var(--head)}
.abr{display:flex;gap:8px;margin:0 0 12px}
.tsel{margin-left:auto;max-width:45%;font-size:16px;font-weight:600;padding:4px 8px;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--fg)}
.tbar{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 10px}
.abr .addbtn{flex:1;width:auto;margin:0;padding:7px 6px;font-size:13px}
.br{display:grid;grid-template-columns:128px 1fr 24px 54px;gap:8px;align-items:center;padding:5px 0;font-size:14px}
.br.avg{grid-template-columns:128px 1fr 40px}
.bt{height:10px;background:var(--head);border-radius:6px;overflow:hidden}
.bt i{display:block;height:100%;border-radius:6px}
.bs{font-weight:800;text-align:right}
.bv{color:var(--muted);text-align:right;font-size:13px}
.note{color:var(--muted);font-size:12px;margin:12px 0 0}
.rgp{padding:0;flex-wrap:wrap}
.rgp .pill{padding:3px 9px;font-size:12px}
.rgs{width:100%;height:auto;display:block;margin:6px 0 2px}
.rgl{fill:none;stroke:var(--accent);stroke-width:2;stroke-linejoin:round}
.rgc{fill:var(--accent)}
.rga{stroke:var(--muted);stroke-width:1;stroke-dasharray:4 3}
.rgt2{fill:var(--muted);font-size:9px}
.rgt2.v{fill:var(--fg);font-weight:700}
.rgw{overflow-x:auto;margin-top:4px}
.rgtb{border-collapse:collapse;width:100%;min-width:0;font-size:11.5px;white-space:nowrap}
.rgtb th,.rgtb td{padding:4px 3px;text-align:center;border-bottom:1px solid var(--line);background:none;position:static;cursor:default;border-right:0;min-width:0}
.rgtb th{color:var(--muted);font-weight:600}
.rgtb td.w{color:#16a34a;font-weight:700}
.rgtb td.l{color:#dc2626;font-weight:700}
.rgtb .sel{color:var(--accent2);font-weight:800}
.rgtb tbody tr:hover td{background:none}
.ib{display:inline-block;font-size:10px;font-weight:800;padding:1px 5px;border-radius:6px;margin-right:5px;vertical-align:1px;color:#fff;background:#d97706;letter-spacing:.3px}
.ib.out{background:#dc2626}
.mv{font-size:11px;font-weight:700;margin-left:6px;white-space:nowrap}
.mv.up{color:#16a34a}.mv.dn{color:#dc2626}
.big .mv{font-size:13px}
.row .val{display:inline-flex;align-items:baseline;justify-content:flex-end;flex:none}
.val .mv,.big .mv{margin:0 6px 0 0}
.big{white-space:nowrap}
.ch{white-space:nowrap}
.ttl{overflow:hidden;text-overflow:ellipsis;min-width:0}
.lbar{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;margin:0 2px 10px;font-size:13px;color:var(--muted)}
.fbar{flex:1 1 100%}
.lbar .pill{padding:4px 10px;font-size:12px}
.pb{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin:8px 14px 2px}
.pb div{background:var(--head);border-radius:10px;padding:8px 2px;text-align:center}
.pb b{display:block;font-size:17px}
.pb small{color:var(--muted);font-size:11px}
.sug{margin:6px 14px 8px;font-size:13px}
.sh{margin-top:12px}
.tm{display:grid;grid-template-columns:190px auto;justify-content:start;gap:4px 12px;align-items:center;padding:10px 14px;border-top:1px solid var(--line)}
.tm.hd{border-top:0;padding:0 14px 2px}
.tm .tn{font-size:14px;font-weight:600}
.wk{display:grid;grid-template-columns:repeat(7,54px);gap:4px}
.wk.hd span{text-align:center;font-size:10px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.3px}
.dc{display:flex;flex-direction:column;align-items:center;gap:4px;min-height:42px}
.dc small{font-size:11px;color:var(--muted);line-height:1;white-space:nowrap}
.dc small.sc{font-size:9.5px;font-weight:700;letter-spacing:-.2px}
.gh.grp{padding:16px 14px 6px;font-size:13px}
.dc small.sc.w{color:#16a34a}
.dc small.sc.l{color:#dc2626}
@media (max-width:560px){.tm{grid-template-columns:1fr;gap:8px;padding:12px 14px}.tm.hd{padding:0 14px 4px}.tm.hd>span{display:none}.tm .wk{grid-template-columns:repeat(7,1fr);gap:5px}.dc small.sc{font-size:9px;letter-spacing:-.3px}}
.rs{display:grid;gap:12px}
.rs>.tc>.card{margin-bottom:0}
@media (max-width:899px){   /* phones: one column, with hot and cold last */
  .rs>.tc{display:contents}
  .rs .fcard{order:1}
  .rs.v-ccard .card:not(.ccard),.rs.v-scard .card:not(.scard),.rs.v-wcard .card:not(.wcard),.rs.v-fcard .card:not(.fcard){display:none}
}
.rtabs{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}
@media (min-width:900px){.rtabs{display:none}}
.cin{padding:6px 14px 8px}
.cin input{width:100%;padding:9px 38px 9px 12px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--fg);font-size:16px;outline:none}
#cres .row{padding:6px 4px}
.cg{display:grid;gap:6px 8px;padding:6px 14px 14px;align-items:center}
.cc{text-align:center;position:relative;display:flex;flex-direction:column;align-items:center;gap:2px;font-size:13px}
.cc b{line-height:1.15}
.cc small{color:var(--muted);font-size:11px}
.rmv{position:absolute;z-index:3;top:-2px;right:0;border:0;background:var(--head);color:var(--fg);width:22px;height:22px;border-radius:50%;cursor:pointer;font-size:14px;line-height:1}
.cl{font-size:13px;color:var(--muted)}
.cv{text-align:center;padding:4px 2px;border-radius:8px;font-size:13px}
.cv.w{background:rgba(34,197,94,.18);font-weight:700}
.cv .bt{display:block;margin:0 auto 3px;max-width:80px}
.cv small{color:var(--muted)}
.pill{border:1px solid var(--line);background:none;color:var(--fg);padding:5px 12px;border-radius:999px;font-size:13px;font-weight:600;cursor:pointer}
.pill.on{background:var(--accent);border-color:var(--accent);color:#fff}
.mini{display:flex;gap:6px;padding:4px 14px}
.gh{padding:8px 14px 2px;font-weight:700;font-size:13px;color:var(--accent2)}
.tr2{display:flex;align-items:center;gap:10px;padding:4px 14px}
.tr2 .tn{flex:1;font-size:14px}
.gc{width:18px;text-align:right}
.dots{display:flex;gap:4px}
.dl span{width:11px;text-align:center;font-size:9px;color:var(--muted)}
.dot{width:11px;height:11px;border-radius:50%;border:2px solid var(--line)}
.dot.u{background:var(--accent);border-color:var(--accent)}
.dot.d{background:var(--muted);border-color:var(--muted)}
.fl{display:block;color:var(--muted);font-size:12px}
.val.up{color:#16a34a}.val.dn{color:#dc2626}
.inj{margin:-4px 0 10px;font-size:13px;color:var(--muted)}
</style></head><body>
<div class="top"><div class="top-in">
<div class="th"><h1>🏀 NBA Player Ratings</h1><button id="wbtn" class="wb" type="button">⚙️ Custom</button></div>
<div class="sub" id="sub">Season __SEASON__ · updated __UPDATED__</div>
<div class="ssel" id="sselwrap" style="display:none"><select id="ssel" aria-label="Season"></select></div>
<div class="ctl">
<div class="sw"><input id="q" type="search" placeholder="Search a player or team" autocomplete="off"><button id="qclr" class="clr" type="button" aria-label="Clear search" style="display:none">×</button></div>
<div class="seg"><button id="tabL" class="on">Leaders</button><button id="tabM">My team</button><button id="tabR">Research</button><button id="tabT">Full list</button></div>
<label class="tg"><input id="qt" type="checkbox" checked> Qualified players only <span id="cnt"></span></label>
</div>
<div class="pos"><span class="pl">Position</span><label class="pp"><input type="checkbox" value="G"><span>Guard (G)</span></label><label class="pp"><input type="checkbox" value="F"><span>Forward (F)</span></label><label class="pp"><input type="checkbox" value="C"><span>Center (C)</span></label></div>
<label class="tg" id="prkwrap" style="display:none;margin-top:8px"><input id="prk" type="checkbox"> Re-rank within selected positions</label>
</div></div>
<div id="stale" class="stale hide"></div>
<div class="main">
<div id="leaders"></div>
<div id="myteam" class="hide"></div>
<div id="research" class="hide"></div>
<div id="tablewrap" class="hide">
<div id="hwrap" class="hwrap"><table class="ft" id="t1"><colgroup id="cg1"></colgroup><thead id="h"></thead></table></div>
<div id="bwrap" class="bwrap"><table class="ft" id="t2"><colgroup id="cg2"></colgroup><tbody id="b"></tbody></table></div>
</div>
</div>
<div class="foot"><div id="rules"></div><div id="mvnote"></div><div>Scores are 1 to 10 in each of 10 categories (10 = league leader). Overall is the sum, out of 100. MPG is shown for context only. Tap any player for their full breakdown, and tap ☆ to add them to My team. With a position selected, “Re-rank within selected positions” scores each player only against others at that position.</div></div>
<div class="ov" id="ov"><div class="sheet" id="sheet"></div></div>
<div class="ov" id="wov"><div class="sheet" id="wsheet"></div></div>
<script>
const STATS=__STATS__, DATA=__DATA__, TEAMS=__TEAMS__;
// a STATS / CATS entry: [key, label, lowerIsBetter, emoji, title, format, shownByDefault, group]
const DEFAULT_SEL=STATS.filter(s=>s[6]).map(s=>s[0]);
let SEL=loadSel(), CATS=[];
function loadSel(){try{const a=JSON.parse(localStorage.getItem("nba_cats_v1")||"null");if(Array.isArray(a)){const ok=STATS.map(s=>s[0]).filter(k=>a.includes(k));if(ok.length>=3)return ok.slice(0,10);}}catch(e){}return DEFAULT_SEL.slice();}
function applyCats(){CATS=STATS.filter(s=>SEL.includes(s[0]));}
applyCats();
let season="cur", ALL=DATA.cur.all, QUAL=DATA.cur.q;
const isCur=()=>season==="cur";
const ESPNP="https://a.espncdn.com/i/headshots/nba/players/full/";
const INJ=__INJ__, SCHED=__SCHED__, FORM=__FORM__, BASES=__BASE__, LOG=__LOG__, UPDATED_AT="__UPDATED_ISO__";
let trend="d1", BASE=null;
try{trend=localStorage.getItem("nba_trend_v1")||"d1";}catch(e){}
function pickBase(){BASE=BASES?(BASES[trend]||BASES.d7||BASES.d1||null):null;}
pickBase();
const agoText=d=>d===1?"yesterday":d+" days ago";
const $=id=>document.getElementById(id);
let view="L", key="overall", dir=-1;
const PID={L:"leaders",M:"myteam",R:"research",T:"tablewrap"};
/* ---------- category weights (importance 0-10 per stat -> percentages) ---------- */
const WK="nba_w_v2";
function defaultW(){const w={};STATS.forEach(s=>{w[s[0]]=5;});return w;}
function loadW(){
  const w=defaultW();
  try{
    const a=JSON.parse(localStorage.getItem(WK)||"null");
    if(a&&typeof a==="object"&&!Array.isArray(a)){Object.keys(a).forEach(k=>{if(k in w&&typeof a[k]==="number")w[k]=a[k];});return w;}
    const old=JSON.parse(localStorage.getItem("nba_w_v1")||"null");   // weights saved by an earlier version: the first ten stats, in order
    if(Array.isArray(old)&&old.length===DEFAULT_SEL.length)DEFAULT_SEL.forEach((k,i)=>{if(typeof old[i]==="number")w[k]=old[i];});
  }catch(e){}
  return w;
}
let W=loadW();
function saveW(){try{localStorage.setItem(WK,JSON.stringify(W));}catch(e){}}
function saveSel(){try{localStorage.setItem("nba_cats_v1",JSON.stringify(SEL));}catch(e){}}
const wSum=()=>CATS.reduce((a,c)=>a+W[c[0]],0);
const sameSet=(a,b)=>a.length===b.length&&a.every(k=>b.includes(k));
const catsCustom=()=>!sameSet(SEL,DEFAULT_SEL);
const wUneven=()=>wSum()>0&&CATS.some(c=>W[c[0]]!==W[CATS[0][0]]);
const wActive=()=>wUneven()||catsCustom();   // "a custom setup is on"
const wPct=()=>{const t=wSum();return CATS.map(c=>t>0?W[c[0]]/t:1/CATS.length);};
function wsum(sc){const p=wPct();let t=0;CATS.forEach((c,i)=>{t+=sc[c[0]]*p[i]*10;});return Math.round(t*10)/10;}
const fmtv=(c,v)=>{if(v===null||v===undefined)return "—";const f=c[5];return f==="pct"?(v*100).toFixed(1)+"%":f==="int"?String(Math.round(v)):f==="2d"?v.toFixed(2):v.toFixed(1);};
/* every player scored against the whole pool (qualified or all) using the chosen stats + weights */
let _dc={};
function dataset(kind){
  const base=kind==="q"?QUAL:ALL, k=season+"|"+kind+"|"+CATS.map(c=>c[0]+W[c[0]]).join(",");
  if(!_dc[kind]||_dc[kind].k!==k)_dc[kind]={k:k,v:rescore(base)};
  return _dc[kind].v;
}
function cur(){return dataset($("qt").checked?"q":"a");}

const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const norm=s=>String(s).normalize("NFD").replace(/[\u0300-\u036f]/g,"").toLowerCase();
const hue=sc=>"hsl("+((sc-1)*13)+",70%,45%)";
const tInfo=r=>TEAMS[String(r.team).toUpperCase()]||{};
const tName=r=>tInfo(r).n||r.team;
const tText=r=>norm(r.name+" "+r.team+" "+tName(r)+" "+(tInfo(r).a||""));
const sub=r=>esc(r.team)+(r.pos?" · "+esc(r.pos):"");

/* ---------- position filter (checkboxes: G / F / C) ---------- */
const PK="nba_pos_v1", PRK="nba_prk_v1", POSN={G:"Guards",F:"Forwards",C:"Centers"};
const posSel=()=>[...document.querySelectorAll(".pos input:checked")].map(i=>i.value);
const rel=()=>posSel().length>0&&$("prk").checked;
const posNames=()=>posSel().map(x=>POSN[x]).join(" + ");
/* same scoring as the script: dense ranking, 10 = leader, 9 = ranks 2-5, 8 = 6-10, ... 1 = outside the top 40 */
function tierScore(rank){if(rank===1)return 10;if(rank<=5)return 9;if(rank>=41)return 1;return 8-Math.floor((rank-6)/5);}
function denseScores(vals,lower){
  const uniq=[...new Set(vals.filter(v=>v!==null&&v!==undefined))].sort((a,b)=>lower?a-b:b-a);
  const rk=new Map(uniq.map((v,i)=>[v,i+1]));
  return vals.map(v=>(v===null||v===undefined)?1:tierScore(rk.get(v)));
}
function rescore(rows){
  const sc=CATS.map(c=>denseScores(rows.map(r=>r.n[c[0]]),c[2]));
  return rows.map((r,i)=>{const s={},v={};CATS.forEach((c,j)=>{s[c[0]]=sc[j][i];v[c[0]]=fmtv(c,r.n[c[0]]);});return Object.assign({},r,{s:s,v:v,overall:wsum(s)});});
}
function pool(){
  const s=posSel(), rows=cur();
  if(!s.length)return rows;
  const sub=rows.filter(r=>r.g&&[...r.g].some(c=>s.includes(c)));
  return $("prk").checked?rescore(sub):sub;
}
function posChip(){const s=posSel();return s.length?'<span class="ct">'+posNames()+(rel()?' · ranked among them':'')+'</span>':"";}
function restorePos(){try{const s=JSON.parse(localStorage.getItem(PK)||"[]");document.querySelectorAll(".pos input").forEach(i=>{i.checked=s.includes(i.value);});$("prk").checked=localStorage.getItem(PRK)==="1";}catch(e){}}
function savePos(){try{localStorage.setItem(PK,JSON.stringify(posSel()));localStorage.setItem(PRK,$("prk").checked?"1":"0");}catch(e){}}

/* ---------- my team (saved in this browser) ---------- */
/* several teams, saved as {cur: which one is open, list: [{name, p: players, il: injured list, tk: taken in that league}]} */
const TMS="nba_teams_v1", MAXT=10;
function loadTeams(){
  const ids=a=>Array.isArray(a)?a.map(String):[];
  const d=loadJ(TMS,null);
  if(d&&Array.isArray(d.list)&&d.list.length)
  {
    // the old shared "taken" list moves to your first team
    const old=d.list.some(t=>t.tk)?[]:ids(loadJ("nba_taken_v1",[]));
    return {cur:d.list[d.cur]?d.cur:0,list:d.list.map((t,i)=>({name:String(t.name||"Team "+(i+1)),p:ids(t.p),il:ids(t.il),tk:i===0&&!t.tk?old:ids(t.tk)}))};
  }
  // first time: your old single team becomes Team 1
  return {cur:0,list:[{name:"Team 1",p:ids(loadJ("nba_myteam_v1",[])),il:ids(loadJ("nba_il_v1",[])),tk:ids(loadJ("nba_taken_v1",[]))}]};
}
let TS=loadTeams(), team, IL, TAKEN;
function useTeam(){const t=TS.list[TS.cur];team=t.p;IL=new Set(t.il.filter(id=>team.includes(id)));TAKEN=new Set(t.tk);}
function saveTeam(){const t=TS.list[TS.cur];t.p=team;t.il=[...IL];t.tk=[...TAKEN];try{localStorage.setItem(TMS,JSON.stringify(TS));}catch(e){}}
useTeam();
const teamName=()=>TS.list[TS.cur].name;
const askName=(msg,def)=>(window.prompt(msg,def)||"").trim().slice(0,20);
function teamAction(what){
  if(what==="new"){
    if(TS.list.length>=MAXT)return;
    const n=askName("Name your new team","Team "+(TS.list.length+1));
    if(!n)return;
    TS.list.push({name:n,p:[],il:[],tk:[]});TS.cur=TS.list.length-1;useTeam();
  }else if(what==="ren"){
    const n=askName("Rename this team",teamName());
    if(!n)return;
    TS.list[TS.cur].name=n;
  }else if(what==="del"){
    if(TS.list.length<2||!window.confirm("Delete “"+teamName()+"”? This can’t be undone."))return;
    TS.list.splice(TS.cur,1);TS.cur=Math.max(0,TS.cur-1);useTeam();
  }else{
    if(!TS.list[+what])return;
    TS.cur=+what;useTeam();
  }
  saveTeam();draw();
}
function teamBar(){
  let h='<div class="tbar">'+TS.list.map((t,i)=>'<button class="pill'+(i===TS.cur?' on':'')+'" data-tm="'+i+'">'+esc(t.name)+'</button>').join("");
  if(TS.list.length<MAXT)h+='<button class="pill" data-tm="new">＋ New team</button>';
  h+='</div><div class="tbar"><button class="lnk" data-tm="ren">Rename</button>';
  if(TS.list.length>1)h+='<button class="lnk" data-tm="del">Delete team</button>';
  return h+'</div>';
}
const inTeam=id=>team.includes(id);
function toggleTeam(id){team=inTeam(id)?team.filter(x=>x!==id):[...team,id];if(!team.includes(id)&&IL.has(id)){IL.delete(id);saveIL();}saveTeam();}
function saveIL(){saveTeam();}
const star=id=>'<button class="st'+(inTeam(id)?' on':'')+'" data-st="'+id+'" aria-label="Add or remove from my team">'+(inTeam(id)?'★':'☆')+'</button>';

function avFail(img){const s=img.parentNode;s.classList.add("ini");s.textContent=s.dataset.ini;}
const LOGO="https://a.espncdn.com/i/teamlogos/nba/500/";
function tlogo(code,size){
  const i=TEAMS[String(code).toUpperCase()]||{}, ini=esc(String(code).toUpperCase());
  if(!i.l)return '<span class="av ini" style="--s:'+size+'px">'+ini+'</span>';
  return '<span class="av tl" data-ini="'+ini+'" style="--s:'+size+'px"><img loading="lazy" alt="" src="'+LOGO+i.l+'.png" onerror="avFail(this)"></span>';
}
function av(r,size){
  const ini=esc(r.name.split(" ").map(w=>w[0]).slice(0,2).join(""));
  return '<span class="av" data-ini="'+ini+'" style="--s:'+size+'px"><img loading="lazy" alt="" src="'+esc(r.photo||(ESPNP+r.id+".png"))+'" onerror="avFail(this)"></span>';
}

/* ---------- search (players AND teams) ---------- */
function prow(r){
  return '<div class="row" data-id="'+r.id+'">'+av(r,36)+'<span class="nm">'+esc(r.name)+'<small>'+ib(r.id)+sub(r)+'</small></span><span class="val">'+r.overall+'<small>/100</small></span>'+star(r.id)+'</div>';
}
function searchHTML(q){
  const rows=pool(), nq=norm(q.trim());
  const teams={};
  rows.forEach(r=>{(teams[tName(r)]=teams[tName(r)]||[]).push(r);});
  const mt=Object.keys(teams).filter(n=>{const r=teams[n][0];return norm(n+" "+r.team+" "+(tInfo(r).a||"")).includes(nq);});
  const byTeam=mt.length>=1&&mt.length<=3;
  const shown=new Set();
  let h="";
  if(byTeam){
    mt.forEach(n=>{
      const list=teams[n].slice().sort((a,b)=>b.overall-a.overall);
      list.forEach(r=>shown.add(r.id));
      const avg=Math.round(list.reduce((t,r)=>t+r.overall,0)/list.length*10)/10;
      h+='<section class="card"><div class="ch th2"><span class="cnt2">'+list.length+' players</span>'+tlogo(list[0].team,28)+'<span class="ttl">'+esc(n)+'</span><span class="avg2"><small>avg</small> '+avg+'<small>/100</small></span><span class="stsp"></span></div>'+list.map(prow).join("")+'</section>';
    });
  }
  const cand=byTeam?rows.filter(r=>!shown.has(r.id)&&norm(r.name).includes(nq)):rows.filter(r=>tText(r).includes(nq));
  const pm=cand.slice().sort((a,b)=>b.overall-a.overall).slice(0,30);
  if(pm.length)h+='<section class="card"><div class="ch">Players</div>'+pm.map(prow).join("")+'</section>';
  if(!h)h='<section class="card"><div class="empty">No players or teams found.'+($("qt").checked?' Try turning off “Qualified players only”.':'')+'</div></section>';
  return '<div class="stack">'+h+'</div>';
}

/* ---------- injury badges + rank movement ---------- */
function ibt(s){const t=String(s||"").toLowerCase();return t.includes("out")?"OUT":t.includes("day")?"DTD":t.includes("question")?"Q":t.includes("doubt")?"D":t.includes("prob")?"P":s?String(s).slice(0,4).toUpperCase():"";}
function ib(id){const i=isCur()?INJ[id]:null;if(!i||!i.s)return "";const t=ibt(i.s);return '<span class="ib'+(t==="OUT"?" out":"")+'" title="'+esc(i.s+(i.d?": "+i.d:""))+'">'+t+'</span>';}
/* when scores are re-ranked within a position, last time's overall is re-ranked the same way so the comparison is like for like */
function relBaseOverall(rows){
  const idx=CATS.map(c=>BASE.k.indexOf(c[0]));
  if(idx.some(i=>i<0))return {};   // last time's numbers don't include every chosen stat
  const have=rows.filter(r=>BASE.p[r.id]);
  const sc=CATS.map((c,j)=>denseScores(have.map(r=>BASE.p[r.id][2+idx[j]]),c[2])), m={};
  have.forEach((r,i)=>{const s={};CATS.forEach((c,j)=>{s[c[0]]=sc[j][i];});m[r.id]=wsum(s);});
  return m;
}
function overallDelta(r){
  if(!BASE||!isCur())return null;
  const b=BASE.p[r.id];if(!b)return null;
  const bo=(rel()||wActive())?relBaseOverall(rel()?pool():cur())[r.id]:($("qt").checked?b[1]:b[0]);
  return(bo===null||bo===undefined)?null:Math.round((r.overall-bo)*10)/10;
}
function moves(rows,k,lower){
  if(!BASE||!isCur())return null;
  const idx=k==="overall"?-1:BASE.k.indexOf(k), both=[];
  if(k!=="overall"&&idx<0)return null;
  const rb=(k==="overall"&&(rel()||wActive()))?relBaseOverall(rel()?rows:cur()):null;
  rows.forEach(r=>{
    const b=BASE.p[r.id];if(!b)return;
    const cv=k==="overall"?r.overall:r.n[k], bv=k==="overall"?(rb?rb[r.id]:($("qt").checked?b[1]:b[0])):b[2+idx];
    if(cv===null||cv===undefined||bv===null||bv===undefined)return;
    both.push({id:r.id,c:cv,b:bv});
  });
  const better=(x,y)=>lower?x<y:x>y, out={};
  both.forEach(p=>{let cr=1,br=1;both.forEach(o=>{if(better(o.c,p.c))cr++;if(better(o.b,p.b))br++;});out[p.id]=br-cr;});
  return out;
}
function mvh(mv,id){
  const d=mv&&mv[id];if(!d)return "";
  return '<span class="mv '+(d>0?"up":"dn")+'" title="Rank change vs '+agoText(BASE.days)+'">'+(d>0?"▲":"▼")+Math.abs(d)+'</span>';
}

/* ---------- Leaders (front page) ---------- */
function topList(rows,k,lower){
  return rows.filter(r=>r.n[k]!=null).sort((a,b)=>{
    if(a.s[k]!==b.s[k])return b.s[k]-a.s[k];
    if(a.n[k]!==b.n[k])return lower?a.n[k]-b.n[k]:b.n[k]-a.n[k];
    return b.overall-a.overall;
  }).slice(0,10);
}
function card(em,title,list,val,k,cls,mv){
  if(!list.length)return "";
  const f=list[0];
  let h='<section class="card '+(cls||"")+'"><div class="ch"><span class="em">'+em+'</span><span class="ttl">'+title+'</span></div>';
  h+='<div class="lead" data-id="'+f.id+'">'+av(f,72)+'<div class="nm"><b>'+esc(f.name)+'</b><small>'+ib(f.id)+sub(f)+' · '+f.mpg+' MPG</small></div><div class="big">'+mvh(mv,f.id)+val(f)+'</div></div>';
  list.slice(1).forEach((r,i)=>{
    h+='<div class="row" data-id="'+r.id+'"><span class="rk">'+(i+2)+'</span>'+av(r,36)+'<span class="nm">'+esc(r.name)+'<small>'+ib(r.id)+sub(r)+'</small></span><span class="val">'+mvh(mv,r.id)+val(r)+'</span></div>';
  });
  return h+'<button class="cf" data-k="'+k+'">Full ranking →</button></section>';
}
function lbar(){
  let h="";
  if(wActive())h+='<div class="fbar">⚙️ Your custom setup is on: the overall rating uses the stats and weights you chose, and the leaderboards below show your chosen stats.</div>';
  if(posSel().length)h+='<div class="fbar">Showing '+posNames().toLowerCase()+' only · '+(rel()?'scores re-ranked among them':'scores still compare with the whole league')+'</div>';
  if(BASES&&isCur())h+='<span>Trend arrows:</span>'+["d1","d7"].filter(k=>BASES[k]).map(k=>'<button class="pill'+(trend===k?' on':'')+'" data-tr="'+k+'">'+(k==="d1"?"vs yesterday":"vs last week")+'</button>').join("");
  return h?'<div class="lbar">'+h+'</div>':"";
}
let teamsAll=false;
function teamCard(rows){
  const g={};
  rows.forEach(r=>{const t=tName(r),o=g[t]||(g[t]={t:t,n:0,s:0,a:r.team});o.n++;o.s+=r.overall;});
  const list=Object.values(g).filter(o=>o.n>=2).map(o=>({t:o.t,n:o.n,a:o.a,m:Math.round(o.s/o.n*10)/10})).sort((x,y)=>y.m-x.m||y.n-x.n);
  if(!list.length)return "";
  const shown=teamsAll?list:list.slice(0,10), f=shown[0];
  let h='<section class="card"><div class="ch"><span class="em">🏆</span><span class="ttl">Team ranking</span><span class="ct">avg player rating</span></div>';
  h+='<div class="lead" data-team="'+esc(f.t)+'">'+tlogo(f.a,72)+'<div class="nm"><b>'+esc(f.t)+'</b><small>'+f.n+' players</small></div><div class="big">'+f.m+'<small>/100</small></div></div>';
  shown.slice(1).forEach((o,i)=>{h+='<div class="row" data-team="'+esc(o.t)+'"><span class="rk">'+(i+2)+'</span>'+tlogo(o.a,36)+'<span class="nm">'+esc(o.t)+'<small>'+o.n+' players</small></span><span class="val">'+o.m+'<small>/100</small></span></div>';});
  if(list.length>10)h+='<button class="cf" data-tall="1">'+(teamsAll?"Show top 10 only":"Show all "+list.length+" teams")+'</button>';
  return h+'</section>';
}
function renderLeaders(){
  const rows=pool(), q=$("q").value.trim();
  let h="";
  if(!rows.length){h='<section class="card"><div class="empty">No players match the selected positions. Position data comes from ESPN, and some players may be missing it.</div></section>';}
  else if(q){h=searchHTML(q);}
  else{
    const overall=[...rows].sort((a,b)=>b.overall-a.overall).slice(0,10);
    h=lbar()+'<div class="grid">'+card("👑",wActive()?"Overall (custom)":"Overall rating",overall,r=>r.overall+'<small>/100</small>',"overall","first",moves(rows,"overall",false))+teamCard(rows);
    CATS.forEach(c=>{h+=card(c[3],c[4],topList(rows,c[0],c[2]),r=>r.v[c[0]],c[0],"",moves(rows,c[0],c[2]));});
    h+='</div>';
  }
  $("leaders").innerHTML=h;
}

/* ---------- table rows (Full list + My team) ---------- */
const getColW=nameW=>[46,nameW||(window.innerWidth<700?130:270),64,48,52,44,92,...CATS.map(()=>60)];
const colGroup=nameW=>getColW(nameW).map(w=>'<col style="width:'+w+'px">').join("");
const tableW=nameW=>getColW(nameW).reduce((a,b)=>a+b,0);
function layoutTable(){
  ["cg1","cg2"].forEach(id=>{$(id).innerHTML=colGroup();});
  ["t1","t2"].forEach(id=>{$(id).style.minWidth=tableW()+"px";$(id).style.width="100%";});
}
function wireTableScroll(){const b=$("bwrap");b.addEventListener("scroll",()=>{$("hwrap").scrollLeft=b.scrollLeft;b.classList.toggle("sc",b.scrollLeft>6);});}
const getCols=()=>[["name","Player"],["team","Team"],["pos","Pos"],["mpg","MPG"],["gp","GP"],["overall","Overall"],...CATS.map(c=>[c[0],c[1]])];
function val(r,k){return k in r.s?r.s[k]:(k==="mpg"?parseFloat(r.mpg):r[k]);}
function cmpBy(k,a,b){
  if(k in a.s){
    if(a.s[k]!==b.s[k])return a.s[k]-b.s[k];
    const lower=CATS.find(c=>c[0]===k)[2],x=a.n[k],y=b.n[k];
    if(x==null&&y==null)return 0;if(x==null)return -1;if(y==null)return 1;
    return lower?y-x:x-y;
  }
  const x=val(a,k),y=val(b,k);return x>y?1:x<y?-1:0;
}
function cmp(a,b){return cmpBy(key,a,b);}
function trow(r,extra,cls){
  return '<tr data-id="'+r.id+'"'+(cls?' class="'+cls+'"':'')+'><td class="pk">'+av(r,32)+'</td><td class="nmc"><span class="pc">'+star(r.id)+'<span class="nmt" title="'+esc(r.name)+'">'+esc(r.name)+'</span>'+ib(r.id)+(extra||"")+'</span></td><td>'+esc(r.team)+'</td><td>'+esc(r.pos||"—")+'</td><td>'+r.mpg+'</td><td>'+r.gp+'</td><td class="o">'+r.overall+'</td>'+
    CATS.map(c=>'<td class="sc"><b style="background:'+hue(r.s[c[0]]).replace("hsl","hsla").replace(")",",.35)")+'">'+r.s[c[0]]+'</b><small>'+r.v[c[0]]+'</small></td>').join("")+'</tr>';
}
function renderTable(){
  $("h").innerHTML='<tr><th class="pk"></th>'+getCols().map(c=>'<th data-k="'+c[0]+'">'+c[1]+(c[0]===key?(dir<0?" ▼":" ▲"):"")+"</th>").join("")+"</tr>";
  document.querySelectorAll("#h th[data-k]").forEach(t=>t.onclick=()=>{const k=t.dataset.k;if(k===key)dir=-dir;else{key=k;dir=(k==="name"||k==="team")?1:-1;}renderTable();});
  const nq=norm($("q").value.trim());
  const rows=pool().filter(r=>tText(r).includes(nq)).sort((a,b)=>cmp(a,b)*dir);
  $("b").innerHTML=rows.map(r=>trow(r)).join("");
}

/* ---------- My team ---------- */
function posBox(mine){
  const cnt={G:0,F:0,C:0}, w={G:0,F:0,C:0}, raw={};
  let hyb=0, unk=0;
  mine.forEach(r=>{
    const g=(r.g||"").split("").filter(Boolean);
    if(!g.length)unk++;
    if(g.length>1)hyb++;
    g.forEach(c=>{cnt[c]++;w[c]+=1/g.length;});
    if(r.pos)raw[r.pos]=(raw[r.pos]||0)+1;
  });
  const ORD=["PG","SG","G","G-F","SF","PF","F","F-C","C"], rk=k=>{const i=ORD.indexOf(k);return i<0?99:i;};
  const rawTxt=Object.keys(raw).sort((a,b)=>rk(a)-rk(b)||a.localeCompare(b)).map(k=>k+" "+raw[k]);
  if(hyb)rawTxt.push(hyb+" player"+(hyb===1?"":"s")+" listed at two positions count in both");
  if(unk)rawTxt.push(unk+" without a listed position");
  const n=mine.length, tot=w.G+w.F+w.C;
  const LONG={G:"guard",F:"forward",C:"center"}, WHY={G:"assists, steals and 3-point shooting",F:"a mix of scoring and rebounding",C:"rebounds, blocks and field goal %"};
  let sug;
  if(n<4||tot===0)sug="Add a few more players to get a position check.";
  else{
    const ord=["G","F","C"].sort((a,b)=>w[a]-w[b]), lo=ord[0], hi=ord[2];
    const lop=w[hi]/tot>=0.6||(w[lo]===0&&n>=5);
    sug=lop?"⚖️ Your team leans "+LONG[hi]+" ("+cnt[hi]+" of "+n+" players). Consider adding a "+LONG[lo]+" for "+WHY[lo]+".":"✅ Your position mix looks balanced.";
  }
  return '<div class="cap">Position breakdown</div><div class="pb">'+["G","F","C"].map(c=>'<div><b>'+cnt[c]+'</b><small>'+POSN[c]+'</small></div>').join("")+'</div>'+
    (rawTxt.length?'<div class="cap">'+rawTxt.join(" · ")+'</div>':'')+'<div class="sug">'+sug+'</div>';
}
function summary(mine,ilCount){
  const n=mine.length;
  const avgO=(mine.reduce((s,r)=>s+r.overall,0)/n).toFixed(1);
  const avg=c=>mine.reduce((s,r)=>s+r.s[c[0]],0)/n;
  const ranked=CATS.map(c=>({c:c,a:avg(c)})).sort((x,y)=>y.a-x.a);
  const lab=o=>o.c[3]+" "+o.c[1];
  const best=ranked.slice(0,2).map(lab).join(", "), worst=ranked.slice(-2).reverse().map(lab).join(", ");
  const tot=k=>mine.reduce((s,r)=>s+(r.n[k]||0),0).toFixed(1);
  let h='<section class="card"><div class="ch"><span class="em">⭐</span><span class="ttl">'+esc(teamName())+'</span><span class="ct">'+n+' player'+(n===1?"":"s")+(ilCount?' · '+ilCount+' on IL':'')+'</span></div>';
  h+='<div class="lead static"><div class="nm"><b>Average overall</b><small>Strongest: '+best+'<br>Weakest: '+worst+'</small></div><div class="big">'+avgO+'<small>/100</small></div></div>';
  h+=posBox(mine);
  h+='<div class="cap">Combined per-game totals</div><div class="tot">'+
    [["ppg","PTS"],["rpg","REB"],["apg","AST"],["spg","STL"],["bpg","BLK"],["tov","TO"]].map(p=>'<div><b>'+tot(p[0])+'</b><small>'+p[1]+'</small></div>').join("")+'</div>';
  h+='</section>';
  const prof='<section class="card"><div class="ch"><span class="em">📊</span><span class="ttl">Category strengths</span><span class="ct">average score, 1 to 10</span></div><div class="prof" style="padding-top:8px">'+
    CATS.map(c=>{const a=avg(c);return '<div class="br avg"><span>'+c[3]+' '+c[1]+'</span><span class="bt"><i style="width:'+(a*10)+'%;background:'+hue(a)+'"></i></span><span class="bs">'+a.toFixed(1)+'</span></div>';}).join("")+'</div></section>';
  return {a:h,b:prof};
}
function shell(id,head,body,nameW){
  const st='style="min-width:'+tableW(nameW)+'px;width:100%"';
  return '<div class="sh"><div class="hwrap" id="'+id+'h"><table class="ft" '+st+'><colgroup>'+colGroup(nameW)+'</colgroup><thead>'+head+'</thead></table></div><div class="bwrap" id="'+id+'b"><table class="ft" '+st+'><colgroup>'+colGroup(nameW)+'</colgroup><tbody>'+body+'</tbody></table></div></div>';
}
function syncShell(id){const b=$(id+"b");if(b)b.addEventListener("scroll",()=>{$(id+"h").scrollLeft=b.scrollLeft;b.classList.toggle("sc",b.scrollLeft>6);});}
let tkey="overall", tdir=-1;
function injuryCard(all){
  const hurt=isCur()?all.filter(r=>INJ[r.id]&&INJ[r.id].s):[];
  if(!hurt.length)return "";
  let h='<section class="card icard"><div class="ch"><span class="em">🩺</span><span class="ttl">Injury report</span><span class="ct">'+hurt.length+' of your players</span></div>';
  hurt.forEach(r=>{
    const i=INJ[r.id], on=IL.has(r.id);
    h+='<div class="row" data-id="'+r.id+'">'+av(r,40)+'<span class="nm" style="white-space:normal">'+esc(r.name)+'<small>'+ib(r.id)+sub(r)+'</small><span class="fl">'+esc(i.s+(i.d?": "+i.d:""))+'</span></span><button class="ilb lg'+(on?' on':'')+'" data-il="'+r.id+'">'+(on?"On IL · undo":"Move to IL")+'</button></div>';
  });
  return h+'<div class="cap">Players on IL stay on your team but don’t count toward your team totals until you move them back.</div></section>';
}
function renderTeam(){
  const rows=cur(), byId={};
  rows.forEach(r=>{byId[r.id]=r;});
  const q=$("q").value.trim();
  if(!["name","team","pos","mpg","gp","overall"].includes(tkey)&&!CATS.some(c=>c[0]===tkey)){tkey="overall";tdir=-1;}
  const sorter=(a,b)=>cmpBy(tkey,a,b)*tdir;
  const all=team.map(id=>byId[id]).filter(Boolean);
  const mine=all.filter(r=>!IL.has(r.id)).sort(sorter), onIL=all.filter(r=>IL.has(r.id)).sort(sorter);
  const missing=team.filter(id=>!byId[id]).length;
  let h=teamBar();
  if(q)h+='<div class="cap" style="margin-left:2px">Tap ☆ to add players to '+esc(teamName())+'</div>'+searchHTML(q)+'<div style="height:12px"></div>';
  if(!team.length){
    h+='<section class="card"><div class="empty">This team is empty. Type a player or a team (try “Lakers”) in the search box above, then tap ☆ next to a player to add them.</div></section>';
  }else{
    let top="";
    if(mine.length){const sm=summary(mine,onIL.length);top='<div class="tc">'+sm.a+injuryCard(all)+'</div><div class="tc">'+sm.b+'</div>';}
    else if(all.length)top='<div class="tc"><section class="card"><div class="empty">All of your players are on the injured list, so there are no team totals yet.</div></section></div><div class="tc">'+injuryCard(all)+'</div>';
    if(top)h+='<div class="tw2">'+top+'</div>';
    if(all.length){
      const head='<tr><th class="pk"></th>'+getCols().map(c=>'<th data-tsort="'+c[0]+'">'+c[1]+(c[0]===tkey?(tdir<0?" ▼":" ▲"):"")+'</th>').join("")+'</tr>';
      const ilb=r=>(IL.has(r.id)||(isCur()&&INJ[r.id]&&INJ[r.id].s))?'<button class="ilb'+(IL.has(r.id)?' on':'')+'" data-il="'+r.id+'" title="Move to or from the injured list">IL</button>':'';
      let body=mine.map(r=>trow(r,ilb(r),"")).join("");
      if(onIL.length)body+='<tr class="ilh"><td colspan="'+(getCols().length+1)+'">🩹 Injured list · not counted in your team totals</td></tr>'+onIL.map(r=>trow(r,ilb(r),"il")).join("");
      h+=shell("mt",head,body,window.innerWidth<700?156:undefined);
    }
    if(missing)h+='<p class="note">'+missing+' saved player'+(missing===1?" isn’t":"s aren’t")+' rated in this view (not qualified, or not in the data). Turn off “Qualified players only” to see them.</p>';
    h+='<p class="note">Your teams are saved in this browser on this device. Ratings update every night.</p>';
  }
  $("myteam").innerHTML=h;
  syncShell("mt");
}

/* ---------- Research tab: compare, games this week, hot and cold ---------- */
let cmpIds=[], wk=0;
const findRow=id=>cur().find(r=>r.id===id)||dataset("a").find(r=>r.id===id);
function addCmp(id){if(cmpIds.includes(id))return;if(cmpIds.length>=3)cmpIds.shift();cmpIds.push(id);}
function cmpSearch(v){
  const cb=document.querySelector('[data-clr="cq"]');if(cb)cb.style.display=v?"":"none";
  const box=$("cres"),nq=norm(v.trim());
  if(!box)return;
  if(!nq){box.innerHTML="";return;}
  const m=cur().filter(r=>tText(r).includes(nq)).sort((a,b)=>b.overall-a.overall).slice(0,6);
  box.innerHTML=m.length?m.map(r=>'<div class="row" data-cmp="'+r.id+'">'+av(r,32)+'<span class="nm">'+esc(r.name)+'<small>'+ib(r.id)+sub(r)+'</small></span><span class="val">'+r.overall+'<small>/100</small></span></div>').join(""):'<div class="empty">No matches</div>';
}
function cmpTable(rows){
  const n=rows.length, maxO=Math.max(...rows.map(r=>r.overall));
  const best=c=>{const v=rows.filter(r=>r.n[c[0]]!=null).map(r=>r.n[c[0]]);return v.length?(c[2]?Math.min(...v):Math.max(...v)):null;};
  let h='<div class="cg" style="grid-template-columns:92px repeat('+n+',1fr)"><div></div>';
  rows.forEach(r=>{h+='<div class="cc"><button class="rmv" data-rm="'+r.id+'" aria-label="Remove">×</button>'+av(r,56)+'<b>'+esc(r.name)+'</b><small>'+sub(r)+'</small>'+ib(r.id)+'</div>';});
  h+='<div class="cl">Overall</div>';
  rows.forEach(r=>{h+='<div class="cv'+(n>1&&r.overall===maxO?' w':'')+'"><b>'+r.overall+'</b><small>/100</small></div>';});
  h+='<div class="cl">MPG · GP</div>';
  rows.forEach(r=>{h+='<div class="cv"><small>'+r.mpg+' · '+r.gp+'</small></div>';});
  CATS.forEach(c=>{
    const b=best(c);
    h+='<div class="cl">'+c[3]+' '+c[1]+'</div>';
    rows.forEach(r=>{const sc=r.s[c[0]], win=n>1&&b!==null&&r.n[c[0]]===b;
      h+='<div class="cv'+(win?' w':'')+'"><span class="bt"><i style="width:'+(sc*10)+'%;background:'+hue(sc)+'"></i></span><b>'+sc+'</b> <small>'+r.v[c[0]]+'</small></div>';});
  });
  return h+'</div>';
}
function weekCard(){
  let h='<section class="card wcard"><div class="ch"><span class="em">📅</span>Games this week</div>';
  if(!isCur())return h+'<div class="empty">Games this week is for the current season. Switch the season at the top of the page.</div></section>';
  if(!SCHED.length||!Object.keys(SCHED[wk].teams).length)return h+'<div class="empty">The schedule isn’t available yet. It will appear after the next update.</div></section>';
  const w=SCHED[wk];
  h+='<div class="mini">'+SCHED.map((x,i)=>'<button class="pill'+(i===wk?' on':'')+'" data-wk="'+i+'">'+(i===0?"This week":"Next week")+'</button>').join("")+'</div><div class="cap">'+esc(w.label)+'</div>';
  const es=Object.keys(w.teams).map(t=>({t:t,d:w.teams[t],n:w.teams[t].filter(x=>x).length})).sort((a,b)=>b.n-a.n||a.t.localeCompare(b.t));
  const hdr='<div class="tm hd"><span></span><div class="wk hd">'+["Mon","Tue","Wed","Thu","Fri","Sat","Sun"].map(x=>'<span>'+x+'</span>').join("")+'</div></div>';
  let last=-1;
  es.forEach(e=>{
    if(e.n!==last){h+='<div class="gh grp">'+e.n+' game'+(e.n===1?"":"s")+'</div>'+hdr;last=e.n;}
    h+='<div class="tm"><span class="tn">'+esc(e.t)+'</span><div class="wk">'+e.d.map(x=>'<div class="dc"><span class="dot'+(x?(x.s===2?' d':' u'):'')+'"></span><small>'+(x?(x.h?"":"@")+esc(x.o):"")+'</small>'+(x&&x.s===2&&x.p?'<small class="sc '+(x.w?'w':'l')+'">'+(x.w?'W':'L')+' '+esc(x.p)+'</small>':'')+'</div>').join("")+'</div></div>';
  });
  return h+'<div class="cap">Orange dots are upcoming games, gray dots are games already played. “@” means an away game. Finished games show W or L and the final score, with the team’s own score first.</div></section>';
}
function frow(x){
  const r=x.r,a=x.f.a;
  return '<div class="row" data-id="'+r.id+'">'+av(r,36)+'<span class="nm">'+esc(r.name)+'<small>'+ib(r.id)+sub(r)+'</small><span class="fl">'+a[0]+' pts · '+a[1]+' reb · '+a[2]+' ast</span></span><span class="val '+(x.f.d>0?"up":"dn")+'">'+(x.f.d>0?"+":"")+x.f.d+'</span>'+star(r.id)+'</div>';
}
function formCard(){
  let h='<section class="card fcard"><div class="ch"><span class="em">🌡️</span>Hot and cold (last 5 games)</div>';
  if(!isCur())return h+'<div class="empty">Hot and cold is for the current season. Switch the season at the top of the page.</div></section>';
  const byId={};pool().forEach(r=>{byId[r.id]=r;});
  const list=Object.keys(FORM).filter(id=>byId[id]).map(id=>({r:byId[id],f:FORM[id]}));
  if(!list.length)return h+'<div class="empty">The hot and cold list will appear once the app has saved each player’s last 5 games. It builds up over the first update or two.</div></section>';
  const hot=list.filter(x=>x.f.d>0).sort((a,b)=>b.f.d-a.f.d).slice(0,6);
  const cold=list.filter(x=>x.f.d<0).sort((a,b)=>a.f.d-b.f.d).slice(0,6);
  h+='<div class="gh">🔥 Hot</div>'+(hot.map(frow).join("")||'<div class="empty">None right now.</div>');
  h+='<div class="gh">🧊 Cold</div>'+(cold.map(frow).join("")||'<div class="empty">None right now.</div>');
  return h+'<div class="cap">Form compares the last 5 games with the season, using the same 1-10 scoring on points, rebounds, assists, steals, blocks and turnovers. +9 means about 9 more rating points (out of 60) than usual. Shooting percentages are left out because 5 games is too few to trust.</div></section>';
}
/* ---------- Streaming helper: best pickups by schedule, hiding players already taken ---------- */
function loadJ(k,d){try{const v=JSON.parse(localStorage.getItem(k)||"null");return v==null?d:v;}catch(e){return d;}}
let SO=Object.assign({min:3,hideTaken:true,hideOut:true},loadJ("nba_stream_v1",{})), streamAll=false;
function saveTaken(){saveTeam();}
function saveSO(){try{localStorage.setItem("nba_stream_v1",JSON.stringify(SO));}catch(e){}}
const tkBtn=id=>team.includes(id)?'<span class="tkm" title="On your team">★</span>':'<button class="tkb'+(TAKEN.has(id)?' on':'')+'" data-tk="'+id+'" aria-label="Mark taken or available" title="'+(TAKEN.has(id)?"Taken in your league (tap to undo)":"Tap to mark as taken in your league")+'">'+(TAKEN.has(id)?'✅':'🚫')+'</button>';
function takenSearch(v){
  const cb=document.querySelector('[data-clr="tq"]');if(cb)cb.style.display=v?"":"none";
  const box=$("tres"),nq=norm(v.trim());
  if(!box)return;
  if(!nq){box.innerHTML="";return;}
  const m=cur().filter(r=>tText(r).includes(nq)).sort((a,b)=>b.overall-a.overall).slice(0,6);
  box.innerHTML=m.length?m.map(r=>'<div class="row" data-id="'+r.id+'">'+av(r,32)+'<span class="nm">'+esc(r.name)+'<small>'+ib(r.id)+sub(r)+'</small></span><span class="val">'+r.overall+'<small>/100</small></span>'+tkBtn(r.id)+'</div>').join(""):'<div class="empty">No matches</div>';
}
function teamGames(r){
  const arr=((SCHED[wk]||{}).teams||{})[tName(r)];
  if(!arr)return {n:0,left:0,list:[]};
  const days=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], list=[];
  arr.forEach((x,i)=>{if(x&&(wk===1||x.s===1))list.push(days[i]+" "+(x.h?"":"@")+x.o);});
  return {n:arr.filter(x=>x).length,left:arr.filter(x=>x&&x.s===1).length,list:list};
}
function streamCard(){
  let h='<section class="card scard"><div class="ch"><span class="em">🎯</span><span class="ttl">Streaming helper</span><select id="stm" class="tsel" aria-label="Team or league">'+TS.list.map((t,i)=>'<option value="'+i+'"'+(i===TS.cur?' selected':'')+'>'+esc(t.name)+'</option>').join("")+'</select></div>';
  if(!isCur())return h+'<div class="empty">The streaming helper is for the current season. Switch the season at the top of the page.</div></section>';
  if(!SCHED.length||!Object.keys(SCHED[wk].teams).length)return h+'<div class="empty">The schedule isn’t available yet. It will appear after the next update.</div></section>';
  h+='<div class="mini">'+SCHED.map((x,i)=>'<button class="pill'+(i===wk?' on':'')+'" data-wk="'+i+'">'+(i===0?"This week":"Next week")+'</button>').join("")+'</div>';
  h+='<div class="mini" style="align-items:center"><span class="cap" style="margin:0">'+(wk===0?"Games left, at least:":"Games, at least:")+'</span>'+[2,3,4].map(n=>'<button class="pill'+(SO.min===n?' on':'')+'" data-sm="'+n+'">'+n+'</button>').join("")+'</div>';
  h+='<div class="opts"><label><input type="checkbox" data-so="hideTaken"'+(SO.hideTaken?' checked':'')+'> Hide players already taken</label><label><input type="checkbox" data-so="hideOut"'+(SO.hideOut?' checked':'')+'> Hide players who are OUT</label></div>';
  h+='<div class="cin"><div class="sw"><input id="tq" type="search" placeholder="Mark players taken in your league" autocomplete="off"><button class="clr" type="button" data-clr="tq" aria-label="Clear search" style="display:none">×</button></div><div id="tres"></div></div>';
  h+='<div class="cap">'+TAKEN.size+' marked taken in '+esc(teamName())+'’s league'+(TAKEN.size?' · <button class="lnk" id="tclear">Clear all</button>':'')+' · players on your selected team count as taken</div>';
  const mine=new Set(team), isT=id=>TAKEN.has(id)||mine.has(id);
  let rows=pool().map(r=>({r:r,g:teamGames(r)})).filter(x=>x.g.left>=SO.min);
  if(SO.hideOut)rows=rows.filter(x=>!(INJ[x.r.id]&&ibt(INJ[x.r.id].s)==="OUT"));
  if(SO.hideTaken)rows=rows.filter(x=>!isT(x.r.id));
  rows.sort((a,b)=>b.r.overall-a.r.overall||b.g.left-a.g.left);
  if(!rows.length)return h+'<div class="empty">No players match. Try fewer games, or show taken players.</div></section>';
  h+='<div class="gh">Best available by overall rating</div>';
  rows.slice(0,streamAll?60:15).forEach(x=>{
    const r=x.r,g=x.g,t=isT(r.id);
    h+='<div class="row srow'+(t?' dim':'')+'" data-id="'+r.id+'">'+av(r,36)+'<span class="nm">'+esc(r.name)+'<small>'+ib(r.id)+sub(r)+'</small><span class="fl">'+(wk===0&&g.n!==g.left?g.left+" of "+g.n+" games left":g.left+" games")+' · '+esc(g.list.join(" · "))+'</span></span><span class="val">'+r.overall+'<small>/100</small></span>'+tkBtn(r.id)+'</div>';
  });
  if(rows.length>15)h+='<button class="cf" data-sall="1">'+(streamAll?"Show fewer":"Show more ("+Math.min(rows.length,60)+")")+'</button>';
  return h+'<div class="cap">Players are ranked by your overall rating (with your categories and weights). Tap 🚫 to mark someone as taken in your league; they disappear from this list.</div></section>';
}
/* phones: show one Research section at a time (or all of them) */
let rsv="ccard";
const RSV=[["ccard","Compare"],["scard","Streaming"],["wcard","Games this week"],["fcard","Hot and cold"],["all","All"]];
const rsTabs=()=>'<div class="rtabs">'+RSV.map(x=>'<button class="pill'+(x[0]===rsv?' on':'')+'" data-rsv="'+x[0]+'">'+x[1]+'</button>').join("")+'</div>';
function renderResearch(){
  const q=$("q").value.trim();
  if(q){$("research").innerHTML=searchHTML(q);return;}   // same results as on the Leaders tab
  const prev=$("cq")?$("cq").value:"", prevT=$("tq")?$("tq").value:"";
  const rows=cmpIds.map(findRow).filter(Boolean);
  let c='<section class="card ccard"><div class="ch"><span class="em">⚖️</span>Compare players<span class="ct">up to 3</span></div><div class="cin"><div class="sw"><input id="cq" type="search" placeholder="Search a player to add" autocomplete="off"><button class="clr" type="button" data-clr="cq" aria-label="Clear search" style="display:none">×</button></div><div id="cres"></div></div>';
  c+=rows.length?cmpTable(rows)+(rows.length<2?'<div class="cap">Add one more player to compare.</div>':''):'<div class="empty">Search above to pick two or three players.</div>';
  c+='</section>';
  $("research").innerHTML=rsTabs()+'<div class="rs v-'+rsv+'"><div class="tc">'+c+streamCard()+formCard()+'</div><div class="tc">'+weekCard()+'</div></div>';
  if(prev){$("cq").value=prev;cmpSearch(prev);}
  if(prevT&&$("tq")){$("tq").value=prevT;takenSearch(prevT);}
}

/* ---------- Player sheet ---------- */
let sheetId=null, rgStat="pts";
const RG=[["pts","PTS",5,"ppg"],["reb","REB",6,"rpg"],["ast","AST",7,"apg"],["stl","STL",8,"spg"],["blk","BLK",9,"bpg"],["tov","TO",10,"tov"],["tpm","3PM",11,"tpm"],["min","MIN",4,"min"]];
function rgChart(g,def,avg){
  const vals=g.map(x=>x[def[2]]), VW=340, VH=130, L=10, R=10, T=18, B=26, n=vals.length;
  const lo0=Math.min(...vals,avg), hi0=Math.max(...vals,avg), pad=(hi0-lo0)*0.2||1;
  let lo=lo0-pad, hi=hi0+pad; if(lo0>=0&&lo<0)lo=0;
  const X=i=>n===1?VW/2:L+(VW-L-R)*i/(n-1), Y=v=>T+(VH-T-B)*(1-(v-lo)/(hi-lo)), f=x=>x.toFixed(1);
  let svg='<svg viewBox="0 0 '+VW+' '+VH+'" class="rgs" role="img" aria-label="'+def[1]+' in the last '+n+' games">';
  svg+='<line class="rga" x1="'+L+'" x2="'+(VW-R)+'" y1="'+f(Y(avg))+'" y2="'+f(Y(avg))+'"/>';
  if(n>1)svg+='<polyline class="rgl" points="'+vals.map((v,i)=>f(X(i))+","+f(Y(v))).join(" ")+'"/>';
  vals.forEach((v,i)=>{svg+='<circle class="rgc" cx="'+f(X(i))+'" cy="'+f(Y(v))+'" r="3.5"/><text class="rgt2 v" x="'+f(X(i))+'" y="'+f(Y(v)-7)+'" text-anchor="middle">'+(+v.toFixed(1))+'</text><text class="rgt2" x="'+f(X(i))+'" y="'+(VH-8)+'" text-anchor="middle">'+esc(g[i][1]||g[i][0].replace("-","/"))+'</text>';});
  return svg+'</svg>';
}
function recentHTML(r){
  const g=isCur()&&LOG[r.id];
  if(!g||!g.length)return "";
  const def=RG.find(x=>x[0]===rgStat)||RG[0], vals=g.map(x=>x[def[2]]);
  const avg=r.n[def[3]]!=null?r.n[def[3]]:vals.reduce((a,b)=>a+b,0)/vals.length;
  const last=g.slice(-5).map(x=>x[def[2]]), l5=last.reduce((a,b)=>a+b,0)/last.length, diff=Math.round((l5-avg)*10)/10;
  let h='<div class="gh2">Recent games</div><div class="mini rgp">'+RG.map(x=>'<button class="pill'+(x[0]===rgStat?' on':'')+'" data-rg="'+x[0]+'">'+x[1]+'</button>').join("")+'</div>';
  h+=rgChart(g,def,avg);
  h+='<div class="cap" style="margin:2px 0 8px">Last '+last.length+' games: '+(+l5.toFixed(1))+' '+def[1]+' per game ('+(diff>0?"+":"")+diff+' vs the season average of '+(+avg.toFixed(1))+', the dashed line)</div>';
  const cols=[["PTS",5],["REB",6],["AST",7],["STL",8],["BLK",9],["TO",10]];
  if(def[0]==="min"||def[0]==="tpm")cols.push([def[1],def[2]]);   // the stat shown in the chart always gets a column
  h+='<div class="rgw"><table class="rgtb"><thead><tr><th>Game</th><th>Result</th>'+cols.map(c=>'<th'+(c[1]===def[2]?' class="sel"':'')+'>'+c[0]+'</th>').join("")+'</tr></thead><tbody>';
  g.slice().reverse().forEach(x=>{h+='<tr><td>'+x[0].replace("-","/")+' '+esc(x[1]||"")+'</td><td class="'+(x[2]==="W"?"w":x[2]==="L"?"l":"")+'">'+(x[2]?x[2]+" "+esc(x[3]):"–")+'</td>'+cols.map(c=>'<td'+(c[1]===def[2]?' class="sel"':'')+'>'+(x[c[1]]==null?"–":Math.round(x[c[1]]))+'</td>').join("")+'</tr>';});
  return h+'</tbody></table></div>';
}
function openPlayer(id){
  const r=pool().find(x=>x.id===id)||cur().find(x=>x.id===id)||dataset("a").find(x=>x.id===id);
  if(!r)return;
  const keep=($("ov").classList.contains("show")&&sheetId===id)?$("sheet").scrollTop:0;
  sheetId=id;
  let h='<button class="x" id="cl" aria-label="Close">×</button>';
  const od=overallDelta(r);
  const dl=(od===null||od===0)?"":' · <span class="mv '+(od>0?"up":"dn")+'" style="margin:0">'+(od>0?"▲ +":"▼ −")+Math.abs(od)+' vs '+agoText(BASE.days)+'</span>';
  const ij=isCur()?INJ[r.id]:null;
  h+='<div class="shh">'+av(r,72)+'<div><div class="shn">'+esc(r.name)+'</div><div class="shs">'+esc(tName(r))+(r.pos?" · "+esc(r.pos):"")+' · '+r.mpg+' MPG · '+r.gp+' GP</div>'+(dl?'<div class="shs">'+dl.slice(3)+'</div>':'')+'</div><div class="shov">'+r.overall+'<small>of 100</small></div></div>';
  if(ij&&ij.s)h+='<div class="inj">'+ib(r.id)+esc(ij.s+(ij.d?": "+ij.d:""))+'</div>';
  h+='<div class="abr"><button class="addbtn" data-st="'+r.id+'">'+(inTeam(r.id)?"★ On ":"☆ Add to ")+(TS.list.length>1?esc(teamName()):"my team")+'</button><button class="addbtn" data-cmpopen="'+r.id+'">⚖️ Compare players</button></div>';
  CATS.forEach(c=>{const sc=r.s[c[0]];
    h+='<div class="br"><span>'+c[3]+' '+c[1]+'</span><span class="bt"><i style="width:'+(sc*10)+'%;background:'+hue(sc)+'"></i></span><span class="bs">'+sc+'</span><span class="bv">'+r.v[c[0]]+'</span></div>';});
  h+=recentHTML(r);
  h+='<p class="note">'+(rel()?"Ranked only among "+posNames().toLowerCase()+($("qt").checked?" (qualified players).":"."):$("qt").checked?"Ranked among qualified players only.":"Ranked against all players.")+(wActive()?" Overall uses your custom setup.":"")+'</p>';
  $("sheet").innerHTML=h;$("ov").classList.add("show");$("sheet").scrollTop=keep;
}
const closeSheet=()=>$("ov").classList.remove("show");

/* ---------- swipe down on the player card to close it (phones) ---------- */
(function(){
  const box=$("sheet");
  let s=null;
  const back=()=>{box.style.transition="transform 200ms ease";box.style.transform="";};
  box.addEventListener("touchstart",e=>{
    s=null;
    if(e.touches.length>1||box.scrollTop>0){back();return;}   // only when the card is at its top
    const t=e.touches[0];
    s={x:t.clientX,y:t.clientY,drag:false,ly:t.clientY,lt:Date.now(),v:0};
  },{passive:true});
  box.addEventListener("touchmove",e=>{
    if(!s)return;
    const t=e.touches[0], dx=t.clientX-s.x, dy=t.clientY-s.y;
    if(!s.drag){
      if(dy<=0||Math.abs(dx)>dy){if(Math.abs(dx)>8||Math.abs(dy)>8)s=null;return;}
      if(e.cancelable)e.preventDefault();
      if(dy<8)return;
      s.drag=true;box.style.transition="none";
    }
    if(e.cancelable)e.preventDefault();
    const now=Date.now();s.v=(t.clientY-s.ly)/Math.max(1,now-s.lt);s.ly=t.clientY;s.lt=now;
    box.style.transform="translateY("+Math.max(0,dy)+"px)";
  },{passive:false});
  box.addEventListener("touchend",e=>{
    if(!s||!s.drag){s=null;return;}
    const dy=e.changedTouches[0].clientY-s.y;
    const close=dy>0&&(dy>110||(s.v>0.5&&Date.now()-s.lt<100));   // a long pull, or a quick flick
    s=null;
    if(!close){back();return;}
    box.style.transition="transform 180ms ease-in";box.style.transform="translateY(100vh)";
    setTimeout(()=>{closeSheet();box.style.cssText="";},180);
  },{passive:true});
  box.addEventListener("touchcancel",()=>{s=null;back();});
})();

/* ---------- custom panel: categories, weights, saved setups ---------- */
const BUILTIN=[["Equal (default)",{}],["Scoring",{ppg:10,rpg:4,apg:4,spg:3,bpg:3,fgp:7,ftp:6,tpp:7,dur:5,tov:3}],["Big man",{ppg:6,rpg:10,apg:2,spg:3,bpg:10,fgp:8,ftp:2,tpp:1,dur:5,tov:4}],["Guard",{ppg:7,rpg:2,apg:10,spg:9,bpg:1,fgp:4,ftp:6,tpp:9,dur:5,tov:6}],["Defense",{ppg:3,rpg:8,apg:4,spg:10,bpg:10,fgp:3,ftp:1,tpp:1,dur:5,tov:5}],["Punt FT%",{ftp:0}]];
const UPK="nba_upresets_v1";
function loadUP(){try{const a=JSON.parse(localStorage.getItem(UPK)||"[]");return Array.isArray(a)?a.filter(x=>x&&x.n&&Array.isArray(x.sel)&&x.w):[];}catch(e){return [];}}
let UP=loadUP(), catOpen=false;
function saveUP(){try{localStorage.setItem(UPK,JSON.stringify(UP));}catch(e){}}
const available=k=>ALL.some(r=>r.n[k]!=null);
function afterSetup(){
  applyCats();layoutTable();updateWbtn();
  if(!["name","team","pos","mpg","gp","overall"].includes(key)&&!CATS.some(c=>c[0]===key)){key="overall";dir=-1;}
  renderWeights();draw();
}
function setSetup(sel,w){
  SEL=STATS.map(s=>s[0]).filter(k=>sel.includes(k)).slice(0,10);
  if(SEL.length<3)SEL=DEFAULT_SEL.slice();
  W=Object.assign(defaultW(),w||{});
  saveSel();saveW();afterSetup();
}
function savePreset(){
  const name=$("pname").value.trim(), msg=$("pmsg");
  if(!name){msg.textContent="Type a name first.";return;}
  UP=UP.filter(x=>x.n.toLowerCase()!==name.toLowerCase());
  if(UP.length>=12){msg.textContent="You can keep up to 12 saved setups. Delete one first.";return;}
  const w={};CATS.forEach(c=>{w[c[0]]=W[c[0]];});
  UP.push({n:name,sel:SEL.slice(),w:w});saveUP();renderWeights();
  $("pmsg").textContent="Saved “"+name+"”. Tap it any time to use it again.";
}
function wNote(){$("wnote").textContent=wSum()===0?"All sliders are at 0, so equal weights are used.":wActive()?"Your custom setup is on.":"Default setup: the standard 10 stats, equal weights.";}
function updateWeightUI(){const p=wPct();CATS.forEach((c,i)=>{const v=$("wv"+c[0]),e=$("wp"+c[0]);if(v)v.textContent=W[c[0]];if(e)e.textContent="("+Math.round(p[i]*100)+"%)";});}
function updateWbtn(){$("wbtn").classList.toggle("on",wActive());$("wbtn").textContent=wActive()?"⚙️ Custom · on":"⚙️ Custom";}
let ptab="cat", ctab="avg";
const isTot=s=>s[7]==="Totals";
function renderWeights(){
  const box=$("wsheet"), keep=box.scrollTop;
  let h='<button class="x" id="wcl" aria-label="Close">×</button><div class="shn">⚙️ Custom categories and weights</div><p class="note" style="margin:4px 0 10px">Build your own overall rating in two steps: pick up to 10 stats, then decide how much each one counts. The overall stays out of 100.</p>';
  h+='<div class="gh2" style="margin-top:0">Presets <span class="note" style="font-weight:500">(set both your stats and your weights)</span></div><div class="pre">'+BUILTIN.map((x,i)=>'<button class="pill" data-pre="'+i+'">'+x[0]+'</button>').join("")+UP.map((u,i)=>'<span class="up"><button class="pill" data-up="'+i+'">'+esc(u.n)+'</button><button class="del" data-ud="'+i+'" aria-label="Delete '+esc(u.n)+'">×</button></span>').join("")+'</div>';
  h+='<div class="svr"><input id="pname" maxlength="30" placeholder="Name this setup to save it"><button class="addbtn" id="psave">Save</button></div><p class="note" id="pmsg" style="margin:4px 0 10px"></p>';
  h+='<div class="ptabs"><button class="ptab'+(ptab==="cat"?' on':'')+'" data-ptab="cat">Choose your categories<small>'+SEL.length+' of 10 chosen</small></button><button class="ptab'+(ptab==="w"?' on':'')+'" data-ptab="w">Determine your weighting<small>'+(wUneven()?'custom weights':'equal weights')+'</small></button></div>';
  if(ptab==="cat"){
    h+='<p class="note" id="cnote" style="margin:0 0 6px">Pick between 3 and 10 stats in total, from either list. Each one gets its own leaderboard and counts toward the overall rating.'+(SEL.length>=10?' You have 10 chosen. Untick one to pick another.':'')+'</p>';
    const nTot=STATS.filter(s=>isTot(s)&&SEL.includes(s[0])).length, nAvg=SEL.length-nTot;
    h+='<div class="stabs"><button class="stab'+(ctab==="avg"?' on':'')+'" data-stab="avg">Averages and percentages<small>'+nAvg+' chosen</small></button><button class="stab'+(ctab==="tot"?' on':'')+'" data-stab="tot">Season totals<small>'+nTot+' chosen</small></button></div>';
    const list=STATS.filter(s=>ctab==="tot"?isTot(s):!isTot(s));
    [...new Set(list.map(s=>s[7]))].forEach(g=>{
      h+='<div class="cgp">'+(g==="Totals"?'':'<b>'+g+'</b>')+list.filter(s=>s[7]===g).map(s=>{const on=SEL.includes(s[0]),av=available(s[0]),full=!on&&SEL.length>=10;return '<label class="ck'+(full?' off':'')+'"><input type="checkbox" data-ck="'+s[0]+'"'+(on?' checked':'')+((av&&!full)||on?'':' disabled')+'><span>'+s[3]+' '+s[1]+'</span><small>'+esc(s[4])+(av?'':' (not available yet)')+'</small></label>';}).join("")+'</div>';
    });
    h+='<div class="abr" style="margin-top:12px"><button class="addbtn" id="catreset">Back to the default 10</button><button class="addbtn" id="wdone">Done</button></div>';
  }else{
    h+='<div class="gh2">Weights</div><p class="note" style="margin:0 0 4px">0 = ignore it, 10 = most important.</p>';
    const ticks='<div class="tk">'+[0,1,2,3,4,5,6,7,8,9,10].map(n=>'<span><i></i>'+n+'</span>').join("")+'</div>';
    CATS.forEach(c=>{const k=c[0];h+='<div class="wr"><div class="wl">'+c[3]+' '+c[1]+'</div><button class="mm mn" data-wm="'+k+':0" aria-label="Set '+esc(c[4])+' to the minimum">min</button><div class="sl"><input type="range" min="0" max="10" step="1" value="'+W[k]+'" data-wkey="'+k+'" aria-label="'+esc(c[4])+' importance">'+ticks+'</div><button class="mm mx" data-wm="'+k+':10" aria-label="Set '+esc(c[4])+' to the maximum">max</button><div class="wvb"><span class="wv" id="wv'+k+'"></span><span class="wp" id="wp'+k+'"></span></div></div>';});
    h+='<p class="note" id="wnote"></p><div class="abr"><button class="addbtn" id="wreset">Reset weights to equal</button><button class="addbtn" id="wdone">Done</button></div>';
  }
  box.innerHTML=h;
  if(ptab==="w"){updateWeightUI();wNote();}
  box.scrollTop=keep;
}
const openWeights=()=>{renderWeights();$("wov").classList.add("show");};
const closeWeights=()=>$("wov").classList.remove("show");
let _raf=0;
const redraw=()=>{if(_raf)return;_raf=requestAnimationFrame(()=>{_raf=0;draw();});};

/* ---------- swipe between the tabs: the pages follow your finger (phones) ---------- */
function renderView(v){if(v==="L")renderLeaders();else if(v==="M")renderTeam();else if(v==="R")renderResearch();else renderTable();}
(function(){
  const order=["L","M","R","T"], pid=PID;
  const stage=document.querySelector(".main");
  let g=null, animating=false, raf=0, pend=0;
  const W=()=>stage.clientWidth||window.innerWidth;
  const tx=x=>"translate3d("+x+"px,0,0)";
  function canScroll(el,dx){   // can something under the finger still scroll sideways this way?
    const hw=el.closest&&el.closest(".hwrap");
    if(hw&&hw.nextElementSibling)el=hw.nextElementSibling;
    for(;el&&el!==document.body;el=el.parentElement){
      const o=getComputedStyle(el).overflowX;
      if((o==="auto"||o==="scroll")&&el.scrollWidth>el.clientWidth+1){
        if(dx>0&&el.scrollLeft>0)return true;
        if(dx<0&&el.scrollLeft+el.clientWidth<el.scrollWidth-1)return true;
      }
    }
    return false;
  }
  function prepare(dir){   // show the neighbouring page (already drawn) and park it just off-screen
    const j=order.indexOf(view)+dir;
    if(j<0||j>=order.length)return null;
    const nv=order[j];
    if(warmed[nv]!==ver){renderView(nv);warmed[nv]=ver;}
    const el=$(pid[nv]), r=$(pid[view]).getBoundingClientRect(), sr=stage.getBoundingClientRect();
    el.classList.remove("hide","park");
    el.style.cssText="position:absolute;left:"+Math.round(r.left-sr.left)+"px;width:"+Math.round(r.width)+"px;top:"+g.top+"px;transition:none;will-change:transform;transform:"+tx(dir*W());
    return {v:nv,el:el};
  }
  function apply(dx){
    $(pid[view]).style.transform=tx(dx);
    if(g&&g.nb)g.nb.el.style.transform=tx(dx+g.dir*W());
  }
  function finish(st,commit){
    cancelAnimationFrame(raf);raf=0;g=null;animating=true;
    const cEl=$(pid[view]), w=W(), ease="transform 280ms cubic-bezier(.25,.8,.25,1)";
    cEl.style.transition=ease;if(st.nb)st.nb.el.style.transition=ease;
    if(commit&&st.nb){cEl.style.transform=tx(-st.dir*w);st.nb.el.style.transform=tx(0);}
    else{cEl.style.transform=tx(0);if(st.nb)st.nb.el.style.transform=tx(st.dir*w);}
    setTimeout(()=>{
      stage.style.overflowX="";cEl.style.cssText="";
      if(st.nb){
        st.nb.el.style.cssText="";
        if(commit){setView(st.nb.v,true);scheduleWarm();if(window.scrollY-stage.offsetTop>12)window.scrollTo(0,stage.offsetTop+12);}
        else st.nb.el.classList.add("park");
      }
      animating=false;
    },300);
  }
  document.addEventListener("touchstart",e=>{
    if(animating||e.touches.length>1){g=null;return;}
    const t=e.touches[0];
    g={sx:t.clientX,sy:t.clientY,el:e.target,mode:null,dir:0,nb:null,lx:t.clientX,lt:Date.now(),v:0,top:12};
  },{passive:true});
  document.addEventListener("touchmove",e=>{
    if(!g)return;
    const t=e.touches[0], dx=t.clientX-g.sx, dy=t.clientY-g.sy;
    if(g.mode===null){
      if(Math.abs(dx)<10&&Math.abs(dy)<10)return;
      if(Math.abs(dy)>Math.abs(dx)*0.8||g.sx<24||g.sx>window.innerWidth-24||document.querySelector(".ov.show")||(g.el.closest&&g.el.closest("input,select,textarea,details"))||canScroll(g.el,dx)){g.mode="no";return;}
      g.mode="drag";g.top=Math.max(12,window.scrollY-stage.offsetTop);stage.style.overflowX="clip";
      $(pid[view]).style.willChange="transform";
    }
    if(g.mode!=="drag")return;
    if(e.cancelable)e.preventDefault();
    const dir=dx<0?1:-1;
    if(dir!==g.dir){
      if(g.nb){g.nb.el.classList.add("park");g.nb.el.style.cssText="";}
      g.dir=dir;g.nb=prepare(dir);
    }
    const now=Date.now();g.v=(t.clientX-g.lx)/Math.max(1,now-g.lt);g.lx=t.clientX;g.lt=now;
    pend=g.nb?dx:dx*0.3;
    if(!raf)raf=requestAnimationFrame(()=>{raf=0;apply(pend);});
  },{passive:false});
  document.addEventListener("touchend",e=>{
    if(!g)return;
    const st=g;
    if(st.mode!=="drag"){g=null;return;}
    const dx=e.changedTouches[0].clientX-st.sx;
    const flick=Math.abs(st.v)>0.5&&Math.sign(st.v)===Math.sign(dx);
    finish(st,!!st.nb&&(Math.abs(dx)>W()*0.33||flick));
  },{passive:true});
  document.addEventListener("touchcancel",()=>{if(g&&g.mode==="drag")finish(g,false);else g=null;});
})();

/* ---------- wiring ---------- */
const HOLD={L:"Search a player or team",M:"Search to add players (name or team)",R:"Search a player or team",T:"Filter by player or team"};
function setView(v,skip){
  view=v;
  Object.keys(PID).forEach(k=>{const el=$(PID[k]);el.classList.toggle("hide",k!==v);el.classList.remove("park");});
  document.querySelector(".main").classList.toggle("wide",v==="T"||v==="M");
  document.querySelector(".main").classList.toggle("mid",v==="M");
  $("tabL").classList.toggle("on",v==="L");$("tabM").classList.toggle("on",v==="M");$("tabR").classList.toggle("on",v==="R");$("tabT").classList.toggle("on",v==="T");
  $("q").placeholder=HOLD[v];
  if(skip)chrome();else draw();
}
function chrome(){
  $("qclr").style.display=$("q").value?"":"none";
  $("cnt").textContent="("+cur().length+")";
  $("prkwrap").style.display=posSel().length?"":"none";
}
/* the page next to the one you're on is drawn in advance, so swiping to it is smooth */
let ver=0, warmed={}, _warm=0;
function draw(){
  ver++;chrome();
  renderView(view);warmed[view]=ver;
  scheduleWarm();
}
function scheduleWarm(){
  clearTimeout(_warm);
  _warm=setTimeout(()=>{
    const idle=window.requestIdleCallback||(f=>setTimeout(f,60)), order=["L","M","R","T"], i=order.indexOf(view);
    idle(()=>{[order[i-1],order[i+1]].filter(Boolean).forEach(v=>{
      if(warmed[v]!==ver){renderView(v);warmed[v]=ver;}
      const el=$(PID[v]);el.classList.remove("hide");el.classList.add("park");   // laid out in advance, just out of sight
    });});
  },350);
}
document.addEventListener("click",e=>{
  if(e.target.id==="qclr"){$("q").value="";draw();return;}
  const ts=e.target.closest("[data-tsort]");
  if(ts){const k=ts.dataset.tsort;if(k===tkey)tdir=-tdir;else{tkey=k;tdir=(k==="name"||k==="team")?1:-1;}renderTeam();return;}
  const ilbtn=e.target.closest("[data-il]");
  if(ilbtn){const id=ilbtn.dataset.il;if(IL.has(id))IL.delete(id);else if(team.includes(id))IL.add(id);saveIL();renderTeam();return;}
  const cc=e.target.closest("[data-clr]");
  if(cc){const f=$(cc.dataset.clr);if(f){f.value="";if(cc.dataset.clr==="tq")takenSearch("");else cmpSearch("");}return;}
  const tkb=e.target.closest("[data-tk]");
  if(tkb){const id=tkb.dataset.tk;if(TAKEN.has(id))TAKEN.delete(id);else TAKEN.add(id);saveTaken();renderResearch();return;}
  const smb=e.target.closest("[data-sm]");
  if(smb){SO.min=+smb.dataset.sm;saveSO();renderResearch();return;}
  if(e.target.id==="tclear"){TAKEN.clear();saveTaken();renderResearch();return;}
  if(e.target.closest("[data-sall]")){streamAll=!streamAll;renderResearch();return;}
  if(e.target.closest("#wbtn")){openWeights();return;}
  const rgb=e.target.closest("[data-rg]");
  if(rgb){rgStat=rgb.dataset.rg;if(sheetId)openPlayer(sheetId);return;}
  const stb=e.target.closest("[data-stab]");
  if(stb){ctab=stb.dataset.stab;renderWeights();return;}
  const pt=e.target.closest("[data-ptab]");
  if(pt){ptab=pt.dataset.ptab;renderWeights();$("wsheet").scrollTop=0;return;}
  const wm=e.target.closest("[data-wm]");
  if(wm){const a=wm.dataset.wm.split(":"),r=document.querySelector('[data-wkey="'+a[0]+'"]');W[a[0]]=+a[1];if(r)r.value=a[1];saveW();updateWeightUI();wNote();updateWbtn();redraw();return;}
  const pr=e.target.closest("[data-pre]");
  if(pr){setSetup(DEFAULT_SEL,BUILTIN[+pr.dataset.pre][1]);return;}
  const upb=e.target.closest("[data-up]");
  if(upb){const u=UP[+upb.dataset.up];if(u)setSetup(u.sel,u.w);return;}
  const udb=e.target.closest("[data-ud]");
  if(udb){UP.splice(+udb.dataset.ud,1);saveUP();renderWeights();return;}
  if(e.target.id==="psave"){savePreset();return;}
  if(e.target.id==="catreset"){setSetup(DEFAULT_SEL,W);return;}
  if(e.target.id==="wreset"){W=defaultW();saveW();afterSetup();return;}
  if(e.target.id==="wov"||e.target.id==="wcl"||e.target.id==="wdone"){closeWeights();return;}
  const rv=e.target.closest("[data-rsv]");
  if(rv){rsv=rv.dataset.rsv;renderResearch();return;}
  const tm=e.target.closest("[data-tm]");
  if(tm){teamAction(tm.dataset.tm);return;}
  const tmb=e.target.closest("[data-team]");
  if(tmb){$("q").value=tmb.dataset.team;setView("L");window.scrollTo(0,0);return;}
  if(e.target.closest("[data-tall]")){teamsAll=!teamsAll;draw();return;}
  if(e.target.id==="wov"||e.target.id==="wcl"||e.target.id==="wdone"){closeWeights();return;}
  const rmv=e.target.closest("[data-rm]");
  if(rmv){cmpIds=cmpIds.filter(x=>x!==rmv.dataset.rm);renderResearch();return;}
  const ca=e.target.closest("[data-cmp]");
  if(ca){addCmp(ca.dataset.cmp);if($("cq"))$("cq").value="";renderResearch();return;}
  const co=e.target.closest("[data-cmpopen]");
  if(co){addCmp(co.dataset.cmpopen);if(rsv!=="all")rsv="ccard";closeSheet();$("q").value="";setView("R");window.scrollTo(0,0);return;}
  const tb=e.target.closest("[data-tr]");
  if(tb){trend=tb.dataset.tr;try{localStorage.setItem("nba_trend_v1",trend);}catch(x){}pickBase();updateNote();draw();return;}
  const wb=e.target.closest("[data-wk]");
  if(wb){wk=+wb.dataset.wk;renderResearch();return;}
  const st=e.target.closest("[data-st]");
  if(st){
    const id=st.dataset.st,fromSheet=st.classList.contains("addbtn");
    toggleTeam(id);draw();
    if(fromSheet)openPlayer(id);
    return;
  }
  const cf=e.target.closest(".cf");
  if(cf){key=cf.dataset.k;dir=-1;setView("T");window.scrollTo(0,0);return;}
  if(e.target.id==="ov"||e.target.id==="cl"){closeSheet();return;}
  if(e.target.closest("th"))return;
  const el=e.target.closest("[data-id]");
  if(el)openPlayer(el.dataset.id);
});
document.addEventListener("keydown",e=>{if(e.key==="Escape"){closeSheet();closeWeights();}});
document.addEventListener("input",e=>{
  const k=e.target.dataset&&e.target.dataset.wkey;
  if(k===undefined)return;
  W[k]=+e.target.value;saveW();updateWeightUI();wNote();updateWbtn();redraw();
});
document.addEventListener("input",e=>{if(e.target.id==="tq")takenSearch(e.target.value);});
document.addEventListener("change",e=>{
  if(e.target.id==="stm"){teamAction(e.target.value);return;}
  const so=e.target.dataset&&e.target.dataset.so;
  if(so){SO[so]=e.target.checked;saveSO();renderResearch();return;}
  const ck=e.target.dataset&&e.target.dataset.ck;
  if(ck===undefined)return;
  if(e.target.checked&&SEL.length>=10){e.target.checked=false;return;}
  const next=e.target.checked?SEL.concat(ck):SEL.filter(k=>k!==ck);
  if(next.length<3){e.target.checked=true;const n=$("cnote");if(n)n.textContent="Keep at least 3 stats selected.";return;}
  SEL=STATS.map(s=>s[0]).filter(k=>next.includes(k));saveSel();afterSetup();
});
document.addEventListener("toggle",e=>{if(e.target.id==="catd")catOpen=e.target.open;},true);
layoutTable();wireTableScroll();
let _lw=window.innerWidth;
window.addEventListener("resize",()=>{if(window.innerWidth!==_lw){_lw=window.innerWidth;layoutTable();draw();}});
$("q").oninput=draw;$("qt").onchange=draw;
restorePos();document.querySelectorAll(".pos input,#prk").forEach(i=>{i.onchange=()=>{savePos();draw();};});
$("tabL").onclick=()=>setView("L");$("tabM").onclick=()=>setView("M");$("tabR").onclick=()=>setView("R");$("tabT").onclick=()=>setView("T");
document.addEventListener("input",e=>{if(e.target.id==="cq")cmpSearch(e.target.value);});
$("rules").textContent="__RULES__";
const SUBCUR=$("sub").textContent;
function checkStale(){
  const el=$("stale"), age=(Date.now()-Date.parse(UPDATED_AT))/36e5;
  if(season==="cur"&&isFinite(age)&&age>30){
    el.textContent="⚠️ These numbers may be out of date. They were last updated "+new Date(UPDATED_AT).toLocaleString("en-US",{timeZone:"America/Toronto",month:"short",day:"numeric",hour:"numeric",minute:"2-digit"})+" ET, so a nightly update may have failed.";
    el.classList.remove("hide");
  }else el.classList.add("hide");
}
document.addEventListener("visibilitychange",()=>{if(!document.hidden)checkStale();});
function updateNote(){
  $("mvnote").textContent=!isCur()?"Showing final "+DATA.prev.label+" stats, rated the same way. Rank-change arrows, injuries, the schedule and hot/cold are current-season only.":BASE?"Arrows show rank change vs "+agoText(BASE.days)+" ("+BASE.date+"). Badges show the ESPN injury report.":"Rank-change arrows appear once the app has saved a day or two of history. Badges show the ESPN injury report.";
}
function setSeason(k){
  season=k;ALL=DATA[k].all;QUAL=DATA[k].q;
  $("sub").textContent=k==="cur"?SUBCUR:"Season "+DATA.prev.label+" · final stats";
  updateNote();checkStale();draw();
}
if(DATA.prev){
  $("ssel").innerHTML='<option value="cur">'+DATA.cur.label+' season (current)</option><option value="prev">'+DATA.prev.label+' season (last year)</option>';
  $("sselwrap").style.display="";
  $("ssel").onchange=()=>setSeason($("ssel").value);
}
updateNote();
updateWbtn();
checkStale();
draw();
</script></body></html>"""


def _slim(rows):
    """The page works out scores itself, so it only needs the raw numbers."""
    return [{k: v for k, v in r.items() if k not in ("s", "v", "overall")} for r in rows]


def stats_for_page(*row_sets):
    """The default stats, plus any extra stat that actually has numbers in the data."""
    have = {k for rows in row_sets for r in rows for k, v in r["n"].items() if v is not None}
    out = []
    for key, label, _col, lower, kind in CATEGORIES:
        emoji, title = CATEGORY_INFO[key]
        out.append([key, label, lower, emoji, title, kind, 1, STAT_GROUP[key]])
    for key, label, _col, lower, kind, emoji, title, group in EXTRA_STATS:
        if key in have:
            out.append([key, label, lower, emoji, title, kind, 0, group])
    return out


def write_html(rows_all, rows_q, path="index.html", extras=None, prev=None):
    ex = {"inj": {}, "sched": [], "form": {}, "base": None, "log": {}, **(extras or {})}
    now = datetime.now(ZoneInfo("America/Toronto"))
    data = {"cur": {"label": SEASON, "all": _slim(rows_all), "q": _slim(rows_q)}, "prev": None}
    if prev:
        data["prev"] = {"label": prev["label"], "all": _slim(prev["all"]), "q": _slim(prev["q"])}
    cats = stats_for_page(rows_all, prev["all"] if prev else [])
    a = MIN_ATTEMPTS_PER_GAME
    rules = (f"Qualified = at least {MIN_GP_PCT:.0%} of team games and {MIN_MPG:g} MPG. "
             f"Shooting % needs {a['FG_PCT']:g} FGA, {a['FT_PCT']:g} FTA, "
             f"{a['FG3_PCT']:g} 3PA per game.")
    html = (HTML.replace("__SEASON__", SEASON)
                .replace("__STATS__", json.dumps(cats))
                .replace("__RULES__", rules)
                .replace("__TEAMS__", json.dumps(TEAM_LOOKUP))
                .replace("__INJ__", json.dumps(ex["inj"]))
                .replace("__SCHED__", json.dumps(ex["sched"]))
                .replace("__FORM__", json.dumps(ex["form"]))
                .replace("__BASE__", json.dumps(ex["base"]))
                .replace("__UPDATED__", now.strftime("%b %d, %I:%M %p ET"))
                .replace("__UPDATED_ISO__", now.isoformat())
                .replace("__LOG__", json.dumps(ex["log"], separators=(",", ":")))
                .replace("__DATA__", json.dumps(data)))
    Path(path).write_text(html, encoding="utf-8")
    print(f"Wrote {path} ({len(rows_all)} players, {len(rows_q)} qualified)")


if __name__ == "__main__":
    try:
        players_df, teams_df = fetch()
    except Exception as e:  # NBA.com often blocks cloud IPs; ESPN feed can change
        sys.exit(f"Could not get the stats: {e}")
    today = datetime.now(ZoneInfo("America/Toronto")).date()
    cache, games = {}, None
    try:
        games = update_games(today, cache)
        players_df = attach_double_doubles(players_df, load_json_file(TALLY_FILE, {}).get("t", {}))
    except Exception as e:
        print("Warning: could not build double-double totals:", e)
    rows_all = compute_ratings(players_df, teams_df)
    rows_q = compute_ratings(players_df, teams_df, qualified_only=True)
    counts = {}
    for r in rows_all:
        counts[r["g"] or "none"] = counts.get(r["g"] or "none", 0) + 1
    print("Positions found:", counts)
    prev = None
    try:
        prev = build_previous_season()
        if prev:
            print(f"Last season ({prev['label']}): {len(prev['all'])} players rated")
    except Exception as e:
        print("Warning: could not load last season (the season menu will be hidden):", e)
    write_html(rows_all, rows_q, extras=build_extras(rows_all, rows_q, today, cache, games), prev=prev)
