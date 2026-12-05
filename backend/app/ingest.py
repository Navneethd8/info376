import argparse
import hashlib
import json
import pickle
import re
from collections import defaultdict

import httpx
import polars as pl

from app.config import (
    BM25_PATH,
    CHROMA_DIR,
    COLLECTION_NAME,
    CORPUS_PATH,
    CORPUS_POSITIONS,
    DATA_DIR,
    DEFAULT_HISTORY,
    DEFAULT_SEASON,
    EMBED_MODEL_NAME,
    IDP_POSITIONS,
    INDEX_META_PATH,
    REPORTS_DIR,
    SKILL_POSITIONS,
)
from app.embeddings import embed_texts
from app.retrieve import tokenize

ESPN_NEWS_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/news"
POSITION_NAMES = {
    "QB": "quarterback",
    "RB": "running back",
    "WR": "wide receiver",
    "TE": "tight end",
    "K": "kicker",
    "P": "punter",
    "DE": "defensive end",
    "DT": "defensive tackle",
    "NT": "nose tackle",
    "DL": "defensive lineman",
    "LB": "linebacker",
    "ILB": "inside linebacker",
    "OLB": "outside linebacker",
    "MLB": "middle linebacker",
    "CB": "cornerback",
    "DB": "defensive back",
    "S": "safety",
    "SS": "strong safety",
    "FS": "free safety",
    "DST": "team defense",
}
POSITION_ALIASES = {"SAF": "S"}


def _frame(df) -> pl.DataFrame:
    if isinstance(df, pl.DataFrame):
        return df
    if hasattr(df, "to_dict"):
        return pl.from_pandas(df)
    raise TypeError(f"Expected a Polars frame from nflreadpy, got {type(df)}")


def _load_player_stats(season: int) -> pl.DataFrame:
    import inspect

    import nflreadpy as nfl

    fn = nfl.load_player_stats
    params = inspect.signature(fn).parameters
    kwargs: dict = {}
    if "seasons" in params:
        kwargs["seasons"] = [season]
    if "summary_level" in params:
        kwargs["summary_level"] = "week"
    if "stat_type" in params:
        kwargs["stat_type"] = "offense"
    try:
        return _frame(fn(**kwargs) if kwargs else fn([season]))
    except TypeError:
        kwargs.pop("summary_level", None)
        kwargs.pop("stat_type", None)
        return _frame(fn(**kwargs) if kwargs else fn([season]))


def _load_injuries(season: int) -> pl.DataFrame | None:
    import inspect

    import nflreadpy as nfl

    if not hasattr(nfl, "load_injuries"):
        print("nflreadpy has no load_injuries; continuing without injury lines.")
        return None
    fn = nfl.load_injuries
    params = inspect.signature(fn).parameters
    kwargs = {"seasons": [season]} if "seasons" in params else {}
    try:
        return _frame(fn(**kwargs) if kwargs else fn([season]))
    except Exception as exc:
        print(f"Injury download failed ({exc}). Continuing without injury lines.")
        return None


# Draft picks use Pro Football Reference team codes; stats use nflverse codes.
_PFR_TEAMS = {
    "GNB": "GB", "KAN": "KC", "NWE": "NE", "NOR": "NO", "SFO": "SF",
    "TAM": "TB", "LVR": "LV", "OAK": "LV", "RAI": "LV", "LAR": "LA", "RAM": "LA",
    "SDG": "LAC", "STL": "LA",
}


def _load_draft_map() -> dict[str, dict]:
    """Draft year, round, pick, and team keyed by nflverse player id."""
    import nflreadpy as nfl

    try:
        frame = _frame(nfl.load_draft_picks())
    except Exception as exc:
        print(f"Draft pick download failed ({exc}). Continuing without draft lines.")
        return {}
    found: dict[str, dict] = {}
    for row in frame.iter_rows(named=True):
        player_id = _clean(row.get("gsis_id"))
        if not player_id:
            continue
        found[player_id] = {
            "draft_season": int(_num(row.get("season"))),
            "draft_round": int(_num(row.get("round"))),
            "draft_pick": int(_num(row.get("pick"))),
            "draft_team": _PFR_TEAMS.get(_clean(row.get("team")).upper(), _clean(row.get("team")).upper()),
        }
    return found


def _draft_line(draft: dict | None, season: int) -> str:
    if not draft:
        return "Draft: undrafted or not listed."
    year = draft["draft_season"]
    text = (
        f"Draft: {year} round {draft['draft_round']}, pick {draft['draft_pick']}"
        f" by {draft['draft_team']}."
    )
    if year == season:
        return f"{text} Rookie season, first-year player."
    if year < season:
        return f"{text} Year {season - year + 1} in the NFL."
    return text


def _col(df: pl.DataFrame, *names: str) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def _num(value) -> float:
    if value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if number != number:
        return 0.0
    return number


def _clean(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "null"}:
        return ""
    return text


def _fmt(value: float) -> str:
    if abs(value - round(value)) < 0.05:
        return str(int(round(value)))
    return f"{value:.1f}"


def _optional_num(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _normalize_position(position: str) -> str:
    text = _clean(position).upper()
    return POSITION_ALIASES.get(text, text)


def _kicker_points(row: dict) -> float:
    made = (
        _num(row.get("fg_made_0_19"))
        + _num(row.get("fg_made_20_29"))
        + _num(row.get("fg_made_30_39"))
        + _num(row.get("fg_made_40_49"))
        + _num(row.get("fg_made_50_59"))
        + _num(row.get("fg_made_60_"))
    )
    distance_score = (
        _num(row.get("fg_made_0_19")) * 3
        + _num(row.get("fg_made_20_29")) * 3
        + _num(row.get("fg_made_30_39")) * 3
        + _num(row.get("fg_made_40_49")) * 4
        + _num(row.get("fg_made_50_59")) * 5
        + _num(row.get("fg_made_60_")) * 5
    )
    if made <= 0 and _num(row.get("fg_made")) > 0:
        distance_score = _num(row.get("fg_made")) * 3
    return distance_score + _num(row.get("pat_made"))


def _idp_points(row: dict) -> float:
    return (
        _num(row.get("def_tackles_solo"))
        + _num(row.get("def_tackle_assists")) * 0.5
        + _num(row.get("def_tackles_for_loss"))
        + _num(row.get("def_sacks")) * 2
        + _num(row.get("def_interceptions")) * 2
        + _num(row.get("def_pass_defended"))
        + _num(row.get("def_fumbles_forced"))
        + _num(row.get("def_fumbles"))
        + _num(row.get("def_tds")) * 6
        + _num(row.get("def_safeties")) * 2
    )


def _dst_points(row: dict) -> float:
    return (
        _num(row.get("def_sacks"))
        + _num(row.get("def_interceptions")) * 2
        + _num(row.get("def_fumbles")) * 2
        + _num(row.get("def_tds")) * 6
        + _num(row.get("def_safeties")) * 2
        + _num(row.get("def_punt_blocks")) * 2
        + _num(row.get("def_fg_blocks")) * 2
        + _num(row.get("def_pat_blocks")) * 2
    )


def _ppr(row: dict) -> float:
    position = _normalize_position(str(row.get("position") or ""))
    if position in SKILL_POSITIONS:
        listed = _optional_num(row.get("fantasy_points_ppr"))
        if listed is not None:
            return listed
        return (
            _num(row.get("passing_yards")) / 25
            + _num(row.get("passing_tds")) * 4
            - _num(row.get("interceptions")) * 2
            + _num(row.get("rushing_yards")) / 10
            + _num(row.get("rushing_tds")) * 6
            + _num(row.get("receptions"))
            + _num(row.get("receiving_yards")) / 10
            + _num(row.get("receiving_tds")) * 6
        )
    if position == "K":
        return _kicker_points(row)
    if position == "P":
        # nflverse does not expose standard punter fantasy stats; keep a participation mark.
        return 1.0
    if position == "DST":
        return _dst_points(row)
    if position in IDP_POSITIONS or position in POSITION_ALIASES:
        return _idp_points(row)
    listed = _optional_num(row.get("fantasy_points_ppr"))
    return listed if listed is not None else 0.0


def _stats_blob(row: dict) -> dict:
    return {
        "completions": _num(row.get("completions")),
        "attempts": _num(row.get("attempts")),
        "passing_yards": _num(row.get("passing_yards")),
        "passing_tds": _num(row.get("passing_tds")),
        "interceptions": _num(row.get("interceptions")),
        "carries": _num(row.get("carries")),
        "rushing_yards": _num(row.get("rushing_yards")),
        "rushing_tds": _num(row.get("rushing_tds")),
        "targets": _num(row.get("targets")),
        "receptions": _num(row.get("receptions")),
        "receiving_yards": _num(row.get("receiving_yards")),
        "receiving_tds": _num(row.get("receiving_tds")),
        "fg_made": _num(row.get("fg_made")),
        "fg_att": _num(row.get("fg_att")),
        "pat_made": _num(row.get("pat_made")),
        "def_tackles_solo": _num(row.get("def_tackles_solo")),
        "def_tackle_assists": _num(row.get("def_tackle_assists")),
        "def_tackles_for_loss": _num(row.get("def_tackles_for_loss")),
        "def_sacks": _num(row.get("def_sacks")),
        "def_interceptions": _num(row.get("def_interceptions")),
        "def_pass_defended": _num(row.get("def_pass_defended")),
        "def_fumbles_forced": _num(row.get("def_fumbles_forced")),
        "def_fumbles": _num(row.get("def_fumbles")),
        "def_tds": _num(row.get("def_tds")),
        "def_safeties": _num(row.get("def_safeties")),
        "ppr": row["_ppr"] if "_ppr" in row else _ppr(row),
    }


def _count(value: float, singular: str, plural: str | None = None) -> str:
    word = singular if abs(value - 1) < 0.05 else (plural or f"{singular}s")
    return f"{_fmt(value)} {word}"


def _stat_lines(row: dict) -> list[str]:
    lines = []
    position = _normalize_position(str(row.get("position") or ""))
    attempts = _num(row.get("attempts"))
    carries = _num(row.get("carries"))
    targets = _num(row.get("targets"))
    if attempts > 0 or position == "QB":
        lines.append(
            "Passing: "
            f"{_fmt(_num(row.get('completions')))} of {_fmt(attempts)} "
            f"for {_count(_num(row.get('passing_yards')), 'yard')}, "
            f"{_count(_num(row.get('passing_tds')), 'touchdown')}, "
            f"{_count(_num(row.get('interceptions')), 'interception')}."
        )
    if carries > 0 or position == "RB":
        lines.append(
            "Rushing: "
            f"{_count(carries, 'carry', 'carries')}, {_count(_num(row.get('rushing_yards')), 'yard')}, "
            f"{_count(_num(row.get('rushing_tds')), 'touchdown')}."
        )
    if targets > 0 or position in {"WR", "TE"}:
        share = row.get("target_share")
        share_text = ""
        if share is not None and _num(share) > 0:
            percent = _num(share) * 100 if _num(share) <= 1.5 else _num(share)
            share_text = f" Target share {_fmt(percent)}%."
        lines.append(
            "Receiving: "
            f"{_count(targets, 'target')}, {_count(_num(row.get('receptions')), 'reception')}, "
            f"{_count(_num(row.get('receiving_yards')), 'yard')}, "
            f"{_count(_num(row.get('receiving_tds')), 'touchdown')}.{share_text}"
        )
    if position == "K" or _num(row.get("fg_att")) > 0 or _num(row.get("pat_made")) > 0:
        lines.append(
            "Kicking: "
            f"{_fmt(_num(row.get('fg_made')))} of {_fmt(_num(row.get('fg_att')))} field goals, "
            f"{_count(_num(row.get('pat_made')), 'extra point')}."
        )
    if position == "P":
        lines.append("Punting: active for this week (participation mark for ranking).")
    if position in IDP_POSITIONS or position == "DST" or _num(row.get("def_tackles_solo")) > 0 or _num(row.get("def_sacks")) > 0:
        lines.append(
            "Defense: "
            f"{_count(_num(row.get('def_tackles_solo')), 'solo tackle')}, "
            f"{_count(_num(row.get('def_tackle_assists')), 'assisted tackle')}, "
            f"{_count(_num(row.get('def_sacks')), 'sack')}, "
            f"{_count(_num(row.get('def_interceptions')), 'interception')}, "
            f"{_count(_num(row.get('def_pass_defended')), 'pass defended')}."
        )
    return lines


def _blank_meta() -> dict:
    return {
        "player_id": "",
        "player_name": "",
        "position": "",
        "team": "",
        "week": -1,
        "season": 0,
        "doc_type": "",
    }


def _doc(doc_id: str, text: str, **meta) -> dict:
    row = _blank_meta()
    row.update(meta)
    row["id"] = doc_id
    row["text"] = text.strip()
    row["position"] = _clean(row["position"]).upper()
    row["team"] = _clean(row["team"]).upper()
    row["player_id"] = _clean(row["player_id"])
    row["player_name"] = _clean(row["player_name"])
    row["week"] = int(row["week"])
    row["season"] = int(row["season"])
    return row


def _injury_phrase(row: dict) -> str:
    status = _clean(row.get("report_status"))
    injury = _clean(row.get("report_primary_injury"))
    practice = _clean(row.get("practice_status"))
    if status and injury:
        text = f"{status}, {injury}"
    else:
        text = status or injury
    if practice and practice.lower() not in text.lower():
        text = f"{text}. Practice: {practice}" if text else f"Practice: {practice}"
    return text


def _injury_map(frame: pl.DataFrame | None) -> dict[tuple[str, int], str]:
    if frame is None or frame.is_empty():
        return {}
    id_col = _col(frame, "gsis_id", "player_id")
    week_col = _col(frame, "week")
    if not id_col or not week_col:
        return {}
    date_col = _col(frame, "date_modified")
    rows = frame.iter_rows(named=True)
    ordered = list(rows)
    if date_col:
        ordered.sort(key=lambda row: _clean(row.get(date_col)))
    found: dict[tuple[str, int], str] = {}
    for row in ordered:
        player_id = _clean(row.get(id_col))
        if not player_id:
            continue
        phrase = _injury_phrase(row)
        if phrase:
            found[(player_id, int(_num(row.get(week_col))))] = phrase
    return found


def _prepare_stats(season: int) -> list[dict]:
    stats = _load_player_stats(season)
    position_col = _col(stats, "position")
    if not position_col:
        raise RuntimeError("Player stats are missing a position column.")
    stats = stats.filter(pl.col(position_col).is_in(list(CORPUS_POSITIONS)))
    season_type_col = _col(stats, "season_type", "game_type")
    if season_type_col:
        stats = stats.filter(pl.col(season_type_col) == "REG")
    if stats.is_empty():
        raise RuntimeError(
            f"No regular-season fantasy-position stats for {season}. "
            "Try another year, for example SEASON=2024 or SEASON=2026."
        )
    rows = list(stats.iter_rows(named=True))
    # Newer nflreadpy releases name this column passing_interceptions.
    for row in rows:
        if row.get("interceptions") is None and "passing_interceptions" in row:
            row["interceptions"] = row["passing_interceptions"]
        row["position"] = _normalize_position(str(row.get("position") or ""))
    return rows


def _load_team_stats(season: int) -> pl.DataFrame:
    import inspect

    import nflreadpy as nfl

    fn = nfl.load_team_stats
    params = inspect.signature(fn).parameters
    kwargs: dict = {}
    if "seasons" in params:
        kwargs["seasons"] = [season]
    if "summary_level" in params:
        kwargs["summary_level"] = "week"
    return _frame(fn(**kwargs) if kwargs else fn([season]))


def _dst_weekly_docs(season: int) -> list[dict]:
    try:
        frame = _load_team_stats(season)
    except Exception as exc:
        print(f"Team stats download failed ({exc}). Continuing without DST cards.")
        return []
    season_type_col = _col(frame, "season_type", "game_type")
    if season_type_col:
        frame = frame.filter(pl.col(season_type_col) == "REG")
    docs = []
    for row in frame.iter_rows(named=True):
        team = _clean(row.get("team")).upper()
        week = int(_num(row.get("week")))
        if not team or week <= 0:
            continue
        row = dict(row)
        row["position"] = "DST"
        row["player_id"] = f"DST-{team}"
        row["player_display_name"] = f"{team} DST"
        row["recent_team"] = team
        row["_ppr"] = _dst_points(row)
        row["_stats"] = _stats_blob(row)
        opponent = _clean(row.get("opponent_team"))
        versus = f" vs {opponent}" if opponent else ""
        body = "\n".join(_stat_lines(row))
        text = (
            f"{team} DST, team defense, {team}, {season} week {week}{versus}.\n"
            f"Injury report: none listed.\n"
            f"{body}\n"
            f"Fantasy: {_fmt(row['_ppr'])} DST points."
        )
        docs.append(
            _doc(
                f"{season}-w{week}-DST-{team}",
                text,
                player_id=row["player_id"],
                player_name=row["player_display_name"],
                position="DST",
                team=team,
                week=week,
                season=season,
                doc_type="weekly",
                opponent_team=opponent,
                stats=row["_stats"],
            )
        )
    return docs


def _row_identity(row: dict) -> tuple[str, str, str, str]:
    player_id = _clean(row.get("player_id") or row.get("gsis_id"))
    name = _clean(row.get("player_display_name") or row.get("player_name"))
    position = _normalize_position(str(row.get("position") or ""))
    team = _clean(row.get("recent_team") or row.get("team")).upper()
    return player_id, name, position, team


def _weekly_docs(rows: list[dict], injuries: dict[tuple[str, int], str], season: int) -> list[dict]:
    best: dict[tuple[str, int], dict] = {}
    for row in rows:
        player_id, name, position, team = _row_identity(row)
        week = int(_num(row.get("week")))
        if not player_id or not name or week <= 0:
            continue
        row = dict(row)
        row["_ppr"] = _ppr(row)
        row["_stats"] = _stats_blob(row)
        key = (player_id, week)
        current = best.get(key)
        if current is None or row["_ppr"] >= current["_ppr"]:
            best[key] = row

    docs = []
    for (player_id, week), row in best.items():
        _, name, position, team = _row_identity(row)
        opponent = _clean(row.get("opponent_team"))
        versus = f" vs {opponent}" if opponent else ""
        injury = injuries.get((player_id, week), "")
        injury_line = f"Injury report: {injury}." if injury else "Injury report: none listed."
        points = row["_ppr"]
        body = "\n".join(_stat_lines(row))
        role = POSITION_NAMES.get(position, position)
        text = (
            f"{name}, {position}, {role}, {team}, {season} week {week}{versus}.\n"
            f"{injury_line}\n"
            f"{body}\n"
            f"Fantasy: {_fmt(points)} PPR points."
        )
        docs.append(
            _doc(
                f"{season}-w{week}-{player_id}",
                text,
                player_id=player_id,
                player_name=name,
                position=position,
                team=team,
                week=week,
                season=season,
                doc_type="weekly",
            )
        )
        docs[-1]["stats"] = row["_stats"]
        docs[-1]["opponent_team"] = opponent.upper() if opponent else ""
    return docs


def _season_docs(weekly_docs: list[dict], season: int, drafts: dict[str, dict] | None = None) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for doc in weekly_docs:
        grouped[doc["player_id"]].append(doc)

    docs = []
    for player_id, cards in grouped.items():
        cards.sort(key=lambda card: card["week"])
        latest = cards[-1]
        totals = {key: 0.0 for key in latest["stats"]}
        for card in cards:
            for key, value in card["stats"].items():
                totals[key] += value
        best = max(cards, key=lambda card: card["stats"]["ppr"])
        body = "\n".join(_stat_lines({**totals, "position": latest["position"]}))
        role = POSITION_NAMES.get(latest["position"], latest["position"])
        text = (
            f"{latest['player_name']}, {latest['position']}, {role}, {latest['team']}, "
            f"{season} regular season. Team shown is the latest week in this index.\n"
            f"{_draft_line((drafts or {}).get(player_id), season)}\n"
            f"Games with stats: {len(cards)}.\n"
            f"Season fantasy total: {_fmt(totals['ppr'])} PPR points.\n"
            f"Best week in this index: week {best['week']} "
            f"({_fmt(best['stats']['ppr'])} PPR points).\n"
            f"{body}"
        )
        docs.append(
            _doc(
                f"{season}-season-{player_id}",
                text,
                player_id=player_id,
                player_name=latest["player_name"],
                position=latest["position"],
                team=latest["team"],
                week=-1,
                season=season,
                doc_type="season",
            )
        )
        docs[-1]["stats"] = totals
    return docs


def _player_directory(docs: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for doc in docs:
        if doc["doc_type"] != "season":
            continue
        name = doc["player_name"]
        if len(name) < 6:
            continue
        seen[doc["player_id"]] = {
            "player_id": doc["player_id"],
            "player_name": name,
            "position": doc["position"],
            "team": doc["team"],
        }
    directory = list(seen.values())
    directory.sort(key=lambda item: len(item["player_name"]), reverse=True)
    return directory


def _match_player(text: str, directory: list[dict]) -> dict | None:
    lowered = text.lower()
    hits = []
    for player in directory:
        if player["player_name"].lower() in lowered:
            hits.append(player)
    unique = {hit["player_id"]: hit for hit in hits}
    if len(unique) == 1:
        return next(iter(unique.values()))
    return None


def _news_season(published: str, fallback: int) -> int:
    if len(published) < 7:
        return fallback
    try:
        year = int(published[:4])
        month = int(published[5:7])
    except ValueError:
        return fallback
    if month < 3:
        return year - 1
    return year


def _news_docs(directory: list[dict], fallback_season: int) -> list[dict]:
    try:
        response = httpx.get(
            ESPN_NEWS_URL,
            params={"limit": 40},
            timeout=30,
            headers={"User-Agent": "ana-fantasy-search/0.1"},
        )
        response.raise_for_status()
        articles = response.json().get("articles", [])
    except Exception as exc:
        print(f"ESPN news download failed ({exc}). Continuing without news.")
        return []

    docs = []
    for article in articles:
        headline = _clean(article.get("headline"))
        description = _clean(article.get("description"))
        if not headline and not description:
            continue
        published = _clean(article.get("published"))
        link = ""
        links = article.get("links") or {}
        web = links.get("web") or {}
        if isinstance(web, dict):
            link = _clean(web.get("href"))
        text = f"NFL news ({published or 'undated'}): {headline}\n{description}"
        if link:
            text += f"\nSource: {link}"
        matched = _match_player(f"{headline}\n{description}", directory)
        meta = matched or {}
        digest = hashlib.sha1(headline.encode("utf-8")).hexdigest()[:12]
        docs.append(
            _doc(
                f"news-{digest}",
                text,
                player_id=meta.get("player_id", ""),
                player_name=meta.get("player_name", ""),
                position=meta.get("position", ""),
                team=meta.get("team", ""),
                week=-1,
                season=_news_season(published, fallback_season),
                doc_type="news",
            )
        )
    return docs


def _chunk_report(text: str, size: int = 700) -> list[str]:
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        candidate = f"{buffer}\n\n{paragraph}" if buffer else paragraph
        if buffer and len(candidate) > size:
            chunks.append(buffer)
            buffer = paragraph
        else:
            buffer = candidate
    if buffer:
        chunks.append(buffer)
    return chunks


def _report_docs(directory: list[dict], season: int) -> list[dict]:
    docs = []
    if not REPORTS_DIR.exists():
        return docs
    for path in sorted(REPORTS_DIR.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        chunks = _chunk_report(path.read_text(encoding="utf-8"))
        for index, chunk in enumerate(chunks, start=1):
            matched = _match_player(chunk, directory)
            meta = matched or {}
            docs.append(
                _doc(
                    f"report-{path.stem}-{index}",
                    f"Report note from {path.name}:\n{chunk}",
                    player_id=meta.get("player_id", ""),
                    player_name=meta.get("player_name", ""),
                    position=meta.get("position", ""),
                    team=meta.get("team", ""),
                    week=-1,
                    season=season,
                    doc_type="report",
                )
            )
    return docs


def _write_indexes(docs: list[dict]) -> None:
    import chromadb

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with CORPUS_PATH.open("w", encoding="utf-8") as handle:
        for doc in docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    payload = {
        "ids": [doc["id"] for doc in docs],
        "tokens": [tokenize(doc["text"]) or ["empty"] for doc in docs],
    }
    with BM25_PATH.open("wb") as handle:
        pickle.dump(payload, handle)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch = 128
    for start in range(0, len(docs), batch):
        chunk = docs[start : start + batch]
        print(f"Embedding {start + 1}-{start + len(chunk)} of {len(docs)}")
        collection.add(
            ids=[doc["id"] for doc in chunk],
            documents=[doc["text"] for doc in chunk],
            metadatas=[
                {
                    "player_id": doc["player_id"],
                    "player_name": doc["player_name"],
                    "position": doc["position"],
                    "team": doc["team"],
                    "week": doc["week"],
                    "season": doc["season"],
                    "doc_type": doc["doc_type"],
                }
                for doc in chunk
            ],
            embeddings=embed_texts([doc["text"] for doc in chunk]),
        )


def _write_meta(docs: list[dict], season: int) -> None:
    counts: dict[str, int] = defaultdict(int)
    for doc in docs:
        counts[doc["doc_type"]] += 1
    INDEX_META_PATH.write_text(
        json.dumps(
            {
                "season": season,
                "seasons": sorted({doc["season"] for doc in docs if doc["doc_type"] == "season"}),
                "documents": len(docs),
                "by_type": dict(counts),
                "embedding_model": EMBED_MODEL_NAME,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _season_cards(season: int, drafts: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    print(f"Loading {season} player stats from nflverse")
    rows = _prepare_stats(season)
    injuries = _injury_map(_load_injuries(season))
    weekly = _weekly_docs(rows, injuries, season)
    dst_weekly = _dst_weekly_docs(season)
    print(f"Added {len(dst_weekly)} DST weekly cards for {season}")
    weekly = weekly + dst_weekly
    return weekly, _season_docs(weekly, season, drafts)


def build_corpus(season: int, history: int = 0) -> list[dict]:
    """Index `season` plus `history` earlier seasons. News and reports attach to `season`."""
    drafts = _load_draft_map()
    weekly: list[dict] = []
    season_docs: list[dict] = []
    for year in range(season - history, season + 1):
        try:
            year_weekly, year_seasons = _season_cards(year, drafts)
        except RuntimeError as exc:
            if year == season:
                raise
            print(f"Skipping {year}: {exc}")
            continue
        weekly += year_weekly
        season_docs += year_seasons
    directory = _player_directory([doc for doc in season_docs if doc["season"] == season])
    news = _news_docs(directory, season)
    from app.reports import write_reports

    written = write_reports(weekly, season)
    print(f"Wrote {len(written)} scouting reports to {REPORTS_DIR}")
    reports = _report_docs(directory, season)
    docs = weekly + season_docs + news + reports
    print(
        f"Built {len(docs)} documents "
        f"({len(weekly)} weekly, {len(season_docs)} season, {len(news)} news, {len(reports)} report)"
    )
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the fantasy search index")
    parser.add_argument("--season", type=int, default=DEFAULT_SEASON)
    parser.add_argument(
        "--history",
        type=int,
        default=DEFAULT_HISTORY,
        help="Earlier seasons to index for projection training and past-season search.",
    )
    args = parser.parse_args()
    docs = build_corpus(args.season, max(0, args.history))
    if not docs:
        raise SystemExit("No documents to index.")
    _write_indexes(docs)
    _write_meta(docs, args.season)
    print(f"Indexed {len(docs)} documents for the {args.season} season.")


if __name__ == "__main__":
    main()
