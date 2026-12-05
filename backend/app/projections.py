import json
import math
import re
import threading
from collections import defaultdict
from typing import Any

from app.config import CORPUS_PATH, SKILL_POSITIONS

STAT_FEATURES = (
    "passing_yards",
    "passing_tds",
    "interceptions",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "targets",
    "receptions",
    "receiving_yards",
    "receiving_tds",
    "fg_made",
    "fg_att",
    "pat_made",
    "def_tackles_solo",
    "def_tackle_assists",
    "def_tackles_for_loss",
    "def_sacks",
    "def_interceptions",
    "def_pass_defended",
    "def_fumbles_forced",
    "def_fumbles",
    "def_tds",
    "def_safeties",
)
MIN_TRAINING_SAMPLES = 40
TEST_FRACTION = 0.2
_VS = re.compile(r"\bvs\s+([A-Z]{2,3})\b")

_cached_mtime: int | None = None
_cached_docs: list[dict[str, Any]] | None = None
_cached_projections: dict[str, dict[str, Any]] | None = None
_cached_schedule: dict[tuple[int, int], dict[str, str]] = {}
_projection_lock = threading.Lock()
_projection_status: dict[str, Any] = {
    "ready": False,
    "phase": "idle",
    "message": "Projections not loaded yet.",
    "players": 0,
    "error": None,
}


def _set_projection_status(**updates: Any) -> None:
    _projection_status.update(updates)


def projection_status() -> dict[str, Any]:
    return dict(_projection_status)


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _doc_opponent(doc: dict[str, Any]) -> str:
    raw = str(doc.get("opponent_team") or "").strip().upper()
    if raw:
        return raw
    match = _VS.search(str(doc.get("text") or ""))
    return match.group(1) if match else ""


def _load_weekly_docs() -> list[dict[str, Any]]:
    global _cached_mtime, _cached_docs, _cached_projections
    if not CORPUS_PATH.exists():
        raise FileNotFoundError("Player corpus is missing. Run python -m app.ingest first.")
    mtime = CORPUS_PATH.stat().st_mtime_ns
    if _cached_docs is not None and _cached_mtime == mtime:
        return _cached_docs

    docs = []
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get("doc_type") != "weekly":
                continue
            stats = doc.get("stats")
            if not isinstance(stats, dict) or "ppr" not in stats:
                continue
            try:
                week = int(doc["week"])
                season = int(doc["season"])
            except (KeyError, TypeError, ValueError):
                continue
            if week <= 0 or not doc.get("player_id"):
                continue
            enriched = {**doc, "week": week, "season": season}
            enriched["opponent_team"] = _doc_opponent(enriched)
            docs.append(enriched)
    docs.sort(key=lambda doc: (doc["season"], doc["week"], doc["player_id"]))
    _cached_mtime = mtime
    _cached_docs = docs
    _cached_projections = None
    return docs


def build_defense_events(docs: list[dict[str, Any]]) -> list[tuple[int, int, str, str, float]]:
    """(season, week, defense_team, position, ppr_allowed) from offensive weekly cards."""
    events = []
    for doc in docs:
        defense = _doc_opponent(doc)
        position = str(doc.get("position") or "")
        if not defense or position not in SKILL_POSITIONS:
            continue
        events.append(
            (
                int(doc["season"]),
                int(doc["week"]),
                defense,
                position,
                _number(doc.get("stats", {}).get("ppr")),
            )
        )
    events.sort(key=lambda item: (item[0], item[1]))
    return events


def defense_allowed(
    events: list[tuple[int, int, str, str, float]],
    defense: str,
    position: str,
    before_season: int,
    before_week: int,
    window: int = 5,
) -> tuple[float, float]:
    """Mean PPR this defense allowed to `position` before the target week.

    Returns (window_mean, season_to_date_mean). Missing history falls back to the
    league-wide prior mean for that position before the same cutoff.
    """
    defense = (defense or "").upper()
    position = (position or "").upper()
    prior = [
        event
        for event in events
        if event[3] == position and (event[0], event[1]) < (before_season, before_week)
    ]
    if not prior:
        return 0.0, 0.0
    league_values = [event[4] for event in prior]
    league_mean = sum(league_values) / len(league_values)
    team_prior = [event for event in prior if event[2] == defense]
    if not team_prior:
        return league_mean, league_mean
    team_values = [event[4] for event in team_prior]
    season_mean = sum(team_values) / len(team_values)
    recent = team_values[-window:]
    return sum(recent) / len(recent), season_mean


def schedule_opponents(season: int, week: int) -> dict[str, str]:
    """Map team -> opponent for a season/week via nflverse schedules."""
    key = (season, week)
    if key in _cached_schedule:
        return _cached_schedule[key]
    mapping: dict[str, str] = {}
    try:
        import nflreadpy as nfl
        import polars as pl

        frame = nfl.load_schedules([season])
        if not isinstance(frame, pl.DataFrame):
            frame = pl.from_pandas(frame)
        rows = frame.filter(pl.col("week") == week).iter_rows(named=True)
        for row in rows:
            home = str(row.get("home_team") or "").upper()
            away = str(row.get("away_team") or "").upper()
            if home and away:
                mapping[home] = away
                mapping[away] = home
    except Exception as exc:
        print(f"Schedule lookup failed for {season} week {week}: {exc}")
    _cached_schedule[key] = mapping
    return mapping


def _features(
    history: list[dict[str, Any]],
    target_season: int,
    target_week: int,
    opponent: str | None = None,
    defense_events: list[tuple[int, int, str, str, float]] | None = None,
) -> dict[str, float | str]:
    latest = history[-1]
    points = [_number(doc["stats"].get("ppr")) for doc in history]
    position = str(latest.get("position") or "")
    feature: dict[str, float | str] = {
        "position": position,
        "target_season": float(target_season),
        "target_week": float(target_week),
        "games_seen": float(len(history)),
        "weeks_since_last_game": float(
            max(1, target_week - latest["week"]) if latest["season"] == target_season else 1
        ),
    }
    for lag in (1, 2, 3):
        feature[f"ppr_lag_{lag}"] = points[-lag] if len(points) >= lag else points[-1]
    for window in (3, 5):
        values = points[-window:]
        feature[f"ppr_mean_{window}"] = sum(values) / len(values)
    last_three = points[-3:]
    mean_three = sum(last_three) / len(last_three)
    feature["ppr_std_3"] = math.sqrt(
        sum((value - mean_three) ** 2 for value in last_three) / len(last_three)
    )
    for stat in STAT_FEATURES:
        values = [_number(doc.get("stats", {}).get(stat)) for doc in history[-3:]]
        feature[f"{stat}_mean_3"] = sum(values) / len(values)
        feature[f"{stat}_last"] = values[-1]

    opp = (opponent or "").upper()
    events = defense_events if defense_events is not None else []
    recent_allowed, season_allowed = defense_allowed(
        events, opp, position, target_season, target_week
    )
    feature["opp_pos_ppr_allowed_5"] = recent_allowed
    feature["opp_pos_ppr_allowed_season"] = season_allowed
    feature["has_opponent"] = 1.0 if opp else 0.0
    return feature


def _training_rows(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        by_player[str(doc["player_id"])].append(doc)
    defense_events = build_defense_events(docs)

    rows = []
    for player_docs in by_player.values():
        player_docs.sort(key=lambda doc: (doc["season"], doc["week"]))
        history: list[dict[str, Any]] = []
        prior_key: tuple[int, int] | None = None
        for doc in player_docs:
            key = (doc["season"], doc["week"])
            if key == prior_key:
                history[-1] = doc
                continue
            if history:
                rows.append(
                    {
                        "time": key,
                        "features": _features(
                            history,
                            *key,
                            opponent=_doc_opponent(doc),
                            defense_events=defense_events,
                        ),
                        "target": _number(doc["stats"].get("ppr")),
                    }
                )
            history.append(doc)
            prior_key = key
    rows.sort(key=lambda row: row["time"])
    return rows


def chronological_split(
    rows: list[dict[str, Any]], test_fraction: float = TEST_FRACTION
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split at whole target weeks so later games never train an earlier test example."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    time_keys = sorted({row["time"] for row in rows})
    if len(time_keys) < 2:
        return rows[:], []
    test_weeks = max(1, math.ceil(len(time_keys) * test_fraction))
    cutoff = time_keys[max(1, len(time_keys) - test_weeks)]
    train = [row for row in rows if row["time"] < cutoff]
    test = [row for row in rows if row["time"] >= cutoff]
    return train, test


def _fit_predictor(rows: list[dict[str, Any]]):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.feature_extraction import DictVectorizer

    vectorizer = DictVectorizer(sparse=False)
    features = vectorizer.fit_transform([row["features"] for row in rows])
    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        loss="huber",
        random_state=42,
    )
    model.fit(features, [row["target"] for row in rows])
    return vectorizer, model


def _rolling_average(history: list[dict[str, Any]]) -> float:
    points = [_number(doc["stats"].get("ppr")) for doc in history[-3:]]
    return sum(points) / len(points) if points else 0.0


def get_projections() -> dict[str, dict[str, Any]]:
    global _cached_projections
    if _cached_projections is not None:
        _set_projection_status(
            ready=True,
            phase="ready",
            message="Projections ready.",
            players=len(_cached_projections),
            error=None,
        )
        return _cached_projections
    with _projection_lock:
        if _cached_projections is not None:
            _set_projection_status(
                ready=True,
                phase="ready",
                message="Projections ready.",
                players=len(_cached_projections),
                error=None,
            )
            return _cached_projections
        try:
            _set_projection_status(
                ready=False,
                phase="loading_docs",
                message="Loading weekly player cards from the local corpus…",
                players=0,
                error=None,
            )
            docs = _load_weekly_docs()
            if not docs:
                raise ValueError("The corpus has no usable weekly player statistics.")

            target_season = max(doc["season"] for doc in docs)
            target_week = max(doc["week"] for doc in docs if doc["season"] == target_season) + 1
            _set_projection_status(
                phase="features",
                message="Building defense matchup features and schedule opponents…",
            )
            defense_events = build_defense_events(docs)
            opponents = schedule_opponents(target_season, target_week)
            rows = _training_rows(docs)
            temporal_train, temporal_test = chronological_split(rows)
            model = vectorizer = None
            if len(temporal_train) >= MIN_TRAINING_SAMPLES:
                _set_projection_status(
                    phase="training",
                    message=f"Fitting the gradient booster on {len(temporal_train):,} player-weeks…",
                )
                vectorizer, model = _fit_predictor(rows)

            _set_projection_status(
                phase="scoring",
                message="Scoring every skill player for the upcoming week…",
            )
            by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for doc in docs:
                by_player[str(doc["player_id"])].append(doc)
            projections: dict[str, dict[str, Any]] = {}
            player_items = list(by_player.items())
            for index, (player_id, history) in enumerate(player_items, start=1):
                history.sort(key=lambda doc: (doc["season"], doc["week"]))
                latest = history[-1]
                team = str(latest.get("team") or "").upper()
                opponent = opponents.get(team, "")
                feature = _features(
                    history,
                    target_season,
                    target_week,
                    opponent=opponent,
                    defense_events=defense_events,
                )
                baseline = _rolling_average(history)
                projected = baseline
                method = "rolling_average"
                if model is not None and vectorizer is not None:
                    estimate = float(model.predict(vectorizer.transform([feature]))[0])
                    if math.isfinite(estimate):
                        projected = max(0.0, estimate)
                        method = "gradient_boosting"
                projections[player_id] = {
                    "player_id": player_id,
                    "player_name": latest.get("player_name") or "",
                    "position": latest.get("position") or "",
                    "team": latest.get("team") or "",
                    "opponent_team": opponent,
                    "opp_pos_ppr_allowed_5": round(float(feature["opp_pos_ppr_allowed_5"]), 3),
                    "projected_ppr": round(projected, 3),
                    "rolling_average_ppr": round(baseline, 3),
                    "method": method,
                    "games_seen": len(history),
                    "training_samples": len(rows),
                    "temporal_train_samples": len(temporal_train),
                    "temporal_test_samples": len(temporal_test),
                    "target_season": target_season,
                    "target_week": target_week,
                }
                if index == 1 or index % 150 == 0 or index == len(player_items):
                    _set_projection_status(
                        phase="scoring",
                        message=f"Scoring players… {index:,}/{len(player_items):,}",
                        players=index,
                    )
            _cached_projections = projections
            _set_projection_status(
                ready=True,
                phase="ready",
                message="Projections ready.",
                players=len(projections),
                error=None,
            )
            return projections
        except Exception as exc:
            _set_projection_status(
                ready=False,
                phase="error",
                message="Projection warm-up failed.",
                error=str(exc),
            )
            raise


def clear_projection_cache() -> None:
    global _cached_mtime, _cached_docs, _cached_projections, _cached_schedule
    _cached_mtime = None
    _cached_docs = None
    _cached_projections = None
    _cached_schedule = {}
    _set_projection_status(
        ready=False,
        phase="idle",
        message="Projections not loaded yet.",
        players=0,
        error=None,
    )
