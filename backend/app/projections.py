import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config import CORPUS_PATH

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
)
MIN_TRAINING_SAMPLES = 40
TEST_FRACTION = 0.2

_cached_mtime: int | None = None
_cached_docs: list[dict[str, Any]] | None = None
_cached_projections: dict[str, dict[str, Any]] | None = None


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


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
            docs.append({**doc, "week": week, "season": season})
    docs.sort(key=lambda doc: (doc["season"], doc["week"], doc["player_id"]))
    _cached_mtime = mtime
    _cached_docs = docs
    _cached_projections = None
    return docs


def _features(history: list[dict[str, Any]], target_season: int, target_week: int) -> dict[str, float | str]:
    latest = history[-1]
    points = [_number(doc["stats"].get("ppr")) for doc in history]
    feature: dict[str, float | str] = {
        "position": str(latest.get("position") or ""),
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
    return feature


def _training_rows(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        by_player[str(doc["player_id"])].append(doc)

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
                        "features": _features(history, *key),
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
    docs = _load_weekly_docs()
    if _cached_projections is not None:
        return _cached_projections
    if not docs:
        raise ValueError("The corpus has no usable weekly player statistics.")

    target_season = max(doc["season"] for doc in docs)
    target_week = max(doc["week"] for doc in docs if doc["season"] == target_season) + 1
    rows = _training_rows(docs)
    temporal_train, temporal_test = chronological_split(rows)
    model = vectorizer = None
    if len(temporal_train) >= MIN_TRAINING_SAMPLES:
        vectorizer, model = _fit_predictor(rows)

    by_player: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        by_player[str(doc["player_id"])].append(doc)
    projections: dict[str, dict[str, Any]] = {}
    for player_id, history in by_player.items():
        history.sort(key=lambda doc: (doc["season"], doc["week"]))
        feature = _features(history, target_season, target_week)
        baseline = _rolling_average(history)
        projected = baseline
        method = "rolling_average"
        if model is not None and vectorizer is not None:
            estimate = float(model.predict(vectorizer.transform([feature]))[0])
            if math.isfinite(estimate):
                projected = max(0.0, estimate)
                method = "gradient_boosting"
        latest = history[-1]
        projections[player_id] = {
            "player_id": player_id,
            "player_name": latest.get("player_name") or "",
            "position": latest.get("position") or "",
            "team": latest.get("team") or "",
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
    _cached_projections = projections
    return projections


def clear_projection_cache() -> None:
    global _cached_mtime, _cached_docs, _cached_projections
    _cached_mtime = None
    _cached_docs = None
    _cached_projections = None
