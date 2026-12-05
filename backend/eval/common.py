"""Shared pieces for the evaluation scripts: paths, chart style, and walk-forward projections.

Walk-forward means every prediction for week W of the test season comes from a model
trained only on games before week W. Nothing from week W or later leaks into the
features or the training rows.
"""

import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any

from app import projections as proj
from app.config import CORPUS_PATH

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
CACHE_PATH = RESULTS_DIR / "walk_forward_cache.pkl"

# Reference palette, light mode, slots in fixed order (dataviz skill).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def ensure_results() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def plot_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )
    return plt


def write_json(name: str, payload: Any) -> Path:
    path = ensure_results() / name
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def corpus_signature() -> str:
    stat = CORPUS_PATH.stat()
    return f"{stat.st_size}-{stat.st_mtime_ns}"


def _projection_dict(player_id: str, latest: dict, value: float, method: str, season: int, week: int) -> dict:
    return {
        "player_id": player_id,
        "player_name": latest.get("player_name") or "",
        "position": latest.get("position") or "",
        "team": latest.get("team") or "",
        "projected_ppr": round(max(0.0, value), 3),
        "rolling_average_ppr": 0.0,
        "method": method,
        "target_season": season,
        "target_week": week,
    }


def walk_forward(season: int, refresh: bool = False) -> dict:
    """Projections for every week of `season`, each from a model fit on earlier games only.

    Returns {"weeks": {week: {"actual": {pid: ppr}, "methods": {name: {pid: projection}}}},
             "rows": [per player-week rows with every method's prediction and the actual]}.
    """
    signature = corpus_signature()
    if CACHE_PATH.exists() and not refresh:
        cached = pickle.loads(CACHE_PATH.read_bytes())
        if cached.get("signature") == signature and cached.get("season") == season:
            return cached

    docs = proj._load_weekly_docs()
    weeks = sorted({doc["week"] for doc in docs if doc["season"] == season})
    if not weeks:
        raise SystemExit(f"No weekly cards for {season}. Run python -m app.ingest first.")
    all_rows = proj._training_rows(docs)
    defense_events = proj.build_defense_events(docs)

    result_weeks: dict[int, dict] = {}
    flat_rows: list[dict] = []
    for week in weeks:
        cutoff = (season, week)
        history_docs = [doc for doc in docs if (doc["season"], doc["week"]) < cutoff]
        train = [row for row in all_rows if row["time"] < cutoff]
        vectorizer, model = proj._fit_predictor(train)
        opponents = proj.schedule_opponents(season, week)
        played_opponents = {
            str(doc["player_id"]): proj._doc_opponent(doc)
            for doc in docs
            if doc["season"] == season and doc["week"] == week
        }

        by_player: dict[str, list[dict]] = defaultdict(list)
        for doc in history_docs:
            by_player[str(doc["player_id"])].append(doc)
        actual = {
            str(doc["player_id"]): proj._number(doc["stats"].get("ppr"))
            for doc in docs
            if doc["season"] == season and doc["week"] == week
        }

        player_ids = list(by_player)
        features = []
        for pid in player_ids:
            history = sorted(by_player[pid], key=lambda d: (d["season"], d["week"]))
            team = str(history[-1].get("team") or "").upper()
            opponent = played_opponents.get(pid) or opponents.get(team, "")
            features.append(
                proj._features(
                    history,
                    season,
                    week,
                    opponent=opponent,
                    defense_events=defense_events,
                )
            )
        gbm = model.predict(vectorizer.transform(features)) if features else []

        methods: dict[str, dict[str, dict]] = {name: {} for name in ("gbm", "rolling3", "last_week", "season_avg")}
        for pid, feature, gbm_value in zip(player_ids, features, gbm):
            history = sorted(by_player[pid], key=lambda d: (d["season"], d["week"]))
            latest = history[-1]
            this_season = [proj._number(d["stats"].get("ppr")) for d in history if d["season"] == season]
            season_avg = mean(this_season) if this_season else float(feature["ppr_mean_5"])
            values = {
                "gbm": float(gbm_value) if math.isfinite(float(gbm_value)) else float(feature["ppr_mean_3"]),
                "rolling3": float(feature["ppr_mean_3"]),
                "last_week": float(feature["ppr_lag_1"]),
                "season_avg": season_avg,
            }
            for name, value in values.items():
                methods[name][pid] = _projection_dict(pid, latest, value, name, season, week)
            if pid in actual:
                flat_rows.append(
                    {
                        "player_id": pid,
                        "player_name": latest.get("player_name") or "",
                        "position": latest.get("position") or "",
                        "week": week,
                        "actual": actual[pid],
                        **{name: max(0.0, value) for name, value in values.items()},
                    }
                )
        result_weeks[week] = {"actual": actual, "methods": methods, "train_rows": len(train)}
        print(f"  walk-forward {season} week {week:>2}: trained on {len(train)} rows, "
              f"{len(player_ids)} players projected, {len(actual)} played")

    if model is not None:
        importances = sorted(
            zip(vectorizer.get_feature_names_out(), model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    payload = {
        "signature": signature,
        "season": season,
        "weeks": result_weeks,
        "rows": flat_rows,
        "feature_importance": [(str(name), float(value)) for name, value in importances],
    }
    ensure_results()
    CACHE_PATH.write_bytes(pickle.dumps(payload))
    return payload
