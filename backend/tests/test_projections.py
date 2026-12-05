import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.projections import (
    _fit_predictor,
    _features,
    _training_rows,
    build_defense_events,
    chronological_split,
    clear_projection_cache,
    defense_allowed,
    get_projections,
)


def weekly(
    player_id: str,
    week: int,
    ppr: float,
    season: int = 2025,
    team: str = "SEA",
    opponent: str = "SF",
    position: str = "RB",
) -> dict:
    return {
        "player_id": player_id,
        "player_name": player_id,
        "position": position,
        "team": team,
        "opponent_team": opponent,
        "week": week,
        "season": season,
        "doc_type": "weekly",
        "text": f"{player_id}, {position}, {team}, {season} week {week} vs {opponent}.",
        "stats": {"ppr": ppr, "rushing_yards": ppr * 2},
    }


class ProjectionFeatureTests(unittest.TestCase):
    def test_training_features_use_only_games_before_the_target(self) -> None:
        rows = _training_rows(
            [weekly("player", 1, 4), weekly("player", 2, 10), weekly("player", 3, 20)]
        )

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["time"], (2025, 2))
        self.assertEqual(rows[0]["features"]["ppr_lag_1"], 4)
        self.assertEqual(rows[0]["target"], 10)
        self.assertEqual(rows[1]["features"]["ppr_lag_1"], 10)

    def test_defense_features_ignore_same_week_and_later(self) -> None:
        docs = [
            weekly("a", 1, 20, team="SEA", opponent="SF"),
            weekly("b", 1, 5, team="ARI", opponent="SF"),
            weekly("c", 2, 30, team="SEA", opponent="SF"),  # must not leak into week-2 features
            weekly("player", 1, 8, team="LAR", opponent="ARI"),
            weekly("player", 2, 12, team="LAR", opponent="SF"),
        ]
        events = build_defense_events(docs)
        recent, season_mean = defense_allowed(events, "SF", "RB", 2025, 2, window=5)
        self.assertEqual(recent, 12.5)
        self.assertEqual(season_mean, 12.5)

        rows = _training_rows(docs)
        target = next(row for row in rows if row["time"] == (2025, 2) and row["target"] == 12)
        self.assertEqual(target["features"]["opp_pos_ppr_allowed_5"], 12.5)
        self.assertEqual(target["features"]["has_opponent"], 1.0)

    def test_features_fall_back_without_opponent(self) -> None:
        history = [weekly("player", 1, 10, opponent="")]
        history[0]["opponent_team"] = ""
        history[0]["text"] = "player, RB, SEA, 2025 week 1."
        feature = _features(history, 2025, 2, opponent="", defense_events=[])
        self.assertEqual(feature["opp_pos_ppr_allowed_5"], 0.0)
        self.assertEqual(feature["has_opponent"], 0.0)

    def test_chronological_split_holds_out_later_weeks(self) -> None:
        rows = [
            {"time": (2025, week), "features": {}, "target": float(week)}
            for week in range(1, 11)
        ]

        train, test = chronological_split(rows, test_fraction=0.2)

        self.assertTrue(train)
        self.assertTrue(test)
        self.assertLess(max(row["time"] for row in train), min(row["time"] for row in test))

    def test_projection_falls_back_to_recent_average_with_little_history(self) -> None:
        docs = [weekly("player", week, ppr) for week, ppr in enumerate((10, 20, 30), start=1)]
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "corpus.jsonl"
            corpus.write_text(
                "".join(json.dumps(doc) + "\n" for doc in docs),
                encoding="utf-8",
            )
            clear_projection_cache()
            with patch("app.projections.CORPUS_PATH", corpus):
                with patch("app.projections.schedule_opponents", return_value={"SEA": "SF"}):
                    result = get_projections()["player"]
            clear_projection_cache()

        self.assertEqual(result["method"], "rolling_average")
        self.assertEqual(result["projected_ppr"], 20)
        self.assertEqual(result["target_week"], 4)
        self.assertEqual(result["opponent_team"], "SF")

    def test_gradient_boosting_predictor_fits_feature_rows(self) -> None:
        rows = [
            {
                "time": (2025, week),
                "features": {"position": "RB", "ppr_lag_1": float(week)},
                "target": float(week * 2),
            }
            for week in range(1, 41)
        ]
        vectorizer, model = _fit_predictor(rows)

        estimate = model.predict(vectorizer.transform([{"position": "RB", "ppr_lag_1": 41.0}]))[0]

        self.assertGreater(estimate, 0)


if __name__ == "__main__":
    unittest.main()
