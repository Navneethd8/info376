import unittest
from unittest.mock import patch

from app.recommendations import _best_lineup, start_sit, trades, waivers


def player(player_id: str, position: str, points: float, slot: str = "BN") -> dict:
    return {
        "player_id": player_id,
        "player_name": player_id,
        "position": position,
        "team": "SEA",
        "slot": slot,
    }


def projection(player_id: str, position: str, points: float) -> dict:
    return {
        **player(player_id, position, points),
        "projected_ppr": points,
        "rolling_average_ppr": points,
        "method": "rolling_average",
        "target_week": 18,
    }


class RecommendationTests(unittest.TestCase):
    def test_lineup_uses_position_slots_and_best_eligible_flex_player(self) -> None:
        players = [
            projection("qb", "QB", 10),
            projection("rb1", "RB", 20),
            projection("rb2", "RB", 19),
            projection("rb3", "RB", 18),
            projection("wr1", "WR", 17),
            projection("wr2", "WR", 16),
            projection("wr3", "WR", 15),
            projection("te1", "TE", 14),
            projection("te2", "TE", 13),
        ]

        result = _best_lineup(players)

        # QB10 + RB20/19 + WR17/16/15 + TE14 + FLEX rb3(18) = 129
        self.assertEqual(result["projected_ppr"], 129)
        flex = next(slot for slot in result["slots"] if slot["slot"] == "FLEX")
        self.assertEqual(flex["player"]["player_id"], "rb3")
        self.assertEqual(
            [slot["player"]["player_id"] for slot in result["slots"] if slot["slot"].startswith("WR")],
            ["wr1", "wr2", "wr3"],
        )

    def test_start_sit_promotes_the_higher_projected_roster_player(self) -> None:
        projections = {
            "qb-low": projection("qb-low", "QB", 10),
            "qb-high": projection("qb-high", "QB", 20),
        }
        with patch("app.recommendations.get_projections", return_value=projections):
            result = start_sit(
                [player("qb-low", "QB", 10, "START"), player("qb-high", "QB", 20)]
            )

        self.assertEqual(result["projected_improvement"], 10)
        self.assertEqual(result["moves"][0]["start"]["player_id"], "qb-high")
        self.assertEqual(result["moves"][0]["sit"]["player_id"], "qb-low")
        self.assertFalse(result["filled_from_pool"])

    def test_start_sit_fills_empty_roster_from_projection_pool(self) -> None:
        projections = {
            "qb": projection("qb", "QB", 22),
            "rb1": projection("rb1", "RB", 20),
            "rb2": projection("rb2", "RB", 19),
            "rb3": projection("rb3", "RB", 12),
            "wr1": projection("wr1", "WR", 18),
            "wr2": projection("wr2", "WR", 17),
            "wr3": projection("wr3", "WR", 16),
            "wr4": projection("wr4", "WR", 11),
            "te1": projection("te1", "TE", 14),
            "te2": projection("te2", "TE", 9),
        }
        with patch("app.recommendations.get_projections", return_value=projections):
            result = start_sit([])

        self.assertTrue(result["filled_from_pool"])
        by_slot = {
            slot["slot"]: slot["player"]["player_id"]
            for slot in result["recommended_lineup"]["slots"]
            if slot["player"]
        }
        self.assertEqual(
            by_slot,
            {
                "WR1": "wr1",
                "WR2": "wr2",
                "WR3": "wr3",
                "RB1": "rb1",
                "TE": "te1",
                "RB2": "rb2",
                "FLEX": "rb3",
                "QB": "qb",
            },
        )
        self.assertEqual(
            [player["player_id"] for player in result["recommended_bench"]],
            ["wr4", "te2"],
        )

    def test_start_sit_fills_defense_and_special_teams_from_pool(self) -> None:
        projections = {
            "qb": projection("qb", "QB", 20),
            "rb1": projection("rb1", "RB", 18),
            "rb2": projection("rb2", "RB", 17),
            "rb3": projection("rb3", "RB", 12.5),
            "wr1": projection("wr1", "WR", 16),
            "wr2": projection("wr2", "WR", 15),
            "wr3": projection("wr3", "WR", 14),
            "te1": projection("te1", "TE", 13),
            "de1": projection("de1", "DE", 12),
            "de2": projection("de2", "DE", 11),
            "dt1": projection("dt1", "DT", 10),
            "lb1": projection("lb1", "LB", 9),
            "lb2": projection("lb2", "LB", 8),
            "cb1": projection("cb1", "CB", 7),
            "cb2": projection("cb2", "CB", 6),
            "s1": projection("s1", "S", 5),
            "dst": projection("dst", "DST", 4),
            "k1": projection("k1", "K", 3),
            "p1": projection("p1", "P", 2),
        }
        with patch("app.recommendations.get_projections", return_value=projections):
            result = start_sit([])

        by_slot = {
            slot["slot"]: slot["player"]["player_id"]
            for slot in result["recommended_lineup"]["slots"]
            if slot["player"]
        }
        self.assertEqual(by_slot["DE1"], "de1")
        self.assertEqual(by_slot["DT"], "dt1")
        self.assertEqual(by_slot["DE2"], "de2")
        self.assertEqual(by_slot["LB1"], "lb1")
        self.assertEqual(by_slot["LB2"], "lb2")
        self.assertEqual(by_slot["CB1"], "cb1")
        self.assertEqual(by_slot["S1"], "s1")
        self.assertEqual(by_slot["CB2"], "cb2")
        self.assertEqual(by_slot["DST"], "dst")
        self.assertEqual(by_slot["K"], "k1")
        self.assertEqual(by_slot["P"], "p1")
        self.assertEqual(len(by_slot), 19)

    def test_waivers_only_considers_explicitly_available_candidates(self) -> None:
        projections = {
            "owned": projection("owned", "RB", 10),
            "available": projection("available", "RB", 15),
            "not-submitted": projection("not-submitted", "RB", 30),
        }
        with patch("app.recommendations.get_projections", return_value=projections):
            result = waivers(
                [player("owned", "RB", 10, "START")],
                ["available"],
            )

        self.assertEqual(result["available_candidates_considered"], 1)
        self.assertEqual(
            [item["player_id"] for item in result["recommendations"]],
            ["available"],
        )
        self.assertTrue(result["recommendations"][0]["recommended"])

    def test_trade_results_improve_both_rosters(self) -> None:
        values = {
            "a-qb": ("QB", 25),
            "a-rb1": ("RB", 30),
            "a-rb2": ("RB", 25),
            "a-rb3": ("RB", 20),
            "a-rb-trade": ("RB", 1),
            "a-wr": ("WR", 10),
            "a-te": ("TE", 10),
            "b-qb": ("QB", 25),
            "b-wr1": ("WR", 30),
            "b-wr2": ("WR", 25),
            "b-wr3": ("WR", 20),
            "b-wr4": ("WR", 18),
            "b-wr-trade": ("WR", 1),
            "b-rb": ("RB", 10),
            "b-te": ("TE", 10),
        }
        projections = {
            player_id: projection(player_id, position, points)
            for player_id, (position, points) in values.items()
        }
        # A is WR-light (one WR); B is RB-light (one RB) with spare WRs.
        roster_a = [
            player("a-qb", "QB", 25),
            player("a-rb1", "RB", 30),
            player("a-rb2", "RB", 25),
            player("a-rb3", "RB", 20),
            player("a-rb-trade", "RB", 1),
            player("a-wr", "WR", 10),
            player("a-te", "TE", 10),
        ]
        roster_b = [
            player("b-qb", "QB", 25),
            player("b-wr1", "WR", 30),
            player("b-wr2", "WR", 25),
            player("b-wr3", "WR", 20),
            player("b-wr4", "WR", 18),
            player("b-wr-trade", "WR", 1),
            player("b-rb", "RB", 10),
            player("b-te", "TE", 10),
        ]
        with patch("app.recommendations.get_projections", return_value=projections):
            result = trades(roster_a, roster_b)

        expected = next(
            item
            for item in result["mutually_beneficial_trades"]
            if item["roster_a_gives"]["player_id"] == "a-rb-trade"
            and item["roster_a_receives"]["player_id"] == "b-wr-trade"
        )
        self.assertGreater(expected["roster_a_improvement"], 0)
        self.assertGreater(expected["roster_b_improvement"], 0)
        self.assertTrue(
            all(
                item["roster_a_improvement"] > 0 and item["roster_b_improvement"] > 0
                for item in result["mutually_beneficial_trades"]
            )
        )


if __name__ == "__main__":
    unittest.main()
