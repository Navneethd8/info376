import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app


class RecommendationRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.player = {
            "player_id": "id-1",
            "player_name": "Test Player",
            "position": "rb",
            "team": "sea",
            "slot": "START",
        }

    def test_start_sit_route_uses_the_existing_roster_schema(self) -> None:
        with patch("app.main.start_sit", return_value={"result": "lineup"}) as recommendation:
            response = self.client.post("/api/start-sit", json={"roster": [self.player]})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"result": "lineup"})
        self.assertEqual(recommendation.call_args.args[0][0]["player_id"], "id-1")

    def test_waiver_route_passes_only_the_explicit_available_pool(self) -> None:
        with patch("app.main.waivers", return_value={"result": "waivers"}) as recommendation:
            response = self.client.post(
                "/api/waivers",
                json={
                    "roster": [self.player],
                    "available_player_ids": [" candidate ", "candidate"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            recommendation.call_args.args[1],
            ["candidate"],
        )

    def test_trade_route_accepts_two_rosters(self) -> None:
        with patch("app.main.trades", return_value={"result": "trades"}) as recommendation:
            response = self.client.post(
                "/api/trades",
                json={"roster_a": [self.player], "roster_b": []},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"result": "trades"})
        self.assertEqual(len(recommendation.call_args.args), 2)


if __name__ == "__main__":
    unittest.main()
