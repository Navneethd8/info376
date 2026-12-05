import tempfile
import unittest
from pathlib import Path

from app.reports import write_reports


class ReportBuilderTests(unittest.TestCase):
    def test_write_reports_creates_markdown_files(self) -> None:
        docs = []
        for week in range(1, 8):
            docs.append(
                {
                    "player_id": "rb1",
                    "player_name": "Test Back",
                    "position": "RB",
                    "team": "SEA",
                    "opponent_team": "SF",
                    "week": week,
                    "season": 2025,
                    "doc_type": "weekly",
                    "stats": {"ppr": 10 + week, "carries": 12 + week, "targets": 0},
                    "text": f"Test Back, RB, SEA, 2025 week {week} vs SF.",
                }
            )
            docs.append(
                {
                    "player_id": "wr1",
                    "player_name": "Test Receiver",
                    "position": "WR",
                    "team": "LAR",
                    "opponent_team": "SEA",
                    "week": week,
                    "season": 2025,
                    "doc_type": "weekly",
                    "stats": {"ppr": 8 + week, "carries": 0, "targets": 6 + week},
                    "text": f"Test Receiver, WR, LAR, 2025 week {week} vs SEA.",
                }
            )

        with tempfile.TemporaryDirectory() as directory:
            paths = write_reports(docs, 2025, out_dir=Path(directory))
            names = sorted(path.name for path in paths)
            self.assertIn("2025-position-report.md", names)
            self.assertIn("2025-defense-matchups.md", names)
            self.assertIn("2025-trend-watch.md", names)
            self.assertIn("2025-waiver-volume.md", names)
            position = (Path(directory) / "2025-position-report.md").read_text(encoding="utf-8")
            self.assertIn("Test Back", position)
            self.assertIn("## RB", position)


if __name__ == "__main__":
    unittest.main()
