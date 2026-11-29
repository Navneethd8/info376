import json
from pathlib import Path

from app.retrieve import search

QUERIES_PATH = Path(__file__).resolve().parents[1] / "eval" / "queries.jsonl"


def _norm(text: str) -> str:
    return text.lower().replace("’", "'").replace("`", "'")


def main() -> None:
    hits = 0
    rows = [
        json.loads(line)
        for line in QUERIES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        found = search(
            query=row["query"],
            position=row.get("position"),
            k=row.get("k", 5),
        )
        expected = _norm(row["expected"])
        top = found["results"][: row.get("k", 5)]
        blob = _norm(" ".join(f"{item.get('player_name', '')} {item.get('text', '')}" for item in top))
        hit = expected in blob
        hits += int(hit)
        names = ", ".join(item.get("player_name") or item.get("doc_type", "") for item in top) or "(none)"
        mark = "hit" if hit else "miss"
        print(f"{mark}: {row['query']}")
        print(f"  expected {row['expected']}")
        print(f"  top: {names}")
    print(f"\n{hits}/{len(rows)} queries had the expected player in the top results.")


if __name__ == "__main__":
    main()
