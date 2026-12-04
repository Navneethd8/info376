"""Retrieval evaluation: BM25 vs semantic vs hybrid search on labeled queries.

Each query in retrieval_queries.jsonl has a relevance rule over the indexed 2025 corpus
(for example: QB cards with rushing_tds >= 1). A returned document is relevant when it
satisfies the rule, so labels are reproducible and not hand-picked per result.

Run from backend:  python -m eval.eval_retrieval
"""

import argparse
import json
import math

from app.config import BM25_WEIGHT, VECTOR_WEIGHT
from app.retrieve import search

from eval.common import EVAL_DIR, MUTED, SERIES, TEXT, mean, plot_style, write_json, ensure_results

QUERIES_PATH = EVAL_DIR / "retrieval_queries.jsonl"
K = 10
SEASON = 2025

SYSTEMS = {
    "BM25 only": {"bm25_weight": 1.0, "vector_weight": 0.0, "expand": True},
    "Semantic only": {"bm25_weight": 0.0, "vector_weight": 1.0, "expand": True},
    "Hybrid, no expansion": {"bm25_weight": BM25_WEIGHT, "vector_weight": VECTOR_WEIGHT, "expand": False},
    "Hybrid (ANA)": {"bm25_weight": BM25_WEIGHT, "vector_weight": VECTOR_WEIGHT, "expand": True},
}


def load_queries() -> list[dict]:
    with QUERIES_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def is_relevant(doc: dict, rule: dict) -> bool:
    if int(doc.get("season") or 0) != SEASON:
        return False
    if "players" in rule and doc.get("player_name") not in rule["players"]:
        return False
    if "positions" in rule and doc.get("position") not in rule["positions"]:
        return False
    if "teams" in rule and doc.get("team") not in rule["teams"]:
        return False
    if "doc_types" in rule and doc.get("doc_type") not in rule["doc_types"]:
        return False
    if "week" in rule and int(doc.get("week") or -1) != rule["week"]:
        return False
    texts = rule.get("text")
    if texts:
        for needle in [texts] if isinstance(texts, str) else texts:
            if needle.lower() not in (doc.get("text") or "").lower():
                return False
    minimums = rule.get("min") or {}
    if minimums:
        stats = doc.get("stats") or {}
        for key, threshold in minimums.items():
            if float(stats.get(key) or 0.0) < threshold:
                return False
    return True


def count_relevant(rule: dict, docs: dict) -> int:
    return sum(1 for doc in docs.values() if is_relevant(doc, rule))


def metrics(flags: list[bool], total_relevant: int) -> dict:
    """Binary-relevance P@5, P@10, MRR@10, nDCG@10, Recall@10."""
    flags = flags[:K] + [False] * (K - len(flags[:K]))
    first = next((i for i, flag in enumerate(flags) if flag), None)
    dcg = sum(1 / math.log2(i + 2) for i, flag in enumerate(flags) if flag)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(K, total_relevant)))
    return {
        "P@5": sum(flags[:5]) / 5,
        "P@10": sum(flags) / K,
        "MRR@10": 1 / (first + 1) if first is not None else 0.0,
        "nDCG@10": dcg / ideal if ideal else 0.0,
        "Recall@10": sum(flags) / total_relevant if total_relevant else 0.0,
    }


def run_system(query: dict, settings: dict) -> list[dict]:
    filters = query.get("filters") or {}
    return search(
        query["query"],
        position=filters.get("position"),
        team=filters.get("team"),
        week=filters.get("week"),
        season=SEASON,
        k=K,
        **settings,
    )["results"]


def evaluate(queries: list[dict], docs: dict) -> dict:
    per_query = []
    for query in queries:
        total = count_relevant(query["relevant"], docs)
        row = {"id": query["id"], "kind": query["kind"], "query": query["query"], "relevant_in_index": total}
        for name, settings in SYSTEMS.items():
            results = run_system(query, settings)
            flags = [is_relevant(doc, query["relevant"]) for doc in results]
            row[name] = metrics(flags, total)
            if name == "Hybrid (ANA)":
                row["top_results"] = [
                    f"{'+' if flag else '-'} {doc.get('player_name') or doc.get('doc_type')} "
                    f"({doc.get('doc_type')}, wk {doc.get('week')})"
                    for doc, flag in zip(results, flags)
                ]
        per_query.append(row)
    return {"per_query": per_query}


def summarize(per_query: list[dict], kinds: tuple[str, ...] | None = None) -> dict:
    rows = [row for row in per_query if kinds is None or row["kind"] in kinds]
    return {
        name: {metric: round(mean(row[name][metric] for row in rows), 4) for metric in rows[0][name]}
        for name in SYSTEMS
    }


def weight_sweep(queries: list[dict], docs: dict) -> list[dict]:
    points = []
    for step in range(11):
        bm25_weight = step / 10
        settings = {"bm25_weight": bm25_weight, "vector_weight": 1 - bm25_weight, "expand": True}
        scores = []
        for query in queries:
            total = count_relevant(query["relevant"], docs)
            flags = [is_relevant(doc, query["relevant"]) for doc in run_system(query, settings)]
            scores.append(metrics(flags, total))
        points.append(
            {
                "bm25_weight": bm25_weight,
                "nDCG@10": mean(s["nDCG@10"] for s in scores),
                "MRR@10": mean(s["MRR@10"] for s in scores),
            }
        )
        print(f"  sweep bm25_weight={bm25_weight:.1f}: nDCG@10={points[-1]['nDCG@10']:.3f}")
    return points


def plot(summary: dict, by_kind: dict, sweep: list[dict]) -> None:
    plt = plot_style()
    out = ensure_results()
    systems = list(SYSTEMS)

    # 1. Grouped bars: each metric, one bar per system.
    metrics_shown = ["P@5", "P@10", "MRR@10", "nDCG@10"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.8 / len(systems)
    for i, name in enumerate(systems):
        xs = [m + (i - (len(systems) - 1) / 2) * width for m in range(len(metrics_shown))]
        values = [summary[name][metric] for metric in metrics_shown]
        ax.bar(xs, values, width * 0.92, color=SERIES[i], label=name)
        if name == "Hybrid (ANA)":
            for x, value in zip(xs, values):
                ax.text(x, value + 0.015, f"{value:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(metrics_shown)), metrics_shown)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (mean over queries)")
    ax.set_title("Retrieval quality by system")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "retrieval_metrics.png")
    plt.close(fig)

    # 2. nDCG@10 by query type.
    kinds = list(by_kind)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, name in enumerate(systems):
        xs = [k + (i - (len(systems) - 1) / 2) * width for k in range(len(kinds))]
        ax.bar(xs, [by_kind[kind][name]["nDCG@10"] for kind in kinds], width * 0.92, color=SERIES[i], label=name)
    labels = {"named": "Named player", "attribute": "Stat / attribute", "filtered": "With filters"}
    ax.set_xticks(range(len(kinds)), [labels.get(kind, kind) for kind in kinds])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("nDCG@10")
    ax.set_title("nDCG@10 by query type")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "retrieval_by_query_type.png")
    plt.close(fig)

    # 3. Weight sweep.
    fig, ax = plt.subplots(figsize=(7, 3.8))
    xs = [point["bm25_weight"] for point in sweep]
    ax.plot(xs, [point["nDCG@10"] for point in sweep], color=SERIES[0], marker="o", markersize=5, label="nDCG@10")
    ax.plot(xs, [point["MRR@10"] for point in sweep], color=SERIES[1], marker="o", markersize=5, label="MRR@10")
    ax.axvline(BM25_WEIGHT, color=MUTED, linestyle="--", linewidth=1)
    ax.text(BM25_WEIGHT + 0.01, 0.03, f"current weight {BM25_WEIGHT}", color=MUTED, fontsize=8)
    ax.set_xlabel("BM25 weight (semantic weight = 1 - BM25 weight)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Hybrid weight sweep")
    ax.legend(loc="lower right")
    fig.savefig(out / "retrieval_weight_sweep.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-sweep", action="store_true", help="Skip the BM25/semantic weight sweep.")
    args = parser.parse_args()

    from app.retrieve import _load_index

    docs = _load_index()["docs"]
    queries = load_queries()
    print(f"Evaluating {len(queries)} queries x {len(SYSTEMS)} systems")
    result = evaluate(queries, docs)
    per_query = result["per_query"]
    summary = summarize(per_query)
    kinds = tuple(dict.fromkeys(row["kind"] for row in per_query))
    by_kind = {kind: summarize(per_query, (kind,)) for kind in kinds}
    sweep = [] if args.no_sweep else weight_sweep(queries, docs)

    write_json(
        "retrieval_metrics.json",
        {"k": K, "season": SEASON, "queries": len(queries), "overall": summary, "by_kind": by_kind,
         "weight_sweep": sweep, "per_query": per_query},
    )
    if sweep:
        plot(summary, by_kind, sweep)

    print(f"\n{'System':<22}" + "".join(f"{m:>10}" for m in summary["Hybrid (ANA)"]))
    for name, values in summary.items():
        print(f"{name:<22}" + "".join(f"{v:>10.3f}" for v in values.values()))
    worst = sorted(per_query, key=lambda row: row["Hybrid (ANA)"]["nDCG@10"])[:5]
    print("\nHardest queries for the hybrid system:")
    for row in worst:
        print(f"  {row['id']} nDCG={row['Hybrid (ANA)']['nDCG@10']:.2f}  {row['query']}")


if __name__ == "__main__":
    main()
