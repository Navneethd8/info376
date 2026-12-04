"""Projection evaluation: gradient boosting vs simple baselines, walk-forward over a season.

For each week W of the test season, every model sees only games before W. Error is
measured on players who actually played in week W.

Run from backend:  python -m eval.eval_projections
"""

import argparse
import math

from eval.common import MUTED, SERIES, TEXT, mean, plot_style, walk_forward, write_json, ensure_results

METHODS = {
    "gbm": "Gradient boosting (ANA)",
    "rolling3": "3-game average",
    "season_avg": "Season-to-date average",
    "last_week": "Last game",
}
POSITIONS = ("QB", "RB", "WR", "TE")


def _spearman(xs: list[float], ys: list[float]) -> float:
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2
            i = j + 1
        return out

    if len(xs) < 3:
        return float("nan")
    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return cov / var if var else float("nan")


def error_metrics(rows: list[dict], method: str) -> dict:
    errors = [row[method] - row["actual"] for row in rows]
    actual_mean = mean(row["actual"] for row in rows)
    ss_tot = sum((row["actual"] - actual_mean) ** 2 for row in rows)
    ss_res = sum(error ** 2 for error in errors)
    # Ranking quality inside each position and week, which is what start/sit depends on.
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["week"], row["position"]), []).append(row)
    rhos = [
        _spearman([r[method] for r in group], [r["actual"] for r in group])
        for group in groups.values()
        if len(group) >= 5
    ]
    return {
        "MAE": mean(abs(e) for e in errors),
        "RMSE": math.sqrt(mean(e * e for e in errors)),
        "R2": 1 - ss_res / ss_tot if ss_tot else float("nan"),
        "Spearman": mean(r for r in rhos if r == r),
        "n": len(rows),
    }


def plot(rows: list[dict], overall: dict, by_position: dict, by_week: dict, importance: list) -> None:
    plt = plot_style()
    out = ensure_results()
    methods = list(METHODS)

    # 1. MAE by position, grouped bars.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.8 / len(methods)
    for i, method in enumerate(methods):
        xs = [p + (i - (len(methods) - 1) / 2) * width for p in range(len(POSITIONS))]
        values = [by_position[pos][method]["MAE"] for pos in POSITIONS]
        ax.bar(xs, values, width * 0.92, color=SERIES[i], label=METHODS[method])
        if method == "gbm":
            for x, value in zip(xs, values):
                ax.text(x, value + 0.1, f"{value:.1f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(POSITIONS)), POSITIONS)
    ax.set_ylabel("Mean absolute error (PPR points)")
    ax.set_title("Projection error by position (lower is better)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "projection_mae_by_position.png")
    plt.close(fig)

    # 2. MAE by week, lines.
    fig, ax = plt.subplots(figsize=(8, 4))
    weeks = sorted(by_week)
    for i, method in enumerate(methods):
        ax.plot(weeks, [by_week[w][method]["MAE"] for w in weeks], color=SERIES[i], label=METHODS[method],
                marker="o", markersize=4)
    ax.set_xticks(weeks)
    ax.set_xlabel("2025 week")
    ax.set_ylabel("Mean absolute error (PPR points)")
    ax.set_title("Weekly projection error, walk-forward")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.savefig(out / "projection_mae_by_week.png")
    plt.close(fig)

    # 3. Predicted vs actual for the GBM, with the y = x reference.
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter([r["gbm"] for r in rows], [r["actual"] for r in rows], s=8, alpha=0.25, color=SERIES[0],
               edgecolors="none")
    top = max(max(r["actual"] for r in rows), max(r["gbm"] for r in rows))
    ax.plot([0, top], [0, top], color=MUTED, linestyle="--", linewidth=1)
    ax.text(top * 0.62, top * 0.68, "perfect projection", color=MUTED, fontsize=8, rotation=38)
    ax.set_xlabel("Projected PPR (gradient boosting)")
    ax.set_ylabel("Actual PPR")
    ax.set_title("Projected vs actual, 2025")
    fig.savefig(out / "projection_scatter.png")
    plt.close(fig)

    # 4. Feature importance, top 12.
    top_features = importance[:12][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.barh([name for name, _ in top_features], [value for _, value in top_features], color=SERIES[0], height=0.6)
    ax.set_xlabel("Importance (share of split gain)")
    ax.set_title("What the projection model relies on")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "projection_feature_importance.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--min-week", type=int, default=1, help="First test week (early weeks lean on last season).")
    parser.add_argument("--refresh", action="store_true", help="Recompute walk-forward projections.")
    args = parser.parse_args()

    data = walk_forward(args.season, refresh=args.refresh)
    rows = [row for row in data["rows"] if row["week"] >= args.min_week]
    overall = {method: error_metrics(rows, method) for method in METHODS}
    by_position = {
        pos: {method: error_metrics([r for r in rows if r["position"] == pos], method) for method in METHODS}
        for pos in POSITIONS
    }
    by_week = {
        week: {method: error_metrics([r for r in rows if r["week"] == week], method) for method in METHODS}
        for week in sorted({r["week"] for r in rows})
    }
    write_json(
        "projection_metrics.json",
        {
            "season": args.season,
            "player_weeks": len(rows),
            "overall": overall,
            "by_position": by_position,
            "by_week": {str(w): v for w, v in by_week.items()},
            "feature_importance": data["feature_importance"][:20],
        },
    )
    plot(rows, overall, by_position, by_week, data["feature_importance"])

    print(f"\n{len(rows)} player-weeks, {args.season} weeks {args.min_week}+")
    print(f"{'Method':<26}{'MAE':>8}{'RMSE':>8}{'R2':>8}{'Spearman':>10}")
    for method, values in overall.items():
        print(f"{METHODS[method]:<26}{values['MAE']:>8.2f}{values['RMSE']:>8.2f}{values['R2']:>8.3f}"
              f"{values['Spearman']:>10.3f}")
    print("\nMAE by position:")
    for pos in POSITIONS:
        print(f"  {pos}: " + ", ".join(f"{METHODS[m]} {by_position[pos][m]['MAE']:.2f}" for m in METHODS))


if __name__ == "__main__":
    main()
