"""Recommendation backtest: replay a season with simulated leagues and score real outcomes.

Setup
- Leagues: 12-team snake drafts of 14-man rosters (2 QB, 5 RB, 5 WR, 2 TE). The draft
  board is last season's PPR total plus noise, so each simulated league is different.
- Each week W the product's own start_sit / waivers / trades functions run against
  projections built only from games before W (see eval.common.walk_forward).
- Outcomes are the actual PPR points scored in week W (and later weeks for trades).

"Active" mode (default) only offers players who played that week, mimicking a manager who
knows about byes and players ruled out. That is optimistic for every method equally.

Run from backend:  python -m eval.eval_recommendations
"""

import argparse
import json
import random
from collections import defaultdict
from contextlib import contextmanager

from app import recommendations as rec
from app.config import CORPUS_PATH

from eval.common import MUTED, SERIES, TEXT, mean, plot_style, walk_forward, write_json, ensure_results

TEAMS = 12
ROSTER_CAPS = {"QB": 2, "RB": 5, "WR": 5, "TE": 2}
METHOD_LABELS = {
    "gbm": "Gradient boosting (ANA)",
    "season_avg": "Season-to-date average",
    "rolling3": "3-game average",
    "last_week": "Last game",
}


@contextmanager
def projections_for(weekly: dict):
    original = rec.get_projections
    rec.get_projections = lambda: weekly
    try:
        yield
    finally:
        rec.get_projections = original


def draft_board(season: int) -> list[dict]:
    """Players with stats last season who also appear in `season`, valued by last season's PPR."""
    prior: dict[str, dict] = {}
    current: set[str] = set()
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            doc = json.loads(line)
            if doc.get("doc_type") == "season" and doc["season"] == season - 1:
                prior[doc["player_id"]] = doc
            elif doc.get("doc_type") == "weekly" and doc["season"] == season:
                current.add(doc["player_id"])
    return [
        {"player_id": pid, "player_name": doc["player_name"], "position": doc["position"],
         "value": float(doc["stats"]["ppr"])}
        for pid, doc in prior.items()
        if pid in current and doc["position"] in ROSTER_CAPS
    ]


def simulate_draft(board: list[dict], rng: random.Random) -> list[list[dict]]:
    noisy = sorted(board, key=lambda p: p["value"] * rng.gauss(1.0, 0.15), reverse=True)
    rosters: list[list[dict]] = [[] for _ in range(TEAMS)]
    taken: set[str] = set()
    rounds = sum(ROSTER_CAPS.values())
    for rnd in range(rounds):
        order = range(TEAMS) if rnd % 2 == 0 else reversed(range(TEAMS))
        for team in order:
            counts = defaultdict(int)
            for player in rosters[team]:
                counts[player["position"]] += 1
            pick = next(
                p for p in noisy
                if p["player_id"] not in taken and counts[p["position"]] < ROSTER_CAPS[p["position"]]
            )
            taken.add(pick["player_id"])
            rosters[team].append(pick)
    return rosters


def roster_payload(players: list[dict]) -> list[dict]:
    return [{"player_id": p["player_id"], "player_name": p["player_name"], "position": p["position"],
             "slot": "BN"} for p in players]


def lineup_ids(lineup: dict) -> list[str]:
    return [slot["player"]["player_id"] for slot in lineup["slots"] if slot["player"]]


def actual_points(ids: list[str], actual: dict) -> float:
    return sum(actual.get(pid, 0.0) for pid in ids)


def oracle_points(players: list[dict], actual: dict, projections: dict) -> float:
    eligible = [{**projections[p["player_id"]], "projected_ppr": actual.get(p["player_id"], 0.0)}
                for p in players if p["player_id"] in projections]
    return rec._best_lineup(eligible)["projected_ppr"]


def random_points(players: list[dict], actual: dict, projections: dict, rng: random.Random) -> float:
    eligible = [{**projections[p["player_id"]], "projected_ppr": rng.random()}
                for p in players if p["player_id"] in projections]
    return actual_points([pl["player_id"] for pl in rec._best_lineup(eligible)["starters"]], actual)


def eligible(players: list[dict], actual: dict, active: bool) -> list[dict]:
    return [p for p in players if not active or p["player_id"] in actual]


def run(leagues: int, season: int, active: bool, seed: int, trade_weeks: list[int], waiver_teams: int) -> dict:
    data = walk_forward(season)
    weeks = sorted(data["weeks"])
    board = draft_board(season)
    rng = random.Random(seed)

    start_rows: list[dict] = []
    waiver_rows: list[dict] = []
    trade_rows: list[dict] = []

    for league in range(leagues):
        rosters = simulate_draft(board, rng)
        owned = {p["player_id"] for roster in rosters for p in roster}
        for week in weeks:
            info = data["weeks"][week]
            actual = info["actual"]
            methods = info["methods"]

            # Start / sit for every team.
            for team, roster in enumerate(rosters):
                players = eligible(roster, actual, active)
                row = {"league": league, "week": week, "team": team,
                       "oracle": oracle_points(players, actual, methods["gbm"]),
                       "random": random_points(players, actual, methods["gbm"], rng)}
                for method in METHOD_LABELS:
                    with projections_for(methods[method]):
                        result = rec.start_sit(roster_payload(players))
                    row[method] = actual_points(lineup_ids(result["recommended_lineup"]), actual)
                start_rows.append(row)

            # Waivers for a sample of teams; pool is every unowned player with a projection.
            pool = [pid for pid in methods["gbm"] if pid not in owned and (not active or pid in actual)]
            for team in rng.sample(range(TEAMS), waiver_teams):
                players = eligible(rosters[team], actual, active)
                row = {"league": league, "week": week, "team": team}
                for method in ("gbm", "season_avg", "rolling3"):
                    with projections_for(methods[method]):
                        base = rec.start_sit(roster_payload(players))
                        result = rec.waivers(roster_payload(players), pool, limit=1)
                    base_actual = actual_points(lineup_ids(base["recommended_lineup"]), actual)
                    top = result["recommendations"][0] if result["recommendations"] else None
                    if top and top["recommended"]:
                        gain = actual_points(lineup_ids(top["resulting_lineup"]), actual) - base_actual
                        row[method] = {"gain": gain, "projected_gain": top["projected_improvement"],
                                       "add_points": actual.get(top["player_id"], 0.0)}
                    else:
                        row[method] = {"gain": 0.0, "projected_gain": 0.0, "add_points": None}
                # Upper bound: best single add/drop in hindsight using actual points.
                truth = {pid: {**methods["gbm"][pid], "projected_ppr": actual.get(pid, 0.0)} for pid in methods["gbm"]}
                with projections_for(truth):
                    best = rec.waivers(roster_payload(players), pool, limit=1)
                row["oracle_gain"] = best["recommendations"][0]["projected_improvement"] if best["recommendations"] else 0.0
                waiver_rows.append(row)

            # Trades: top suggestion per team pair, scored on actual lineups over the next 4 weeks.
            if week in trade_weeks:
                horizon = [w for w in weeks if week <= w < week + 4]
                for method in ("gbm", "season_avg"):
                    with projections_for(methods[method]):
                        for a in range(TEAMS):
                            for b in range(a + 1, TEAMS):
                                proposals = rec.trades(roster_payload(rosters[a]), roster_payload(rosters[b]))
                                best = proposals["mutually_beneficial_trades"]
                                if not best:
                                    continue
                                top = best[0]
                                gives = top["roster_a_gives"]["player_id"]
                                gets = top["roster_a_receives"]["player_id"]
                                new_a = [p for p in rosters[a] if p["player_id"] != gives] + \
                                        [p for p in rosters[b] if p["player_id"] == gets]
                                new_b = [p for p in rosters[b] if p["player_id"] != gets] + \
                                        [p for p in rosters[a] if p["player_id"] == gives]
                                realized = {"a": 0.0, "b": 0.0}
                                for w in horizon:
                                    w_actual = data["weeks"][w]["actual"]
                                    w_proj = data["weeks"][w]["methods"][method]
                                    for side, before, after in (("a", rosters[a], new_a), ("b", rosters[b], new_b)):
                                        scores = []
                                        for roster in (before, after):
                                            with projections_for(w_proj):
                                                res = rec.start_sit(roster_payload(eligible(roster, w_actual, active)))
                                            scores.append(actual_points(lineup_ids(res["recommended_lineup"]), w_actual))
                                        realized[side] += scores[1] - scores[0]
                                trade_rows.append({
                                    "league": league, "week": week, "method": method, "weeks": len(horizon),
                                    "projected_a": top["roster_a_improvement"], "projected_b": top["roster_b_improvement"],
                                    "realized_a": realized["a"], "realized_b": realized["b"],
                                })
        print(f"  league {league + 1}/{leagues} done")
    return {"start_sit": start_rows, "waivers": waiver_rows, "trades": trade_rows}


def summarize(raw: dict) -> dict:
    start = raw["start_sit"]
    strategies = list(METHOD_LABELS) + ["random", "oracle"]
    start_summary = {
        name: {
            "points_per_week": mean(r[name] for r in start),
            "pct_of_optimal": mean(r[name] / r["oracle"] for r in start if r["oracle"] > 0),
        }
        for name in strategies
    }
    head_to_head = {
        other: {
            "gbm_wins": mean(1.0 if r["gbm"] > r[other] else 0.0 for r in start),
            "ties": mean(1.0 if r["gbm"] == r[other] else 0.0 for r in start),
        }
        for other in strategies if other not in ("gbm", "oracle")
    }

    waivers = raw["waivers"]
    waiver_summary = {}
    for method in ("gbm", "season_avg", "rolling3"):
        made = [r[method] for r in waivers if r[method]["add_points"] is not None]
        waiver_summary[method] = {
            "recommendation_rate": len(made) / len(waivers) if waivers else 0.0,
            "mean_realized_gain_when_recommended": mean(m["gain"] for m in made),
            "mean_projected_gain_when_recommended": mean(m["projected_gain"] for m in made),
            "hit_rate": mean(1.0 if m["gain"] > 0 else 0.0 for m in made),
            "mean_realized_gain_per_team_week": mean(r[method]["gain"] for r in waivers),
        }
    waiver_summary["oracle"] = {"mean_realized_gain_per_team_week": mean(r["oracle_gain"] for r in waivers)}

    trade_summary = {}
    for method in ("gbm", "season_avg"):
        rows = [r for r in raw["trades"] if r["method"] == method]
        trade_summary[method] = {
            "suggested": len(rows),
            "both_sides_gained": mean(1.0 if r["realized_a"] > 0 and r["realized_b"] > 0 else 0.0 for r in rows),
            "at_least_one_gained": mean(1.0 if r["realized_a"] > 0 or r["realized_b"] > 0 else 0.0 for r in rows),
            "mean_projected_gain_per_side_per_week": mean((r["projected_a"] + r["projected_b"]) / 2 for r in rows),
            "mean_realized_gain_per_side_per_week": mean(
                (r["realized_a"] + r["realized_b"]) / 2 / r["weeks"] for r in rows if r["weeks"]),
        }
    return {"start_sit": start_summary, "head_to_head": head_to_head, "waivers": waiver_summary,
            "trades": trade_summary}


def plot(summary: dict, raw: dict) -> None:
    plt = plot_style()
    out = ensure_results()

    # 1. Start/sit: share of the best possible lineup, per strategy (single series -> one hue + gray refs).
    names = list(METHOD_LABELS) + ["random"]
    labels = [METHOD_LABELS.get(n, "Random valid lineup") for n in names]
    values = [summary["start_sit"][n]["pct_of_optimal"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    colors = [SERIES[0] if n == "gbm" else "#9c9c9c" for n in names]
    ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.6)
    for y, value in enumerate(values[::-1]):
        ax.text(value + 0.5, y, f"{value:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(min(values) - 10, 100)
    ax.set_xlabel("Actual points as % of the best possible lineup")
    ax.set_title("Start/Sit backtest, 2025")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "startsit_pct_optimal.png")
    plt.close(fig)

    # 2. Start/sit by week: GBM minus season-average lineup points.
    by_week = defaultdict(list)
    for r in raw["start_sit"]:
        by_week[r["week"]].append(r["gbm"] - r["season_avg"])
    weeks = sorted(by_week)
    deltas = [mean(by_week[w]) for w in weeks]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(weeks, deltas, color=[SERIES[0] if d >= 0 else SERIES[1] for d in deltas], width=0.6)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(weeks)
    ax.set_xlabel("2025 week")
    ax.set_ylabel("Points per team")
    ax.set_title("Gradient boosting lineups minus season-average lineups")
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "startsit_gbm_vs_season_avg_by_week.png")
    plt.close(fig)

    # 3. Waivers: realized lineup gain per team-week vs hindsight best.
    names = ["gbm", "season_avg", "rolling3", "oracle"]
    labels = [METHOD_LABELS.get(n, "Best add in hindsight") for n in names]
    values = [summary["waivers"][n]["mean_realized_gain_per_team_week"] for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    colors = [SERIES[0] if n == "gbm" else ("#d0d0d0" if n == "oracle" else "#9c9c9c") for n in names]
    ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.6)
    for y, value in enumerate(values[::-1]):
        ax.text(value + 0.1, y, f"{value:+.2f}", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Actual starting-lineup points gained per team-week")
    ax.set_title("Waiver recommendation backtest")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "waiver_gain.png")
    plt.close(fig)

    # 4. Trades: projected vs realized gain per side per week.
    rows = [r for r in raw["trades"] if r["method"] == "gbm" and r["weeks"]]
    if rows:
        fig, ax = plt.subplots(figsize=(5.4, 5))
        xs = [(r["projected_a"] + r["projected_b"]) / 2 for r in rows]
        ys = [(r["realized_a"] + r["realized_b"]) / 2 / r["weeks"] for r in rows]
        ax.scatter(xs, ys, s=14, alpha=0.4, color=SERIES[0], edgecolors="none")
        ax.axhline(0, color=MUTED, linewidth=1)
        top = max(xs)
        ax.plot([0, top], [0, top], color=MUTED, linestyle="--", linewidth=1)
        ax.text(top * 0.55, top * 0.62, "realized = projected", color=MUTED, fontsize=8)
        ax.set_xlabel("Projected gain per side (points/week)")
        ax.set_ylabel("Realized gain per side (points/week)")
        ax.set_title("Suggested trades: projected vs realized")
        fig.savefig(out / "trade_projected_vs_realized.png")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--leagues", type=int, default=5)
    parser.add_argument("--seed", type=int, default=376)
    parser.add_argument("--waiver-teams", type=int, default=3, help="Teams per league-week to run waivers for.")
    parser.add_argument("--trade-weeks", type=int, nargs="*", default=[4, 8, 12])
    parser.add_argument("--strict", action="store_true",
                        help="Offer every rostered player, even ones who did not play (bye, injury).")
    args = parser.parse_args()

    raw = run(args.leagues, args.season, not args.strict, args.seed, args.trade_weeks, args.waiver_teams)
    summary = summarize(raw)
    suffix = "_strict" if args.strict else ""
    write_json(f"recommendation_metrics{suffix}.json",
               {"season": args.season, "leagues": args.leagues, "teams": TEAMS, "active_only": not args.strict,
                "seed": args.seed, **summary})
    if not args.strict:
        plot(summary, raw)

    print("\nStart/Sit (actual points per team-week, % of best possible lineup):")
    for name, values in summary["start_sit"].items():
        print(f"  {METHOD_LABELS.get(name, name):<26}{values['points_per_week']:>7.2f}{values['pct_of_optimal'] * 100:>8.1f}%")
    print("GBM head-to-head win rate:")
    for name, values in summary["head_to_head"].items():
        print(f"  vs {METHOD_LABELS.get(name, name):<24} wins {values['gbm_wins'] * 100:.1f}%  ties {values['ties'] * 100:.1f}%")
    print("\nWaivers:")
    for name, values in summary["waivers"].items():
        print(f"  {name:<12}" + ", ".join(f"{k}={v:.3f}" for k, v in values.items()))
    print("\nTrades:")
    for name, values in summary["trades"].items():
        print(f"  {name:<12}" + ", ".join(f"{k}={v:.3f}" for k, v in values.items()))


if __name__ == "__main__":
    main()
