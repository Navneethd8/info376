"""Build Markdown scouting reports from indexed weekly cards for RAG ingest."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from app.config import REPORTS_DIR, SKILL_POSITIONS

_VS = re.compile(r"\bvs\s+([A-Z]{2,3})\b")


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _opponent(doc: dict[str, Any]) -> str:
    raw = str(doc.get("opponent_team") or "").strip().upper()
    if raw:
        return raw
    match = _VS.search(str(doc.get("text") or ""))
    return match.group(1) if match else ""


def _fmt(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def write_reports(weekly_docs: list[dict[str, Any]], season: int, out_dir: Path | None = None) -> list[Path]:
    """Write position, defense, and trend reports for `season`. Returns written paths."""
    directory = out_dir or REPORTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    season_docs = [doc for doc in weekly_docs if int(doc.get("season") or 0) == season]
    if not season_docs:
        return []

    for stale in directory.glob("*.md"):
        if stale.name.lower() != "readme.md":
            stale.unlink()

    paths: list[Path] = []
    paths.append(_write_position_reports(directory, season_docs, season))
    paths.extend(_write_defense_report(directory, season_docs, season))
    paths.append(_write_trend_report(directory, season_docs, season))
    paths.append(_write_waiver_watch(directory, season_docs, season))
    return [path for path in paths if path is not None]


def _write_position_reports(directory: Path, docs: list[dict], season: int) -> Path:
    lines = [
        f"# {season} Fantasy Position Report",
        "",
        "Derived from nflverse weekly PPR cards indexed by ANA. "
        "Use these notes for Start/Sit and waiver context alongside live search.",
        "",
    ]
    for position in SKILL_POSITIONS:
        totals: dict[str, float] = defaultdict(float)
        names: dict[str, str] = {}
        teams: dict[str, str] = {}
        games: dict[str, int] = defaultdict(int)
        for doc in docs:
            if doc.get("position") != position:
                continue
            player_id = str(doc["player_id"])
            totals[player_id] += _number(doc.get("stats", {}).get("ppr"))
            names[player_id] = str(doc.get("player_name") or player_id)
            teams[player_id] = str(doc.get("team") or "")
            games[player_id] += 1
        ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)[:8]
        lines.append(f"## {position}")
        lines.append("")
        if not ranked:
            lines.append("No weekly cards for this position.")
            lines.append("")
            continue
        lines.append("| Rank | Player | Team | Games | Total PPR | PPG |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: |")
        for index, (player_id, total) in enumerate(ranked, start=1):
            gp = max(1, games[player_id])
            lines.append(
                f"| {index} | {names[player_id]} | {teams[player_id]} | {gp} | "
                f"{_fmt(total)} | {_fmt(total / gp)} |"
            )
        lines.append("")
        leader_id, leader_total = ranked[0]
        lines.append(
            f"{names[leader_id]} ({teams[leader_id]}) leads {position}s with "
            f"{_fmt(leader_total)} PPR across {games[leader_id]} games."
        )
        lines.append("")
    path = directory / f"{season}-position-report.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def _write_defense_report(directory: Path, docs: list[dict], season: int) -> list[Path]:
    """One defense-vs-position report covering softest and toughest matchups."""
    allowed: dict[tuple[str, str], list[float]] = defaultdict(list)
    for doc in docs:
        defense = _opponent(doc)
        position = str(doc.get("position") or "")
        if not defense or position not in SKILL_POSITIONS:
            continue
        allowed[(defense, position)].append(_number(doc.get("stats", {}).get("ppr")))

    lines = [
        f"# {season} Defense vs Fantasy Position",
        "",
        "PPR points allowed to opposing skill players, averaged across regular-season weeks "
        "in the ANA corpus. Lower is tougher for the offense; higher is a softer matchup.",
        "",
    ]
    for position in SKILL_POSITIONS:
        rows = []
        for (defense, pos), values in allowed.items():
            if pos != position or not values:
                continue
            rows.append((defense, sum(values) / len(values), len(values)))
        rows.sort(key=lambda item: item[1], reverse=True)
        lines.append(f"## vs {position}")
        lines.append("")
        if len(rows) < 4:
            lines.append("Not enough opponent tags to rank defenses.")
            lines.append("")
            continue
        soft = rows[:5]
        tough = list(reversed(rows[-5:]))
        lines.append("Softest matchups (most PPR allowed):")
        for defense, avg, games in soft:
            lines.append(f"- {defense}: {_fmt(avg)} PPR/game allowed to {position}s ({games} samples)")
        lines.append("")
        lines.append("Toughest matchups (least PPR allowed):")
        for defense, avg, games in tough:
            lines.append(f"- {defense}: {_fmt(avg)} PPR/game allowed to {position}s ({games} samples)")
        lines.append("")

    path = directory / f"{season}-defense-matchups.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return [path]


def _write_trend_report(directory: Path, docs: list[dict], season: int) -> Path:
    by_player: dict[str, list[dict]] = defaultdict(list)
    for doc in docs:
        by_player[str(doc["player_id"])].append(doc)

    risers: list[tuple[float, str]] = []
    for player_id, cards in by_player.items():
        cards = sorted(cards, key=lambda doc: int(doc["week"]))
        if len(cards) < 6:
            continue
        early = [_number(doc["stats"].get("ppr")) for doc in cards[:-3]]
        late = [_number(doc["stats"].get("ppr")) for doc in cards[-3:]]
        early_avg = sum(early) / len(early)
        late_avg = sum(late) / len(late)
        delta = late_avg - early_avg
        latest = cards[-1]
        if abs(delta) < 3:
            continue
        direction = "rising" if delta > 0 else "cooling"
        risers.append(
            (
                delta,
                (
                    f"- {latest['player_name']} ({latest['position']}, {latest['team']}): "
                    f"{direction} — last 3 games {_fmt(late_avg)} PPR/game vs "
                    f"{_fmt(early_avg)} earlier ({delta:+.1f} delta)."
                ),
            )
        )
    risers.sort(key=lambda item: item[0], reverse=True)
    lines = [
        f"# {season} Trend Watch",
        "",
        "Players whose last three indexed games differ from their earlier season average by "
        "at least 3 PPR points. Useful for waivers and Start/Sit when recent form diverges.",
        "",
        "## Heating up",
        "",
    ]
    up = [text for delta, text in risers if delta > 0][:12]
    down = [text for delta, text in risers if delta < 0][-12:]
    down.reverse()
    lines.extend(up or ["- No clear risers in the current corpus."])
    lines.extend(["", "## Cooling off", ""])
    lines.extend(down or ["- No clear declines in the current corpus."])
    lines.append("")
    path = directory / f"{season}-trend-watch.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def _write_waiver_watch(directory: Path, docs: list[dict], season: int) -> Path:
    """Late-season volume spikes that often matter on waivers."""
    by_player: dict[str, list[dict]] = defaultdict(list)
    for doc in docs:
        by_player[str(doc["player_id"])].append(doc)

    notes: list[tuple[float, str]] = []
    for player_id, cards in by_player.items():
        cards = sorted(cards, key=lambda doc: int(doc["week"]))
        if len(cards) < 4:
            continue
        latest = cards[-1]
        position = latest.get("position")
        if position not in {"RB", "WR", "TE"}:
            continue
        recent = cards[-3:]
        earlier = cards[:-3] or cards[:1]
        if position == "RB":
            key = "carries"
            label = "carries"
        else:
            key = "targets"
            label = "targets"
        recent_avg = sum(_number(doc["stats"].get(key)) for doc in recent) / len(recent)
        earlier_avg = sum(_number(doc["stats"].get(key)) for doc in earlier) / len(earlier)
        bump = recent_avg - earlier_avg
        if bump < 2.5:
            continue
        recent_ppr = sum(_number(doc["stats"].get("ppr")) for doc in recent) / len(recent)
        notes.append(
            (
                bump,
                (
                    f"- {latest['player_name']} ({position}, {latest['team']}): "
                    f"recent {label} {_fmt(recent_avg)}/game (was {_fmt(earlier_avg)}), "
                    f"scoring {_fmt(recent_ppr)} PPR/game over the last three."
                ),
            )
        )
    notes.sort(key=lambda item: item[0], reverse=True)
    lines = [
        f"# {season} Waiver Volume Watch",
        "",
        "Skill players with a clear recent bump in carries (RB) or targets (WR/TE). "
        "These are the kinds of names managers stream or stash when looking at the waiver wire.",
        "",
    ]
    lines.extend([text for _, text in notes[:15]] or ["- No strong volume spikes in the current corpus."])
    lines.append("")
    path = directory / f"{season}-waiver-volume.md"
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path
