from typing import Any

from app.config import CORPUS_POSITIONS, SKILL_POSITIONS
from app.projections import get_projections

# Mirrors frontend FIELD_SLOTS so empty-field fill covers offense, ST, and defense.
LINEUP_SLOTS = (
    ("DE1", ("DE", "DL", "EDGE")),
    ("DT", ("DT", "DL", "NT")),
    ("DE2", ("DE", "DL", "EDGE")),
    ("LB1", ("LB", "ILB", "OLB", "MLB")),
    ("LB2", ("LB", "ILB", "OLB", "MLB")),
    ("CB1", ("CB", "DB")),
    ("S1", ("S", "SS", "FS", "DB")),
    ("CB2", ("CB", "DB")),
    ("DST", ("DST", "DEF")),
    ("K", ("K",)),
    ("P", ("P",)),
    ("WR1", ("WR",)),
    ("WR2", ("WR",)),
    ("WR3", ("WR",)),
    ("RB1", ("RB",)),
    ("TE", ("TE",)),
    ("RB2", ("RB",)),
    ("FLEX", ("RB", "WR", "TE")),
    ("QB", ("QB",)),
)
MAX_ROSTER_SIZE = 32
REQUIRED_POSITION_SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}
POOL_POSITIONS = set(CORPUS_POSITIONS) | {"DST", "S"}


def _load_roster(roster: list[dict], projections: dict[str, dict]) -> tuple[list[dict], list[str]]:
    players = []
    warnings = []
    seen = set()
    for submitted in roster:
        player_id = str(submitted.get("player_id") or "").strip()
        if not player_id or player_id in seen:
            continue
        seen.add(player_id)
        projection = projections.get(player_id)
        if projection is None:
            name = submitted.get("player_name") or player_id
            warnings.append(f"{name} is not in the indexed weekly player data and was excluded.")
            continue
        players.append(
            {
                **projection,
                "slot": "START" if submitted.get("slot") == "START" else "BN",
            }
        )
    return players, warnings


def _best_lineup(players: list[dict]) -> dict[str, Any]:
    assigned: dict[str, dict | None] = {slot_id: None for slot_id, _ in LINEUP_SLOTS}
    selected_ids: set[str] = set()

    def pick(accepts: tuple[str, ...]) -> dict | None:
        candidates = [
            player
            for player in players
            if player["player_id"] not in selected_ids and player.get("position") in accepts
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda player: (float(player.get("projected_ppr") or 0.0), player["player_id"]),
        )

    for slot_id, accepts in LINEUP_SLOTS:
        if slot_id == "FLEX":
            continue
        player = pick(accepts)
        if player is None:
            continue
        assigned[slot_id] = player
        selected_ids.add(player["player_id"])

    for slot_id, accepts in LINEUP_SLOTS:
        if slot_id != "FLEX":
            continue
        player = pick(accepts)
        if player is not None:
            assigned[slot_id] = player
            selected_ids.add(player["player_id"])

    starters = [player for player in assigned.values() if player is not None]
    score = sum(float(player.get("projected_ppr") or 0.0) for player in starters)
    slots = [{"slot": slot_id, "player": assigned[slot_id]} for slot_id, _ in LINEUP_SLOTS]
    return {"projected_ppr": round(score, 3), "slots": slots, "starters": starters}


def _starting_ids(players: list[dict]) -> set[str]:
    return {player["player_id"] for player in players if player.get("slot") == "START"}


def _player_summary(player: dict) -> dict:
    return {
        "player_id": player["player_id"],
        "player_name": player["player_name"],
        "position": player["position"],
        "team": player["team"],
        "projected_ppr": player["projected_ppr"],
        "method": player["method"],
    }


def _lineup_summary(lineup: dict) -> dict:
    return {
        "projected_ppr": lineup["projected_ppr"],
        "slots": [
            {"slot": item["slot"], "player": _player_summary(item["player"]) if item["player"] else None}
            for item in lineup["slots"]
        ],
    }


def _pool_players(projections: dict[str, dict]) -> list[dict]:
    return [
        {**projection, "slot": "BN"}
        for projection in projections.values()
        if projection.get("position") in POOL_POSITIONS
    ]


def _recommended_bench(players: list[dict], recommended: dict, limit: int = 8) -> list[dict]:
    starter_ids = {player["player_id"] for player in recommended["starters"]}
    leftovers = sorted(
        (player for player in players if player["player_id"] not in starter_ids),
        key=lambda player: (-float(player.get("projected_ppr") or 0.0), player["player_id"]),
    )
    skill = [player for player in leftovers if player.get("position") in SKILL_POSITIONS]
    other = [player for player in leftovers if player.get("position") not in SKILL_POSITIONS]
    return [_player_summary(player) for player in (skill + other)[:limit]]


def start_sit(roster: list[dict]) -> dict:
    projections = get_projections()
    filled_from_pool = not any(str(item.get("player_id") or "").strip() for item in roster)
    if filled_from_pool:
        players = _pool_players(projections)
        warnings = ["Empty roster — filled starters from top projected players."]
        current_players: list[dict] = []
    else:
        players, warnings = _load_roster(roster, projections)
        current_players = [player for player in players if player["player_id"] in _starting_ids(players)]
    current = _best_lineup(current_players)
    recommended = _best_lineup(players)

    current_ids = {player["player_id"] for player in current["starters"]}
    recommended_ids = {player["player_id"] for player in recommended["starters"]}
    new_starters = sorted(
        (player for player in recommended["starters"] if player["player_id"] not in current_ids),
        key=lambda player: player["projected_ppr"],
        reverse=True,
    )
    benched = sorted(
        (player for player in current_players if player["player_id"] not in recommended_ids),
        key=lambda player: player["projected_ppr"],
    )
    moves = [
        {"start": _player_summary(start), "sit": _player_summary(sit)}
        for start, sit in zip(new_starters, benched)
    ]
    moves.extend({"start": _player_summary(player), "sit": None} for player in new_starters[len(benched) :])
    payload = {
        "target_week": max((item["target_week"] for item in projections.values()), default=None),
        "current_lineup": _lineup_summary(current),
        "recommended_lineup": _lineup_summary(recommended),
        "projected_improvement": round(recommended["projected_ppr"] - current["projected_ppr"], 3),
        "moves": moves,
        "warnings": warnings,
        "filled_from_pool": filled_from_pool,
    }
    if filled_from_pool:
        payload["recommended_bench"] = _recommended_bench(players, recommended)
    return payload


def _position_need(position: str, lineup: dict) -> int:
    filled = {key: 0 for key in REQUIRED_POSITION_SLOTS}
    flex_filled = any(
        slot["slot"] == "FLEX" and slot["player"] is not None
        for slot in lineup["slots"]
    )
    for slot in lineup["slots"]:
        slot_name = slot["slot"]
        player = slot["player"]
        if player is None or slot_name == "FLEX":
            continue
        player_position = player["position"]
        if slot_name in {"RB1", "RB2"} and player_position == "RB":
            filled["RB"] += 1
        elif slot_name in {"WR1", "WR2", "WR3"} and player_position == "WR":
            filled["WR"] += 1
        elif slot_name == "TE" and player_position == "TE":
            filled["TE"] += 1
        elif slot_name == "QB" and player_position == "QB":
            filled["QB"] += 1
    unfilled = max(0, REQUIRED_POSITION_SLOTS.get(position, 0) - filled.get(position, 0))
    flex_need = 1 if position in {"RB", "WR", "TE"} and not flex_filled else 0
    return unfilled + flex_need


def waivers(roster: list[dict], available_player_ids: list[str], limit: int = 10) -> dict:
    projections = get_projections()
    players, warnings = _load_roster(roster, projections)
    owned_ids = {player["player_id"] for player in players}
    current_lineup = _best_lineup(players)
    current_score = current_lineup["projected_ppr"]
    candidate_ids = list(dict.fromkeys(str(player_id).strip() for player_id in available_player_ids))
    candidates = []

    for candidate_id in candidate_ids:
        if not candidate_id or candidate_id in owned_ids:
            continue
        candidate = projections.get(candidate_id)
        if candidate is None:
            warnings.append(f"Available player {candidate_id} is not in the indexed weekly player data.")
            continue
        best_move = {
            "improvement": 0.0,
            "drop": None,
            "lineup": current_lineup,
            "comparison": None,
        }
        if len(players) < MAX_ROSTER_SIZE:
            added_lineup = _best_lineup(players + [candidate])
            improvement = added_lineup["projected_ppr"] - current_score
            if improvement > best_move["improvement"]:
                best_move = {
                    "improvement": improvement,
                    "drop": None,
                    "lineup": added_lineup,
                    "comparison": None,
                }
        for drop in players:
            remaining = [player for player in players if player["player_id"] != drop["player_id"]]
            replacement_lineup = _best_lineup(remaining + [candidate])
            improvement = replacement_lineup["projected_ppr"] - current_score
            comparison = candidate["projected_ppr"] - drop["projected_ppr"]
            if improvement > best_move["improvement"] or (
                improvement == best_move["improvement"] and comparison > (best_move["comparison"] or 0)
            ):
                best_move = {
                    "improvement": improvement,
                    "drop": drop,
                    "lineup": replacement_lineup,
                    "comparison": comparison,
                }
        candidates.append(
            {
                **_player_summary(candidate),
                "position_need": _position_need(candidate["position"], current_lineup),
                "projected_improvement": round(best_move["improvement"], 3),
                "drop_candidate": _player_summary(best_move["drop"]) if best_move["drop"] else None,
                "points_above_drop": round(best_move["comparison"], 3) if best_move["comparison"] is not None else None,
                "recommended": best_move["improvement"] > 0,
                "resulting_lineup": _lineup_summary(best_move["lineup"]),
            }
        )
    candidates.sort(
        key=lambda item: (
            item["projected_improvement"],
            item["position_need"],
            item["projected_ppr"],
        ),
        reverse=True,
    )
    return {
        "target_week": max((item["target_week"] for item in projections.values()), default=None),
        "current_projected_ppr": current_score,
        "available_candidates_considered": len(candidates),
        "recommendations": candidates[: max(1, min(int(limit), 25))],
        "warnings": warnings,
    }


def trades(roster_a: list[dict], roster_b: list[dict]) -> dict:
    projections = get_projections()
    team_a, warnings_a = _load_roster(roster_a, projections)
    team_b, warnings_b = _load_roster(roster_b, projections)
    warnings = [f"Roster A: {warning}" for warning in warnings_a]
    warnings.extend(f"Roster B: {warning}" for warning in warnings_b)
    ids_a = {player["player_id"] for player in team_a}
    ids_b = {player["player_id"] for player in team_b}
    shared = ids_a & ids_b
    if shared:
        warnings.append("Players appearing on both rosters were excluded from trade analysis.")

    before_a = _best_lineup(team_a)
    before_b = _best_lineup(team_b)
    proposals = []
    tradable_a = [player for player in team_a if player["player_id"] not in shared]
    tradable_b = [player for player in team_b if player["player_id"] not in shared]
    for player_a in tradable_a:
        remaining_a = [player for player in team_a if player["player_id"] != player_a["player_id"]]
        for player_b in tradable_b:
            remaining_b = [player for player in team_b if player["player_id"] != player_b["player_id"]]
            after_a = _best_lineup(remaining_a + [player_b])
            after_b = _best_lineup(remaining_b + [player_a])
            change_a = round(after_a["projected_ppr"] - before_a["projected_ppr"], 3)
            change_b = round(after_b["projected_ppr"] - before_b["projected_ppr"], 3)
            if change_a <= 0 or change_b <= 0:
                continue
            proposals.append(
                {
                    "roster_a_gives": _player_summary(player_a),
                    "roster_a_receives": _player_summary(player_b),
                    "roster_a_before_ppr": before_a["projected_ppr"],
                    "roster_a_after_ppr": after_a["projected_ppr"],
                    "roster_a_improvement": change_a,
                    "roster_b_before_ppr": before_b["projected_ppr"],
                    "roster_b_after_ppr": after_b["projected_ppr"],
                    "roster_b_improvement": change_b,
                }
            )
    proposals.sort(
        key=lambda item: (
            min(item["roster_a_improvement"], item["roster_b_improvement"]),
            item["roster_a_improvement"] + item["roster_b_improvement"],
        ),
        reverse=True,
    )
    return {
        "target_week": max((item["target_week"] for item in projections.values()), default=None),
        "roster_a_projected_ppr": before_a["projected_ppr"],
        "roster_b_projected_ppr": before_b["projected_ppr"],
        "mutually_beneficial_trades": proposals,
        "warnings": warnings,
    }
