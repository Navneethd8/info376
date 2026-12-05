import json
import os
from typing import Any, Callable

from openai import APIStatusError, OpenAI

from app.config import OPENROUTER_BASE_URL, OPENROUTER_MODEL
from app.recommendations import start_sit, trades, waivers
from app.retrieve import find_players, roster_documents, search
from app.websearch import web_search

CHAT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": (
                "Search the local ANA fantasy corpus (weekly stats, season cards, news, "
                "scouting reports). Use for player stats, trends, matchup notes, and "
                "general research questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language search query."},
                    "position": {
                        "type": "string",
                        "enum": ["QB", "RB", "WR", "TE"],
                        "description": "Optional position filter.",
                    },
                    "team": {"type": "string", "description": "Optional NFL team code filter."},
                    "week": {"type": "integer", "description": "Optional week number filter."},
                    "k": {"type": "integer", "description": "Number of hits to return (1-12)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search Google News for recent NFL headlines. Use for injuries, breaking "
                "news, or reports missing from the local corpus."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Short news query, usually a player name plus topic.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "start_sit",
            "description": (
                "Optimize the user's current roster for Start/Sit using projected PPR "
                "(QB, 2 RB, 3 WR, TE, FLEX). Call when they ask who to start, sit, or how "
                "to set the lineup. Defense and special-teams slots are display-only."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "waivers",
            "description": (
                "Rank waiver adds from an available-player pool against the user's roster. "
                "Uses the available IDs attached to this chat session unless the user names "
                "specific player_ids. Ask the user to mark free agents on the left if the "
                "pool is empty."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "available_player_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional override list of free-agent player IDs.",
                    },
                    "limit": {"type": "integer", "description": "Max recommendations (1-15)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trades",
            "description": (
                "Find one-for-one trades that improve both optimized lineups. Uses the "
                "user's roster and the trade partner roster attached to this chat. Ask "
                "for the partner roster if it is empty."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_players",
            "description": "Look up player IDs by name fragment for waivers or clarification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Player name fragment."},
                },
                "required": ["query"],
            },
        },
    },
]


def llm_configured() -> bool:
    return bool(os.getenv("OPENROUTER_API_KEY"))


def _context(results: list[dict]) -> str:
    blocks = []
    for index, result in enumerate(results, start=1):
        week = result.get("week", -1)
        when = f"week {week}" if isinstance(week, int) and week > 0 else result.get("doc_type", "note")
        header = (
            f"[{index}] {result.get('doc_type', 'note')} | "
            f"{result.get('player_name') or 'unspecified player'} | "
            f"{result.get('position') or '-'} | {result.get('team') or '-'} | "
            f"{when} | {result.get('season') or '-'}"
        )
        blocks.append(f"{header}\n{result.get('text', '')}")
    return "\n\n".join(blocks)


def _roster_text(roster: list[dict] | None) -> str:
    if not roster:
        return "No roster was added."
    starters = [player for player in roster if player.get("slot") == "START"]
    bench = [player for player in roster if player.get("slot") != "START"]

    def line(player: dict) -> str:
        team = f", {player.get('team')}" if player.get("team") else ""
        return f"- {player.get('player_name')} ({player.get('position')}{team})"

    parts = []
    if starters:
        parts.append("Starters:\n" + "\n".join(line(player) for player in starters))
    if bench:
        parts.append("Bench:\n" + "\n".join(line(player) for player in bench))
    return "\n".join(parts)


def _client() -> tuple[OpenAI, str, list[str]]:
    key = os.getenv("OPENROUTER_API_KEY", "")
    client = OpenAI(
        api_key=key,
        base_url=OPENROUTER_BASE_URL,
        timeout=90.0,
        default_headers={
            "HTTP-Referer": "http://localhost:5173",
            "X-Title": "ANA Fantasy Chat",
        },
    )
    model = os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL)
    if not model.endswith(":free"):
        model = OPENROUTER_MODEL if OPENROUTER_MODEL.endswith(":free") else "baidu/ernie-5.5-flash-preview:free"
    fallbacks = [model]
    for extra in (
        "baidu/ernie-5.5-flash-preview:free",
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free",
    ):
        if extra not in fallbacks:
            fallbacks.append(extra)
    return client, model, fallbacks


def generate(
    query: str,
    results: list[dict],
    roster: list[dict] | None = None,
    roster_docs: list[dict] | None = None,
) -> str:
    """Single-turn Ask used by /api/ask. Prefer chat() for the product UI."""
    result = chat(
        [{"role": "user", "content": query}],
        roster=roster or [],
        available_player_ids=[],
        roster_b=[],
        seed_results=results,
        seed_roster_docs=roster_docs,
    )
    return result["answer"]


def chat(
    history: list[dict[str, str]],
    roster: list[dict] | None = None,
    available_player_ids: list[str] | None = None,
    roster_b: list[dict] | None = None,
    seed_results: list[dict] | None = None,
    seed_roster_docs: list[dict] | None = None,
) -> dict[str, Any]:
    """Multi-turn fantasy coach with search + recommendation tools."""
    roster = roster or []
    available_player_ids = list(available_player_ids or [])
    roster_b = roster_b or []
    clean_history = _sanitize_history(history)
    if not clean_history:
        raise ValueError("At least one user message is required.")

    latest = next(
        (message["content"] for message in reversed(clean_history) if message["role"] == "user"),
        "",
    )
    seed_results = seed_results
    if seed_results is None:
        try:
            seed_results = search(query=latest, k=8).get("results", [])
        except FileNotFoundError:
            seed_results = []
    if seed_roster_docs is None:
        try:
            seed_roster_docs = (
                roster_documents([player["player_id"] for player in roster]) if roster else []
            )
        except FileNotFoundError:
            seed_roster_docs = []

    tool_events: list[dict[str, str]] = []
    run_tool = _tool_runner(
        roster=roster,
        available_player_ids=available_player_ids,
        roster_b=roster_b,
        tool_events=tool_events,
    )

    live_briefs: list[str] = []
    if roster:
        try:
            live_briefs.append("Live start_sit snapshot:\n" + _summarize_start_sit(start_sit(roster)))
        except Exception as exc:
            live_briefs.append(f"Live start_sit unavailable: {exc}")
    if roster and available_player_ids:
        try:
            live_briefs.append(
                "Live waivers snapshot:\n"
                + _summarize_waivers(waivers(roster, available_player_ids, 8))
            )
        except Exception as exc:
            live_briefs.append(f"Live waivers unavailable: {exc}")
    if roster and roster_b:
        try:
            live_briefs.append("Live trades snapshot:\n" + _summarize_trades(trades(roster, roster_b)))
        except Exception as exc:
            live_briefs.append(f"Live trades unavailable: {exc}")

    client, model, fallbacks = _client()
    system = (
        "You are ANA, a fantasy football coach chatbot. The user roster, optional "
        "waiver pool, and optional trade-partner roster are session context.\n"
        "Ranking answers MUST use the live snapshots and/or tools — never invent "
        "projected PPR. Prefer calling tools when the user asks to refresh a decision:\n"
        "- start_sit for lineup / start / sit questions\n"
        "- waivers when they ask who to pick up (needs an available pool)\n"
        "- trades for one-for-one trade ideas (needs a partner roster)\n"
        "- search_corpus for stats, trends, and report notes\n"
        "- web_search for fresh injury/news only when the corpus is thin\n"
        "- find_players to resolve names to IDs\n"
        "Retrieved seed documents may help research, but many can be irrelevant — ignore "
        "noise. Be concise, cite projected PPR from snapshots/tools, and say what is "
        "missing instead of guessing. If the waiver pool or trade partner is empty, tell "
        "the user to fill it on the Waivers / Trades tabs."
    )
    messages: list[dict] = [
        {"role": "system", "content": system},
        {
            "role": "system",
            "content": (
                f"User roster:\n{_roster_text(roster)}\n\n"
                f"Waiver pool size: {len(available_player_ids)} "
                f"({'IDs attached' if available_player_ids else 'empty — user must select free agents'})\n"
                f"Trade partner roster:\n{_roster_text(roster_b)}\n\n"
                + ("\n\n".join(live_briefs) + "\n\n" if live_briefs else "")
                + f"Roster documents:\n{_context(seed_roster_docs) or 'None.'}\n\n"
                f"Seed search for latest question:\n{_context(seed_results) or 'None.'}"
            ),
        },
    ]
    messages.extend(clean_history)

    answer = _complete(client, model, fallbacks, messages, run_tool).strip()
    return {
        "answer": answer,
        "tool_events": tool_events,
        "results": seed_results,
        "expanded_query": latest,
    }


def _sanitize_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    for message in history[-16:]:
        role = str(message.get("role") or "").strip()
        content = str(message.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        clean.append({"role": role, "content": content[:4000]})
    return clean


def _tool_runner(
    roster: list[dict],
    available_player_ids: list[str],
    roster_b: list[dict],
    tool_events: list[dict[str, str]],
) -> Callable[[str, str], str]:
    def run(name: str, arguments: str) -> str:
        try:
            payload = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        print(f"chat_tool: {name} {json.dumps(payload)[:160]}")
        try:
            if name == "web_search":
                text = web_search(str(payload.get("query") or ""))
            elif name == "search_corpus":
                text = _tool_search(payload)
            elif name == "find_players":
                text = _tool_find_players(str(payload.get("query") or ""))
            elif name == "start_sit":
                text = _summarize_start_sit(start_sit(roster))
            elif name == "waivers":
                ids = payload.get("available_player_ids") or available_player_ids
                if not isinstance(ids, list):
                    ids = available_player_ids
                ids = [str(item) for item in ids]
                limit = int(payload.get("limit") or 8)
                text = _summarize_waivers(waivers(roster, ids, max(1, min(limit, 15))))
            elif name == "trades":
                text = _summarize_trades(trades(roster, roster_b))
            else:
                text = f"Unknown tool: {name}"
        except Exception as exc:
            text = f"Tool {name} failed: {exc}"
        tool_events.append({"name": name, "detail": text[:500]})
        return text[:6000]

    return run


def _tool_search(payload: dict) -> str:
    query = str(payload.get("query") or "").strip()
    if not query:
        return "search_corpus needs a query."
    position = payload.get("position")
    team = payload.get("team")
    week = payload.get("week")
    k = int(payload.get("k") or 8)
    found = search(
        query=query,
        position=str(position).upper() if position else None,
        team=str(team).upper() if team else None,
        week=int(week) if week is not None else None,
        k=max(1, min(k, 12)),
    )
    results = found.get("results") or []
    if not results:
        return "No corpus hits."
    return _context(results)


def _tool_find_players(query: str) -> str:
    players = find_players(query, limit=8)
    if not players:
        return "No players matched."
    return "\n".join(
        f"{player['player_name']} | {player['position']} | {player['team']} | id={player['player_id']}"
        for player in players
    )


def _summarize_start_sit(result: dict) -> str:
    lines = [
        f"Target week: {result.get('target_week')}",
        (
            f"Current lineup {result['current_lineup']['projected_ppr']:.1f} PPR → "
            f"recommended {result['recommended_lineup']['projected_ppr']:.1f} PPR "
            f"(Δ {result.get('projected_improvement', 0):+.1f})"
        ),
        "Recommended slots:",
    ]
    for slot in result["recommended_lineup"]["slots"]:
        player = slot.get("player")
        if not player:
            lines.append(f"- {slot['slot']}: open")
            continue
        lines.append(
            f"- {slot['slot']}: {player['player_name']} ({player['position']}, "
            f"{player['team']}) {player['projected_ppr']:.1f} PPR"
        )
    if result.get("moves"):
        lines.append("Moves:")
        for move in result["moves"]:
            start = move["start"]
            sit = move.get("sit")
            if sit:
                lines.append(
                    f"- Start {start['player_name']} ({start['projected_ppr']:.1f}) "
                    f"over {sit['player_name']} ({sit['projected_ppr']:.1f})"
                )
            else:
                lines.append(f"- Start {start['player_name']} ({start['projected_ppr']:.1f})")
    for warning in result.get("warnings") or []:
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


def _summarize_waivers(result: dict) -> str:
    if result.get("available_candidates_considered", 0) == 0:
        return (
            "Waiver pool is empty. Ask the user to add free agents in the sidebar "
            "Waiver pool, then retry."
        )
    lines = [
        f"Target week: {result.get('target_week')}",
        f"Current optimized lineup: {result.get('current_projected_ppr', 0):.1f} PPR",
        f"Candidates considered: {result.get('available_candidates_considered')}",
        "Top adds:",
    ]
    for item in result.get("recommendations") or []:
        drop = item.get("drop_candidate")
        drop_text = (
            f"; drop {drop['player_name']} ({drop['projected_ppr']:.1f})"
            if drop
            else ""
        )
        lines.append(
            f"- {item['player_name']} ({item['position']}, {item['team']}) "
            f"{item['projected_ppr']:.1f} PPR · lineup Δ "
            f"{item.get('projected_improvement', 0):+.1f}{drop_text}"
        )
    for warning in result.get("warnings") or []:
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


def _summarize_trades(result: dict) -> str:
    proposals = result.get("mutually_beneficial_trades") or []
    if not proposals:
        warnings = result.get("warnings") or []
        if any("roster" in warning.lower() for warning in warnings) or not proposals:
            if warnings:
                return "No mutually beneficial one-for-one trades.\n" + "\n".join(
                    f"Warning: {warning}" for warning in warnings
                )
        return (
            "No mutually beneficial one-for-one trades found. Ensure the trade partner "
            "roster is filled in the sidebar."
        )
    lines = [
        f"Target week: {result.get('target_week')}",
        (
            f"Your optimized lineup {result.get('roster_a_projected_ppr', 0):.1f} PPR · "
            f"Partner {result.get('roster_b_projected_ppr', 0):.1f} PPR"
        ),
        "Mutually beneficial one-for-ones:",
    ]
    for proposal in proposals[:8]:
        give = proposal["roster_a_gives"]
        get = proposal["roster_a_receives"]
        lines.append(
            f"- You give {give['player_name']} ({give['projected_ppr']:.1f}) for "
            f"{get['player_name']} ({get['projected_ppr']:.1f}) · "
            f"you {proposal['roster_a_improvement']:+.1f}, "
            f"partner {proposal['roster_b_improvement']:+.1f}"
        )
    for warning in result.get("warnings") or []:
        lines.append(f"Warning: {warning}")
    return "\n".join(lines)


def _complete(
    client: OpenAI,
    model: str,
    fallbacks: list[str],
    messages: list[dict],
    run_tool: Callable[[str, str], str],
) -> str:
    try:
        return _complete_with_tools(client, model, fallbacks, messages, run_tool)
    except APIStatusError as exc:
        if exc.status_code not in (400, 404) or "tool" not in str(exc).lower():
            raise
        print(f"chat tools unavailable on this model: {exc.status_code}")
        completion = client.chat.completions.create(
            model=model,
            temperature=0.2,
            extra_body={"models": fallbacks, "reasoning": {"effort": "none"}},
            messages=messages,
        )
        return completion.choices[0].message.content or ""


def _complete_with_tools(
    client: OpenAI,
    model: str,
    fallbacks: list[str],
    messages: list[dict],
    run_tool: Callable[[str, str], str],
) -> str:
    for _ in range(5):
        completion = client.chat.completions.create(
            model=model,
            temperature=0.2,
            tools=CHAT_TOOLS,
            extra_body={
                "models": fallbacks,
                "reasoning": {"effort": "none"},
            },
            messages=messages,
        )
        message = completion.choices[0].message
        calls = message.tool_calls or []
        if not calls:
            return message.content or ""
        messages.append(_assistant_tool_message(message))
        for call in calls:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": run_tool(call.function.name, call.function.arguments),
                }
            )
    completion = client.chat.completions.create(
        model=model,
        temperature=0.2,
        extra_body={
            "models": fallbacks,
            "reasoning": {"effort": "none"},
        },
        messages=messages,
    )
    return completion.choices[0].message.content or ""


def _assistant_tool_message(message) -> dict:
    payload = {"role": "assistant", "content": message.content or ""}
    payload["tool_calls"] = [
        {
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.function.name,
                "arguments": call.function.arguments or "{}",
            },
        }
        for call in message.tool_calls or []
    ]
    return payload
