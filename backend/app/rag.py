import json
import os

from openai import APIStatusError, OpenAI

from app.config import OPENROUTER_BASE_URL, OPENROUTER_MODEL
from app.websearch import web_search

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the public web for recent NFL news and reports. "
            "Use this when the roster documents and retrieved stats do not "
            "cover an injury, a news item, or a matchup narrative. "
            "The search runs locally and is not an OpenRouter search."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A short web query, such as a player name plus injury or news.",
                }
            },
            "required": ["query"],
        },
    },
}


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


def generate(
    query: str,
    results: list[dict],
    roster: list[dict] | None = None,
    roster_docs: list[dict] | None = None,
) -> str:
    key = os.getenv("OPENROUTER_API_KEY", "")
    client = OpenAI(
        api_key=key,
        base_url=OPENROUTER_BASE_URL,
        timeout=90.0,
        default_headers={
            "HTTP-Referer": "http://localhost:5173",
            "X-Title": "ANA Fantasy Search",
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
    messages = [
        {
            "role": "system",
            "content": (
                "You are a fantasy football research assistant. The roster is the "
                "user's own team. Use it when the question is about their lineup, "
                "waivers, or trades. Retrieved documents are an unfiltered search "
                "and many of them will be irrelevant. Ignore those. Use only the "
                "documents that clearly support the answer, and prefer the roster "
                "documents when the question is about the user's team. Call web_search "
                "only for recent news, injuries, or reports that those documents do not "
                "contain. When you use a web result, name the source. Do not mention "
                "scores or documents you discarded. Name the player and week when a "
                "document you used has them. When the useful evidence does not support "
                "a firm answer, say the evidence is thin and what is missing. Do not "
                "invent stats, injuries, or matchups."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Roster:\n{_roster_text(roster)}\n\n"
                f"Roster documents:\n{_context(roster_docs or []) or 'None.'}\n\n"
                f"Question:\n{query}\n\n"
                f"Retrieved documents:\n{_context(results) or 'None.'}"
            ),
        },
    ]
    return _complete(client, model, fallbacks, messages).strip()


def _complete(client: OpenAI, model: str, fallbacks: list[str], messages: list[dict]) -> str:
    try:
        return _complete_with_tools(client, model, fallbacks, messages)
    except APIStatusError as exc:
        if exc.status_code not in (400, 404) or "tool" not in str(exc).lower():
            raise
        print(f"web_search unavailable on this model: {exc.status_code}")
        completion = client.chat.completions.create(
            model=model,
            temperature=0.2,
            extra_body={"models": fallbacks, "reasoning": {"effort": "none"}},
            messages=messages,
        )
        return completion.choices[0].message.content or ""


def _complete_with_tools(client: OpenAI, model: str, fallbacks: list[str], messages: list[dict]) -> str:
    for _ in range(2):
        completion = client.chat.completions.create(
            model=model,
            temperature=0.2,
            tools=[WEB_SEARCH_TOOL],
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
                    "content": _run_tool(call.function.name, call.function.arguments),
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


def _run_tool(name: str, arguments: str) -> str:
    if name != "web_search":
        return "Unknown tool."
    try:
        payload = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        payload = {"query": arguments}
    query = str(payload.get("query") or "")
    print(f"web_search: {query[:120]}")
    return web_search(query)
