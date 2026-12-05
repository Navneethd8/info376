import asyncio
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.config import OPENROUTER_MODEL
from app.projections import get_projections, projection_status
from app.rag import chat, generate, llm_configured
from app.recommendations import start_sit, trades, waivers
from app.retrieve import find_players, index_status, roster_documents, search


@asynccontextmanager
async def lifespan(_app: FastAPI):
    async def _warm_projections() -> None:
        try:
            await asyncio.to_thread(get_projections)
        except Exception:
            pass

    warm_task = asyncio.create_task(_warm_projections())
    try:
        yield
    finally:
        warm_task.cancel()


app = FastAPI(title="ANA Fantasy Recommendations", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RosterPlayer(BaseModel):
    player_id: str
    player_name: str
    position: str
    team: str = ""
    slot: str = "BN"

    @field_validator("player_id", "player_name", "position", "team")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("position")
    @classmethod
    def normalize_position(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("slot")
    @classmethod
    def normalize_slot(cls, value: str) -> str:
        text = value.strip().upper()
        return text if text in {"START", "BN"} else "BN"


class QueryRequest(BaseModel):
    query: str
    position: str | None = None
    team: str | None = None
    week: int | None = None
    season: int | None = None
    k: int = 8
    roster: list[RosterPlayer] = Field(default_factory=list, max_length=16)

    @field_validator("query")
    @classmethod
    def query_required(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("query is required")
        return text

    @field_validator("position", "team")
    @classmethod
    def blank_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        return text or None

    @field_validator("k")
    @classmethod
    def clamp_k(cls, value: int) -> int:
        return max(1, min(value, 20))


class WaiverRequest(BaseModel):
    roster: list[RosterPlayer] = Field(default_factory=list, max_length=16)
    available_player_ids: list[str] = Field(default_factory=list, max_length=200)
    limit: int = Field(default=10, ge=1, le=25)

    @field_validator("available_player_ids")
    @classmethod
    def clean_candidate_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class RosterRequest(BaseModel):
    roster: list[RosterPlayer] = Field(default_factory=list, max_length=16)


class TradeRequest(BaseModel):
    roster_a: list[RosterPlayer] = Field(default_factory=list, max_length=16)
    roster_b: list[RosterPlayer] = Field(default_factory=list, max_length=16)


class ChatMessage(BaseModel):
    role: str
    content: str

    @field_validator("role")
    @classmethod
    def valid_role(cls, value: str) -> str:
        role = value.strip().lower()
        if role not in {"user", "assistant"}:
            raise ValueError("role must be user or assistant")
        return role

    @field_validator("content")
    @classmethod
    def content_required(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("content is required")
        return text


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(default_factory=list, max_length=24)
    roster: list[RosterPlayer] = Field(default_factory=list, max_length=16)
    available_player_ids: list[str] = Field(default_factory=list, max_length=200)
    roster_b: list[RosterPlayer] = Field(default_factory=list, max_length=16)

    @field_validator("available_player_ids")
    @classmethod
    def clean_candidate_ids(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))

    @field_validator("messages")
    @classmethod
    def require_messages(cls, values: list[ChatMessage]) -> list[ChatMessage]:
        if not values:
            raise ValueError("messages are required")
        return values


def _run_search(body: QueryRequest) -> dict:
    try:
        return search(
            query=body.query,
            position=body.position,
            team=body.team,
            week=body.week,
            # Older seasons are indexed for projections; search the latest one unless asked.
            season=body.season if body.season is not None else index_status().get("season"),
            k=body.k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/players")
def players(q: str = "") -> dict:
    try:
        return {"players": find_players(q)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _roster_payload(body: QueryRequest) -> list[dict]:
    return [player.model_dump() for player in body.roster]


@app.get("/api/status")
def status() -> dict:
    meta = index_status()
    projections = projection_status()
    return {
        **meta,
        "llm_configured": llm_configured(),
        "model": os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL),
        "projections_ready": bool(projections.get("ready")),
        "projections": projections,
    }


@app.get("/api/projections/status")
def projections_status_route() -> dict:
    return projection_status()


@app.post("/api/projections/warm")
def warm_projections_route() -> dict:
    try:
        projections = get_projections()
        return projection_status() | {"players": len(projections)}
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/search")
def search_route(body: QueryRequest) -> dict:
    return _run_search(body)


@app.post("/api/ask")
def ask_route(body: QueryRequest) -> dict:
    found = _run_search(body)
    roster = _roster_payload(body)
    try:
        roster_docs = roster_documents([player["player_id"] for player in roster]) if roster else []
    except FileNotFoundError:
        roster_docs = []
    if not found["results"] and not roster_docs:
        return {
            **found,
            "answer": None,
            "llm_configured": llm_configured(),
            "message": "Nothing in the index matched this query. Try removing a filter or rephrasing.",
        }
    if not llm_configured():
        return {
            **found,
            "answer": None,
            "llm_configured": False,
            "message": "Add OPENROUTER_API_KEY to the repo-root .env to generate an answer. Retrieved documents are below.",
        }
    try:
        answer = generate(body.query, found["results"], roster, roster_docs)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"OpenRouter request failed: {exc}") from exc
    return {**found, "answer": answer, "llm_configured": True, "message": None}


@app.post("/api/chat")
def chat_route(body: ChatRequest) -> dict:
    if not llm_configured():
        return {
            "answer": None,
            "tool_events": [],
            "results": [],
            "llm_configured": False,
            "message": "Add OPENROUTER_API_KEY to the repo-root .env to chat with ANA.",
        }
    try:
        result = chat(
            [message.model_dump() for message in body.messages],
            roster=[player.model_dump() for player in body.roster],
            available_player_ids=body.available_player_ids,
            roster_b=[player.model_dump() for player in body.roster_b],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"OpenRouter request failed: {exc}") from exc
    return {
        **result,
        "llm_configured": True,
        "message": None,
    }


def _recommendation_error(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=str(exc))


@app.post("/api/start-sit")
def start_sit_route(body: RosterRequest) -> dict:
    try:
        roster = [player.model_dump() for player in body.roster]
        return start_sit(roster)
    except (FileNotFoundError, ValueError) as exc:
        raise _recommendation_error(exc) from exc


@app.post("/api/waivers")
def waivers_route(body: WaiverRequest) -> dict:
    try:
        roster = [player.model_dump() for player in body.roster]
        return waivers(roster, body.available_player_ids, body.limit)
    except (FileNotFoundError, ValueError) as exc:
        raise _recommendation_error(exc) from exc


@app.post("/api/trades")
def trades_route(body: TradeRequest) -> dict:
    try:
        roster_a = [player.model_dump() for player in body.roster_a]
        roster_b = [player.model_dump() for player in body.roster_b]
        return trades(roster_a, roster_b)
    except (FileNotFoundError, ValueError) as exc:
        raise _recommendation_error(exc) from exc
