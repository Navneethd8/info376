import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.config import OPENROUTER_MODEL
from app.rag import generate, llm_configured
from app.retrieve import find_players, index_status, roster_documents, search

app = FastAPI(title="ANA Fantasy Search")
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


def _run_search(body: QueryRequest) -> dict:
    try:
        return search(
            query=body.query,
            position=body.position,
            team=body.team,
            week=body.week,
            season=body.season,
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
    return {
        **meta,
        "llm_configured": llm_configured(),
        "model": os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL),
    }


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
