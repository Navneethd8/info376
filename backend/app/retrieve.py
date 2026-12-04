import json
import pickle
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from app.config import (
    BM25_PATH,
    BM25_WEIGHT,
    CANDIDATES,
    CHROMA_DIR,
    COLLECTION_NAME,
    CORPUS_PATH,
    INDEX_META_PATH,
    VECTOR_WEIGHT,
)
from app.embeddings import embed_texts

_PHRASES = (
    ("tight ends", "TE tight end"),
    ("tight end", "TE"),
    ("wide receivers", "WR wide receiver"),
    ("wide receiver", "WR"),
    ("running backs", "RB running back"),
    ("running back", "RB"),
    ("quarterbacks", "QB quarterback"),
    ("quarterback", "QB"),
    ("soft matchup", "favorable defense weak secondary"),
    ("smash spot", "must start strong matchup"),
    ("streaming", "waiver wire matchup favorable stream"),
    ("streamer", "waiver wire stream"),
    ("boom", "high ceiling upside touchdown"),
    ("bust", "low floor risk disappointing"),
    ("handcuff", "backup running back injury"),
    ("waiver", "available free agent add"),
    ("start", "lineup fantasy points"),
    ("sit", "bench lineup"),
)

_SHORT = {
    "qb": "quarterback",
    "rb": "running back",
    "wr": "wide receiver",
    "te": "tight end",
}

_index = None


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def expand_query(query: str) -> str:
    lowered = query.lower()
    extras = []
    matched = []
    for phrase, addition in _PHRASES:
        if phrase not in lowered:
            continue
        if any(phrase in earlier for earlier in matched):
            continue
        extras.append(addition)
        matched.append(phrase)
    for token in tokenize(query):
        addition = _SHORT.get(token)
        if addition:
            extras.append(addition)
    if not extras:
        return query
    return f"{query} {' '.join(extras)}"


def minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    low = min(values)
    high = max(values)
    if high == low:
        return {key: 1.0 for key in scores}
    return {key: (value - low) / (high - low) for key, value in scores.items()}


def fuse(
    bm25_scores: dict[str, float],
    vector_scores: dict[str, float],
    k: int,
    bm25_weight: float = BM25_WEIGHT,
    vector_weight: float = VECTOR_WEIGHT,
) -> list[dict]:
    keyword = minmax(bm25_scores)
    semantic = minmax(vector_scores)
    ranked = []
    for doc_id in set(keyword) | set(semantic):
        keyword_score = keyword.get(doc_id, 0.0)
        semantic_score = semantic.get(doc_id, 0.0)
        ranked.append(
            {
                "id": doc_id,
                "score": bm25_weight * keyword_score + vector_weight * semantic_score,
                "bm25": keyword_score,
                "vector": semantic_score,
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:k]


def _load_index():
    global _index
    if _index is not None:
        return _index
    if not CORPUS_PATH.exists() or not BM25_PATH.exists():
        raise FileNotFoundError("Search index is missing. Run python -m app.ingest first.")
    docs = {}
    by_player = defaultdict(list)
    players = {}
    with CORPUS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            doc = json.loads(line)
            docs[doc["id"]] = doc
            player_id = doc.get("player_id") or ""
            if not player_id:
                continue
            by_player[player_id].append(doc)
            known = players.get(player_id)
            if doc.get("doc_type") == "season" and (
                known is None or int(doc.get("season") or 0) >= known["season"]
            ):
                players[player_id] = {
                    "player_id": player_id,
                    "player_name": doc.get("player_name") or "",
                    "position": doc.get("position") or "",
                    "team": doc.get("team") or "",
                    "season": int(doc.get("season") or 0),
                }
    with BM25_PATH.open("rb") as handle:
        payload = pickle.load(handle)
    _index = {
        "docs": docs,
        "ids": payload["ids"],
        "bm25": BM25Okapi(payload["tokens"]),
        "players": players,
        "by_player": by_player,
    }
    return _index


def index_status() -> dict:
    if INDEX_META_PATH.exists():
        meta = json.loads(INDEX_META_PATH.read_text(encoding="utf-8"))
    else:
        meta = {"season": None, "documents": 0, "by_type": {}, "embedding_model": None}
    meta["ready"] = CORPUS_PATH.exists() and BM25_PATH.exists() and CHROMA_DIR.exists()
    return meta


def _passes(doc: dict, position: str | None, team: str | None, week: int | None, season: int | None) -> bool:
    if position and doc.get("position", "").upper() != position.upper():
        return False
    if team and doc.get("team", "").upper() != team.upper():
        return False
    if week is not None and int(doc.get("week", -1)) != int(week):
        return False
    if season is not None and int(doc.get("season", 0)) != int(season):
        return False
    return True


def _where(position: str | None, team: str | None, week: int | None, season: int | None):
    clauses = []
    if position:
        clauses.append({"position": position.upper()})
    if team:
        clauses.append({"team": team.upper()})
    if week is not None:
        clauses.append({"week": int(week)})
    if season is not None:
        clauses.append({"season": int(season)})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def _collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME)


def search(
    query: str,
    position: str | None = None,
    team: str | None = None,
    week: int | None = None,
    season: int | None = None,
    k: int = 8,
    bm25_weight: float = BM25_WEIGHT,
    vector_weight: float = VECTOR_WEIGHT,
    expand: bool = True,
) -> dict:
    """Hybrid search. Weights and `expand` exist so evaluation can compare variants."""
    expanded = expand_query(query.strip()) if expand else query.strip()
    index = _load_index()
    tokens = tokenize(expanded)
    keyword_scores: dict[str, float] = {}
    if tokens and bm25_weight > 0:
        raw_scores = index["bm25"].get_scores(tokens)
        pairs = []
        for doc_id, score in zip(index["ids"], raw_scores):
            doc = index["docs"].get(doc_id)
            if doc is None or not _passes(doc, position, team, week, season):
                continue
            if float(score) > 0:
                pairs.append((doc_id, float(score)))
        pairs.sort(key=lambda item: item[1], reverse=True)
        keyword_scores = dict(pairs[:CANDIDATES])

    vector_scores: dict[str, float] = {}
    try:
        collection = _collection()
        count = collection.count() if vector_weight > 0 else 0
        if count:
            query_kwargs = {
                "query_embeddings": embed_texts([expanded]),
                "n_results": min(CANDIDATES, count),
                "include": ["distances"],
            }
            where = _where(position, team, week, season)
            if where is not None:
                query_kwargs["where"] = where
            result = collection.query(**query_kwargs)
            ids = (result.get("ids") or [[]])[0]
            distances = (result.get("distances") or [[]])[0]
            vector_scores = {
                doc_id: 1 - float(distance) for doc_id, distance in zip(ids, distances)
            }
    except Exception as exc:
        message = str(exc).lower()
        if "does not exist" in message or "not found" in message:
            raise FileNotFoundError("Vector index is missing. Run python -m app.ingest first.") from exc
        print(f"Vector search returned no rows for this filter: {exc}")
        vector_scores = {}

    fused = fuse(keyword_scores, vector_scores, k, bm25_weight, vector_weight)
    results = []
    for item in fused:
        doc = index["docs"].get(item["id"])
        if doc is None:
            continue
        results.append({**item, **{key: doc[key] for key in doc if key != "id"}, "id": doc["id"]})
    return {"query": query, "expanded_query": expanded, "results": results}


def find_players(query: str, limit: int = 8) -> list[dict]:
    needle = query.strip().lower()
    if len(needle) < 2:
        return []
    index = _load_index()
    matches = []
    for player in index["players"].values():
        name = player["player_name"].lower()
        if needle not in name:
            continue
        rank = 0 if name.startswith(needle) else 1
        matches.append((rank, name, player))
    matches.sort(key=lambda item: (item[0], item[1]))
    return [
        {key: value for key, value in item[2].items() if key != "season"} for item in matches[:limit]
    ]


def roster_documents(player_ids: list[str]) -> list[dict]:
    """Season card plus the latest weekly card for each rostered player."""
    index = _load_index()
    chosen = []
    for player_id in player_ids:
        cards = index["by_player"].get(player_id) or []
        seasons = [doc for doc in cards if doc.get("doc_type") == "season"]
        season = max(seasons, key=lambda doc: int(doc.get("season") or 0)) if seasons else None
        weekly = [doc for doc in cards if doc.get("doc_type") == "weekly"]
        latest = (
            max(weekly, key=lambda doc: (int(doc.get("season") or 0), int(doc.get("week") or 0)))
            if weekly
            else None
        )
        for doc in (season, latest):
            if doc is None:
                continue
            chosen.append(
                {
                    "id": doc["id"],
                    "score": 1.0,
                    "bm25": 0.0,
                    "vector": 0.0,
                    "roster_context": True,
                    **{key: doc[key] for key in doc if key != "id"},
                }
            )
    return chosen
