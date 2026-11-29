# Handoff

Navneeth's slice of ANA is the search and RAG layer, plus a page for trying it. Aakash and Arjun still own the recommendation product around it: start/sit, trades, waivers, projection models, evaluation plots, and the final report.

## Done

- Corpus build in `backend/app/ingest.py`.
  - 2025 regular-season weekly cards for QB, RB, WR, and TE from nflverse (`nflreadpy`), with injury text when the injury file has it.
  - One season card per player, summed from those weeks.
  - A snapshot of the public ESPN NFL news feed, taken at ingest time.
  - Any `.md` files placed in `backend/data/reports` (except `README.md`).
- Local embeddings with `all-MiniLM-L6-v2`, stored in Chroma (`backend/data/chroma`).
- BM25 over the same documents (`backend/data/bm25.pkl`).
- Hybrid ranking in `backend/app/retrieve.py`: min-max normalize each list, then `0.4 * keyword + 0.6 * semantic`. Position, team, week, and season filters run before ranking.
- A small fantasy glossary expands queries (`streaming`, `boom`, `tight end`, and similar) before retrieval.
- Ask in `backend/app/rag.py` calls OpenRouter at `https://openrouter.ai/api/v1` using `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`. The prompt is limited to the retrieved documents. With no key, Ask returns the documents and says generation is off.
- HTTP API in `backend/app/main.py`:
  - `GET /api/status`
  - `POST /api/search`
  - `POST /api/ask` (same body, plus optional `roster` text)
- Test page in `frontend/` for query, filters, retrieved cards, and the answer.
- Retrieval smoke check: `python -m app.eval_retrieval` against `backend/eval/queries.jsonl`.
- Shared export: `backend/data/corpus.jsonl`, written by ingest and safe for the rest of the team to read.

Roster text is pasted into the Ask prompt only. It does not pick a lineup.

## Still to build

These are the pieces the proposal assigns beyond this search layer. Aakash and Arjun are on data collection, evaluation, and the report. The modeling below is the open product work.

- Start/sit decisions that score a user's actual roster, rather than returning similar documents.
- Trade suggestions between two rosters.
- Waiver ranking that orders available players for a roster's needs. Search can surface candidates. It does not decide the add.
- Projection models from the proposal (gradient boosting over historical stats, and any FantasyFootballAnalytics or Big Data Bowl inputs you still want). Those outputs can be written back as new documents or as fields on `corpus.jsonl`, then re-indexed.
- Content ranking for roster fit, separate from this hybrid search score.
- Evaluation plots and metrics for those recommenders. The script here only checks whether retrieval finds a named player.
- The final report, video, and a product UI beyond this test page.

## How to extend it

1. Run ingest once so `backend/data/corpus.jsonl` exists. See `README.md`.
2. Read that file for player-week and season totals (`stats` on weekly and season rows).
3. Call `POST /api/search` when a recommender needs evidence text for a player or a question.
4. Add longer scouting notes as markdown in `backend/data/reports` and re-run ingest.
5. Keep generation on OpenRouter. Swap models with `OPENROUTER_MODEL`.

A recommender can live beside this service. Search stays the retrieval step. Ranking a lineup is the next system, and it should consume this corpus rather than replace it.
