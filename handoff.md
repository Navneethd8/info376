# Handoff

ANA now includes a local search/RAG layer and a roster-aware recommendation prototype. Search stays the retrieval step; the recommendation services consume the same indexed player data.

## Implemented

- Corpus build in `backend/app/ingest.py`: regular-season weekly cards for QB, RB, WR, and TE from nflverse (2025 plus 2023–2024 history by default), season summaries with draft and rookie info, available injury data, an ESPN news snapshot, and optional Markdown reports.
- Local `all-MiniLM-L6-v2` embeddings in Chroma and BM25 over the shared corpus.
- Hybrid retrieval, metadata filters, and fantasy terminology expansion in `backend/app/retrieve.py`.
- OpenRouter RAG with roster context and an optional local Google News RSS tool.
- Gradient-boosted PPR projection using lagged and rolling weekly stats plus opponent-defense features (PPR allowed to the player's position before the target week) in `backend/app/projections.py`, with a recent-three-game rolling-average fallback. Upcoming opponents come from nflverse schedules.
- Auto-generated scouting reports in `backend/data/reports` (position, defense matchups, trends, waiver volume) built during ingest and indexed for RAG.
- Start/Sit optimization over the UI's QB, RB, WR, TE, and FLEX slots.
- Waiver candidate ranking from an explicitly supplied available-player pool; unowned players are not automatically assumed available.
- One-for-one trade analysis that only returns exchanges with a positive optimized-lineup improvement for both rosters.
- FastAPI endpoints for search, Ask, player lookup, status, Start/Sit, Waivers, and Trades.
- React UI with a multi-turn Chat coach (tools for corpus search, Start/Sit, Waivers, Trades, and news), plus manual Start / Sit, Waivers, and Trades tabs and roster controls. Landing page summarizes eval metrics before entering the recommender.
- Evaluation suite in `backend/eval`: retrieval metrics on 43 rule-labeled queries, walk-forward projection error against baselines, and a simulated-league backtest of start/sit, waivers, and trades.
- Unit tests in `backend/tests` for projection feature timing, the fallback and gradient-boosting model, recommendations, and API routes.

## Known limitations and remaining work

- The projection target is the week after the latest indexed week. It uses historical PPR, box-score, and defense-allowed features for the scheduled opponent, but not Vegas lines, current injury reports, or third-party expert projection data.
- The model uses the project's PPR formula and standard lineup slots. League-specific scoring, lineup rules, roster sizes, and transaction rules are not configurable.
- Waiver candidates and the second manager's roster must be entered by the user; the app does not connect to fantasy league platforms.
- The corpus currently comes from the configured nflverse season plus news and optional reports. FantasyFootballAnalytics and Big Data Bowl data are not integrated.
- The final report and presentation/video deliverables are not included. Evaluation is in `backend/eval` (see `backend/eval/README.md`). Hybrid retrieval is weighted 0.9 BM25 / 0.1 semantic after a weight sweep; the GBM only narrowly beats a season-average baseline; suggested trades rarely help both sides.

## How to extend it

1. Follow `README.md` to build the local corpus and indexes.
2. Run backend unit tests from `backend` with `python -m unittest discover -s tests`.
3. Use `POST /api/start-sit`, `POST /api/waivers`, and `POST /api/trades` for roster recommendation workflows; see `http://localhost:8000/docs` for schemas.
4. Add Markdown scouting notes to `backend/data/reports` and re-run ingest to index them for search and RAG.
5. To improve projections, add historical/future features with strict temporal boundaries and evaluate them using a chronological holdout before using them for recommendations.
