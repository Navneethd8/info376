# ANA fantasy search

Natural-language search over NFL player cards, a news snapshot, and any markdown reports you add. Search is local. Ask sends the retrieved cards to OpenRouter.

## Run it

From `backend`, with Python 3.11 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m app.ingest
uvicorn app.main:app --reload --port 8000
```

Ingest downloads 2025 skill-position stats, injuries, and the current ESPN NFL news feed, then embeds them. The first run also downloads `all-MiniLM-L6-v2`. To index a different year:

```bash
python -m app.ingest --season 2026
```

From `frontend`:

```bash
npm install
npm run dev
```

Open http://localhost:5173. Search works with no API key. To turn on Ask, put an OpenRouter key in `backend/.env`:

```bash
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=baidu/ernie-5.5-flash-preview:free
```

Restart the API after changing `.env`.

## Try these

- `streaming tight ends with a good receiving week`
- `quarterbacks with rushing touchdowns`
- `wide receivers listed as questionable`

Filters for position, team, and week apply before ranking. Week filters keep weekly cards and leave season summaries and news out, because those documents have no week.

Drop extra `.md` files in `backend/data/reports` and run ingest again to add them to the index.

## Retrieval check

```bash
cd backend
source .venv/bin/activate
python -m app.eval_retrieval
```

That prints how often a named player shows up in the top 5 for the queries in `backend/eval/queries.jsonl`.

## What is stored

`backend/data/corpus.jsonl` is the shared corpus. Each line has `id`, `text`, `player_id`, `player_name`, `position`, `team`, `week`, `season`, and `doc_type` (`weekly`, `season`, `news`, or `report`). Weekly and season cards also include a `stats` object. `week` is `-1` when the document is not a single week.

Generated indexes (`corpus.jsonl`, `bm25.pkl`, `chroma/`, `index_meta.json`) are gitignored. Teammates rebuild them with ingest.
