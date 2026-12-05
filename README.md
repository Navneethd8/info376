# ANA Personalized Fantasy Football Recommendations

ANA combines natural-language search and RAG with roster-aware Start/Sit, Waiver Wire, and one-for-one trade analysis. Search and projections run locally. Ask sends retrieved cards and roster context to OpenRouter when configured.

## Run it

Use Python 3.11 or newer. In PowerShell, from the repository root:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m app.ingest
uvicorn app.main:app --reload --port 8000
```

The first ingest downloads skill-position data from nflverse, available injury data, and an ESPN NFL news snapshot, then embeds the documents. It also reads optional Markdown reports from `backend/data/reports`. The first run downloads `all-MiniLM-L6-v2`. By default ingest indexes `SEASON` (2025) plus two earlier seasons (`HISTORY_SEASONS=2`). The earlier seasons give the projection model more training weeks. Season cards also carry draft round, pick, and rookie status from nflverse draft picks. Search uses the latest season unless a request passes `season`. To change the seasons:

```powershell
python -m app.ingest --season 2026 --history 2
```

On Windows ARM devices (such as Snapdragon PCs) running x64-emulated Python, if Polars reports `unknown feature flag: 'sse3'`, set this PowerShell-session variable before ingesting:

```powershell
$env:POLARS_SKIP_CPU_CHECK = "1"
python -m app.ingest
```

The project installs Polars' compatibility runtime; this setting skips its CPU-feature check, which does not currently recognize this ARM64 environment.

In a second terminal, from the repository root:

```powershell
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173. Search and recommendations work with no API key. To turn on generated answers in Ask, put an OpenRouter key in the repository-root `.env` file:

```bash
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_MODEL=baidu/ernie-5.5-flash-preview:free
```

Restart the API after changing `.env`.

## Recommendations

The recommendation UI uses the roster on the left:

- **Start / Sit** compares the current starters to the best projected lineup for the configured QB, RB, WR, TE, and FLEX slots.
- **Waivers** requires you to select the players that are actually available in your league. Only those selected IDs are ranked. The response includes the estimated change to your projected lineup and a possible drop candidate.
- **Trades** compares your roster with a second roster you enter. It lists one-for-one exchanges only when the projected optimized lineup improves for both sides.

The API also exposes `POST /api/start-sit`, `POST /api/waivers`, and `POST /api/trades`. All accept the existing player IDs and roster fields (`player_id`, `player_name`, `position`, `team`, and `slot`). Waivers takes `available_player_ids`; trades takes separate `roster_a` and `roster_b` arrays. Interactive API documentation is available at http://localhost:8000/docs.

The projection model reads weekly `stats.ppr` and stat fields from `backend/data/corpus.jsonl`. It creates lagged and rolling features using only games before each training target and splits historical examples by whole target weeks to establish a chronological holdout. When the earlier training partition is large enough, the serving model is refit on all observed labels (all precede the forecast week); otherwise, it falls back to the player's mean PPR over their latest three indexed games. Each response labels the prediction method and target week. Walk-forward accuracy is measured in `backend/eval` (see below).

Run backend unit tests from the repository root:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m unittest discover -s tests
```

## Try these

- `streaming tight ends with a good receiving week`
- `quarterbacks with rushing touchdowns`
- `wide receivers listed as questionable`

Filters for position, team, and week apply before ranking. Week filters keep weekly cards and leave season summaries and news out, because those documents have no week.

Drop extra `.md` files in `backend/data/reports` and run ingest again to add them to the index.

## Recommendation limitations

Recommendations are based on the weekly stats available in the local corpus, plus opponent-defense features (PPR allowed to the player's position before the target week, joined to the upcoming opponent from nflverse schedules). They do not use Vegas lines, third-party expert projections, or real-time injury feeds beyond what was snapshotted at ingest. Ask can still call Google News search for recent headlines. The forecast target is the week after the latest indexed week; a completed season can therefore yield a playoff or off-calendar target. Re-run ingest for a newer season when its data is available. A roster's league-specific scoring rules and lineup slots are not configurable yet: recommendations use the project's PPR scoring and the UI's standard slots. Waiver candidates and the trade partner's roster must be provided by the user; the app does not claim that every unowned player is available.

Ingest also writes scouting Markdown into `backend/data/reports` (position leaders, defense matchups, trend and waiver volume notes) and indexes those chunks for search/RAG.

## Evaluation

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m eval.run_all
```

This runs the retrieval metrics (P@k, MRR, nDCG over 43 labeled queries), the walk-forward projection error, and the start/sit, waiver, and trade backtest. Metrics and plots go to `backend/eval/results/`. Setup, results, and limitations are written up in `backend/eval/README.md`.

`python -m app.eval_retrieval` still runs the original 5-query named-player smoke check.

## What is stored

`backend/data/corpus.jsonl` is the shared corpus. Each line has `id`, `text`, `player_id`, `player_name`, `position`, `team`, `week`, `season`, and `doc_type` (`weekly`, `season`, `news`, or `report`). Weekly and season cards also include a `stats` object. `week` is `-1` when the document is not a single week.

Generated indexes (`corpus.jsonl`, `bm25.pkl`, `chroma/`, `index_meta.json`) are gitignored. Teammates rebuild them with ingest.
