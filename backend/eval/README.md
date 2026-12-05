# Evaluation

Three evaluations, one per part of the system. Each writes JSON metrics and PNG plots to `results/`.

```bash
cd backend
source .venv/bin/activate
python -m app.ingest            # 2025 plus 2023-2024 history (HISTORY_SEASONS=2)
python -m eval.run_all          # all of the below, about 3 minutes
```

Or one at a time: `python -m eval.eval_retrieval`, `python -m eval.eval_projections`,
`python -m eval.eval_recommendations [--strict] [--leagues N]`.

If the Hugging Face hub is unreachable, prefix with `HF_HUB_OFFLINE=1` to use the cached embedding model.

## 1. Search (retrieval)

**Setup.** 43 queries in `retrieval_queries.jsonl`: 15 named-player, 22 stat/attribute, 6 with UI filters.
Relevance is a rule over the 2025 corpus (for example: QB cards with `rushing_tds >= 1`), so labels are
reproducible and not hand-picked per result. Metrics at k = 10, binary relevance. Four systems share
the production `search()` code and differ only in weights and query expansion.

| System | P@5 | P@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 only | 0.451 | 0.435 | 0.508 | 0.487 |
| Semantic only | 0.326 | 0.305 | 0.447 | 0.354 |
| Hybrid, no expansion | 0.437 | 0.423 | 0.493 | 0.485 |
| Hybrid (ANA, 0.9 BM25 / 0.1 semantic) | **0.461** | **0.449** | **0.530** | **0.508** |

Weights come from `app.config` (`BM25_WEIGHT` / `VECTOR_WEIGHT`).

**Findings**
- A weight sweep peaks at **0.9 BM25 / 0.1 semantic**. Production uses that split; hybrid now beats BM25-only (nDCG 0.508 vs 0.487) and the old 0.4/0.6 mix (~0.427).
- Query expansion helps the hybrid on this corpus.
- Named-player queries are easy for every system (nDCG ≈ 0.79–0.82).
- Stat/attribute queries are hard. Semantic search scores poorly because MiniLM embeddings do not
  represent numbers like "10 targets" or "over 100 yards"; BM25 carries most of the signal.
- Failure cases: season-summary questions return weekly cards instead of the season card, and numeric
  thresholds ("over 30 points", "1000 rushing yards") get nDCG 0. Structured filters on `stats` would
  fix these better than any re-weighting.

Plots: `retrieval_metrics.png`, `retrieval_by_query_type.png`, `retrieval_weight_sweep.png`.

## 2. Projections

**Setup.** Walk-forward over 2025 weeks 1–18. For week W the gradient-boosting model is trained only
on games before W (2023, 2024, and 2025 weeks < W), using the same features and hyperparameters as
`app/projections.py`. 5,910 player-weeks in which the player actually played.

| Method | MAE | RMSE | R² | Spearman (within position-week) |
|---|---|---|---|---|
| Gradient boosting (ANA) | **4.48** | **6.20** | **0.388** | **0.589** |
| Season-to-date average | 4.51 | 6.44 | 0.340 | 0.581 |
| 3-game average | 4.72 | 6.70 | 0.286 | 0.562 |
| Last game | 5.51 | 8.07 | −0.035 | 0.487 |

**Findings**
- Gradient boosting has the best error and ranking overall, but its lead over a season-to-date average
  is small (0.03 MAE). It wins clearly at QB and WR. The season average is slightly better at RB and TE.
- The model leans almost entirely on `ppr_mean_5` (≈ 80% of importance). It behaves like a learned,
  shrunk average, so it under-predicts boom weeks (`projection_scatter.png`).
- QB is the hardest position (MAE 6.7).

Plots: `projection_mae_by_position.png`, `projection_mae_by_week.png`, `projection_scatter.png`,
`projection_feature_importance.png`.

## 3. Recommendations (backtest)

**Setup.** 5 simulated 12-team leagues (60 rosters of 2 QB / 5 RB / 5 WR / 2 TE) drafted from 2024 PPR
totals with noise. Each 2025 week, the product's own `start_sit`, `waivers`, and `trades` functions run
on walk-forward projections, and outcomes are actual PPR points. By default only players who played
that week are offered ("active" mode, as if the manager knows byes and players ruled out). `--strict`
offers everyone.

**Start/Sit**, actual points as a share of the best possible lineup in hindsight:

| Lineup chosen by | Active mode | Strict mode |
|---|---|---|
| Gradient boosting (ANA) | 89.0% | **77.0%** |
| Season-to-date average | **89.3%** | 75.2% |
| 3-game average | 88.6% | 75.3% |
| Last game | 85.9% | 73.8% |
| Random valid lineup | 77.2% | 58.9% |

- The product's Start/Sit recovers about 89% of the hindsight-optimal score, 12 points above random.
- In active mode the averages pick the same lineup as the GBM about half the time, and the season
  average edges it out by 0.3 points per week.
- In strict mode the GBM wins by about 1.8 points per week. It uses `weeks_since_last_game`, so it
  marks down players who have been out, and the plain averages cannot do that.

**Waivers.** The top suggested add/drop raised the actual starting-lineup score in 77% of team-weeks
(GBM), by +9.3 points on average. Season-average projections did better (+11.2, 82% hit rate), and
the hindsight-best add was worth +24.2. GBM projections are compressed toward the mean, which
undervalues breakout free agents.

**Trades.** For each team pair, the top "both sides improve" trade was scored on the next 4 weeks of
actual lineups. Only 15% of suggested trades actually helped both sides. The mean realized gain per
side was about 0 (−0.1 points per week) against +1.4 projected. One-week projections are too noisy to
justify trades, and the trade tool needs a rest-of-season projection.

Plots: `startsit_pct_optimal.png`, `startsit_gbm_vs_season_avg_by_week.png`, `waiver_gain.png`,
`trade_projected_vs_realized.png`.

## Limitations

- Retrieval labels come from rules over the corpus. A result that is useful but outside the rule
  counts as a miss.
- The backtest uses simulated leagues and active-only rosters, and the draft board uses players who
  appear in 2025. These choices apply equally to every method being compared.
- Projections have no opponent-defense, Vegas, or injury-report features. Players who did not play are
  excluded from the error metrics.
- Expert-consensus projections (FantasyPros or FantasyFootballAnalytics) were not compared, because
  no historical weekly snapshot was available through nflverse.
