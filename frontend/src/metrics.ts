/** Walk-forward eval numbers from backend/eval/results (2025 season). */

export const CORPUS = {
  documents: 19561,
  seasons: "2023–2025",
  weekly: 17727,
  reports: 15,
  playerWeeks: 5910,
} as const;

export const PROJECTION_MAE = [
  { id: "ana", label: "ANA gradient boosting", value: 4.48, note: "Our model" },
  { id: "season", label: "Season-to-date average", value: 4.51, note: "Local baseline" },
  { id: "rolling", label: "3-game average", value: 4.72, note: "Local baseline" },
  { id: "last", label: "Last game only", value: 5.51, note: "Local baseline" },
  {
    id: "sites",
    label: "Published major sites*",
    value: 5.9,
    note: "Public weekly range ~5.8–6.0",
    external: true,
  },
] as const;

export const START_SIT = {
  gbmPct: 89.1,
  seasonPct: 89.3,
  randomPct: 77.2,
} as const;

export const RETRIEVAL = {
  bm25Ndcg: 0.487,
  hybridNdcg: 0.508,
  semanticNdcg: 0.354,
  bm25Weight: 0.9,
  vectorWeight: 0.1,
} as const;

export const WAIVERS = {
  gbmHit: 76.7,
  gbmGain: 9.1,
} as const;

export const BENCHMARK_NOTE =
  "*Public weekly MAE (~5.8–6.0 PPR) is from a published comparison of ESPN, FantasyPros, and peers on a top-of-board player pool (early-season sample). ANA’s 4.48 is walk-forward over every skill player who played in 2025 (n = 5,910). Pools differ — treat the site band as context, not a head-to-head ranking.";
