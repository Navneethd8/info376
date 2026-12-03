import { useEffect, useState } from "react";

type Status = {
  ready?: boolean;
  documents?: number;
  season?: number | null;
  by_type?: Record<string, number>;
  llm_configured?: boolean;
  model?: string;
};

type Hit = {
  id: string;
  text: string;
  score: number;
  bm25: number;
  vector: number;
  player_name?: string;
  position?: string;
  team?: string;
  week?: number;
  season?: number;
  doc_type?: string;
};

type SearchResponse = {
  query: string;
  expanded_query: string;
  results: Hit[];
  answer?: string | null;
  message?: string | null;
};

type RecommendationPlayer = {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  projected_ppr: number;
  method: string;
};

type LineupSlot = {
  slot: string;
  player: RecommendationPlayer | null;
};

type StartSitResponse = {
  target_week: number | null;
  current_lineup: { projected_ppr: number; slots: LineupSlot[] };
  recommended_lineup: { projected_ppr: number; slots: LineupSlot[] };
  projected_improvement: number;
  moves: { start: RecommendationPlayer; sit: RecommendationPlayer | null }[];
  warnings: string[];
};

type WaiverRecommendation = RecommendationPlayer & {
  position_need: number;
  projected_improvement: number;
  drop_candidate: RecommendationPlayer | null;
  points_above_drop: number | null;
  recommended: boolean;
};

type WaiverResponse = {
  target_week: number | null;
  current_projected_ppr: number;
  available_candidates_considered: number;
  recommendations: WaiverRecommendation[];
  warnings: string[];
};

type TradeProposal = {
  roster_a_gives: RecommendationPlayer;
  roster_a_receives: RecommendationPlayer;
  roster_a_before_ppr: number;
  roster_a_after_ppr: number;
  roster_a_improvement: number;
  roster_b_before_ppr: number;
  roster_b_after_ppr: number;
  roster_b_improvement: number;
};

type TradeResponse = {
  target_week: number | null;
  roster_a_projected_ppr: number;
  roster_b_projected_ppr: number;
  mutually_beneficial_trades: TradeProposal[];
  warnings: string[];
};

type RosterPlayer = {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  slot: "START" | "BN";
  slotId: string;
};

type DirectoryPlayer = Omit<RosterPlayer, "slot" | "slotId">;
type Tab = "search" | "start-sit" | "waivers" | "trades";

const ROSTER_KEY = "ana-roster-v2";

const SLOTS = [
  { id: "QB", label: "QB", accepts: ["QB"] },
  { id: "RB1", label: "RB", accepts: ["RB"] },
  { id: "RB2", label: "RB", accepts: ["RB"] },
  { id: "WR1", label: "WR", accepts: ["WR"] },
  { id: "WR2", label: "WR", accepts: ["WR"] },
  { id: "TE", label: "TE", accepts: ["TE"] },
  { id: "FLEX", label: "FLEX", accepts: ["RB", "WR", "TE"] },
] as const;

const BENCH_LIMIT = 6;

const SAMPLE_ROSTER: RosterPlayer[] = [
  { slotId: "QB", slot: "START", player_id: "00-0034857", player_name: "Josh Allen", position: "QB", team: "BUF" },
  { slotId: "RB1", slot: "START", player_id: "00-0038542", player_name: "Bijan Robinson", position: "RB", team: "ATL" },
  { slotId: "RB2", slot: "START", player_id: "00-0032764", player_name: "Derrick Henry", position: "RB", team: "BAL" },
  { slotId: "WR1", slot: "START", player_id: "00-0036900", player_name: "Ja'Marr Chase", position: "WR", team: "CIN" },
  { slotId: "WR2", slot: "START", player_id: "00-0039075", player_name: "Puka Nacua", position: "WR", team: "LA" },
  { slotId: "TE", slot: "START", player_id: "00-0039338", player_name: "Brock Bowers", position: "TE", team: "LV" },
  { slotId: "FLEX", slot: "START", player_id: "00-0036963", player_name: "Amon-Ra St. Brown", position: "WR", team: "DET" },
  { slotId: "BN", slot: "BN", player_id: "00-0034796", player_name: "Lamar Jackson", position: "QB", team: "BAL" },
  { slotId: "BN", slot: "BN", player_id: "00-0034844", player_name: "Saquon Barkley", position: "RB", team: "PHI" },
  { slotId: "BN", slot: "BN", player_id: "00-0036322", player_name: "Justin Jefferson", position: "WR", team: "MIN" },
  { slotId: "BN", slot: "BN", player_id: "00-0030506", player_name: "Travis Kelce", position: "TE", team: "KC" },
];

const EXAMPLES = [
  "streaming tight ends with a good receiving week",
  "quarterbacks with rushing touchdowns",
  "wide receivers listed as questionable",
];

function usePlayerSuggestions(query: string): DirectoryPlayer[] {
  const [suggestions, setSuggestions] = useState<DirectoryPlayer[]>([]);
  useEffect(() => {
    const needle = query.trim();
    if (needle.length < 2) {
      setSuggestions([]);
      return;
    }
    const timer = window.setTimeout(() => {
      fetch(`/api/players?q=${encodeURIComponent(needle)}`)
        .then((response) => response.json())
        .then((body) => setSuggestions(body.players || []))
        .catch(() => setSuggestions([]));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [query]);
  return suggestions;
}

function rosterPayload(roster: RosterPlayer[]) {
  return roster.map(({ player_id, player_name, position, team, slot }) => ({
    player_id,
    player_name,
    position,
    team,
    slot,
  }));
}

function formatPpr(value: number): string {
  return `${value.toFixed(1)} PPR`;
}

function RecommendationsLineup({ slots }: { slots: LineupSlot[] }) {
  return (
    <div className="lineup">
      {slots.map(({ slot, player }) => (
        <div key={slot} className="line">
          <span className="line-hit">
            <span className="pos">{slot}</span>
            <span className={player ? "who" : "who open"}>
              {player ? player.player_name : "Open"}
            </span>
            <span className="club">{player ? formatPpr(player.projected_ppr) : ""}</span>
          </span>
        </div>
      ))}
    </div>
  );
}

function openSlot(position: string, roster: RosterPlayer[]): string | null {
  const taken = new Set(roster.filter((player) => player.slot === "START").map((player) => player.slotId));
  const slot = SLOTS.find(
    (item) => !taken.has(item.id) && (item.accepts as readonly string[]).includes(position),
  );
  return slot?.id ?? null;
}

function normalizeRoster(players: RosterPlayer[]): RosterPlayer[] {
  const taken = new Set<string>();
  const seen = new Set<string>();
  const starters: RosterPlayer[] = [];
  const bench: RosterPlayer[] = [];
  for (const player of players) {
    if (!player?.player_id || !player.player_name || seen.has(player.player_id)) continue;
    seen.add(player.player_id);
    const slot = SLOTS.find((item) => item.id === player.slotId);
    const fits =
      slot &&
      !taken.has(slot.id) &&
      (slot.accepts as readonly string[]).includes(player.position);
    if (fits && slot) {
      taken.add(slot.id);
      starters.push({ ...player, slot: "START", slotId: slot.id });
    } else if (bench.length < BENCH_LIMIT) {
      bench.push({ ...player, slot: "BN", slotId: "BN" });
    }
  }
  return [...starters, ...bench];
}

function loadRoster(): RosterPlayer[] {
  try {
    const raw = localStorage.getItem(ROSTER_KEY);
    if (raw === null) return SAMPLE_ROSTER;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return SAMPLE_ROSTER;
    return normalizeRoster(parsed);
  } catch {
    return SAMPLE_ROSTER;
  }
}

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [query, setQuery] = useState(EXAMPLES[0]);
  const [roster, setRoster] = useState<RosterPlayer[]>(loadRoster);
  const [playerQuery, setPlayerQuery] = useState("");
  const suggestions = usePlayerSuggestions(playerQuery);
  const [activeTab, setActiveTab] = useState<Tab>("search");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [payload, setPayload] = useState<SearchResponse | null>(null);
  const [featureBusy, setFeatureBusy] = useState(false);
  const [featureError, setFeatureError] = useState("");
  const [startSitResult, setStartSitResult] = useState<StartSitResponse | null>(null);
  const [waiverResult, setWaiverResult] = useState<WaiverResponse | null>(null);
  const [tradeResult, setTradeResult] = useState<TradeResponse | null>(null);
  const [waiverQuery, setWaiverQuery] = useState("");
  const waiverSuggestions = usePlayerSuggestions(waiverQuery);
  const [availablePlayers, setAvailablePlayers] = useState<DirectoryPlayer[]>([]);
  const [opponentQuery, setOpponentQuery] = useState("");
  const opponentSuggestions = usePlayerSuggestions(opponentQuery);
  const [opponentRoster, setOpponentRoster] = useState<RosterPlayer[]>([]);

  useEffect(() => {
    fetch("/api/status")
      .then((response) => response.json())
      .then(setStatus)
      .catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    localStorage.setItem(ROSTER_KEY, JSON.stringify(roster));
  }, [roster]);

  function addToLineup(player: DirectoryPlayer) {
    setRoster((current) => {
      if (current.some((item) => item.player_id === player.player_id)) return current;
      const slotId = openSlot(player.position, current);
      if (!slotId) return current;
      return [...current, { ...player, slot: "START", slotId }];
    });
    setPlayerQuery("");
  }

  function addToBench(player: DirectoryPlayer) {
    setRoster((current) => {
      if (current.some((item) => item.player_id === player.player_id)) return current;
      if (current.filter((item) => item.slot === "BN").length >= BENCH_LIMIT) return current;
      return [...current, { ...player, slot: "BN", slotId: "BN" }];
    });
    setPlayerQuery("");
  }

  function removePlayer(playerId: string) {
    setRoster((current) => current.filter((player) => player.player_id !== playerId));
  }

  function addAvailablePlayer(player: DirectoryPlayer) {
    setAvailablePlayers((current) =>
      current.some((item) => item.player_id === player.player_id) ? current : [...current, player],
    );
    setWaiverQuery("");
  }

  function addOpponentPlayer(player: DirectoryPlayer) {
    setOpponentRoster((current) => {
      if (current.length >= 16 || current.some((item) => item.player_id === player.player_id)) {
        return current;
      }
      return [...current, { ...player, slot: "BN", slotId: "BN" }];
    });
    setOpponentQuery("");
  }

  async function ask(nextQuery = query) {
    const text = nextQuery.trim();
    if (!text) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: text, roster: rosterPayload(roster) }),
      });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(body.detail || "Request failed");
      }
      setPayload(body);
    } catch (err) {
      setPayload(null);
      setError(err instanceof Error ? err.message : "Request failed");
    } finally {
      setBusy(false);
    }
  }

  async function runStartSit() {
    setFeatureBusy(true);
    setFeatureError("");
    try {
      const response = await fetch("/api/start-sit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ roster: rosterPayload(roster) }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Start/Sit request failed");
      setStartSitResult(body);
    } catch (err) {
      setStartSitResult(null);
      setFeatureError(err instanceof Error ? err.message : "Start/Sit request failed");
    } finally {
      setFeatureBusy(false);
    }
  }

  async function runWaivers() {
    setFeatureBusy(true);
    setFeatureError("");
    try {
      const response = await fetch("/api/waivers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          roster: rosterPayload(roster),
          available_player_ids: availablePlayers.map((player) => player.player_id),
        }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Waiver request failed");
      setWaiverResult(body);
    } catch (err) {
      setWaiverResult(null);
      setFeatureError(err instanceof Error ? err.message : "Waiver request failed");
    } finally {
      setFeatureBusy(false);
    }
  }

  async function runTrades() {
    setFeatureBusy(true);
    setFeatureError("");
    try {
      const response = await fetch("/api/trades", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          roster_a: rosterPayload(roster),
          roster_b: rosterPayload(opponentRoster),
        }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.detail || "Trade request failed");
      setTradeResult(body);
    } catch (err) {
      setTradeResult(null);
      setFeatureError(err instanceof Error ? err.message : "Trade request failed");
    } finally {
      setFeatureBusy(false);
    }
  }

  const bench = roster.filter((player) => player.slot !== "START");
  const starters = roster.filter((player) => player.slot === "START").length;

  return (
    <main className="app">
      <header className="masthead">
        <div>
          <p className="kicker">ANA · fantasy research</p>
          <h1>Fantasy recommendations</h1>
        </div>
        <div className="status">
          <span className={status?.ready ? "chip good" : "chip"}>
            {status?.ready ? `${status.documents ?? 0} docs` : "index not built"}
          </span>
          <span className="chip">season {status?.season ?? "—"}</span>
          <span className={roster.length ? "chip good" : "chip"}>
            {roster.length ? `${roster.length} on roster` : "no roster"}
          </span>
          <span className={status?.llm_configured ? "chip good" : "chip"}>
            {status?.llm_configured ? status.model : "OpenRouter off"}
          </span>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <section className="roster">
            <div className="roster-head">
              <p className="meta">Roster</p>
              <span className="roster-actions">
                <button type="button" onClick={() => setRoster(SAMPLE_ROSTER)}>
                  Sample
                </button>
                <button type="button" onClick={() => setRoster([])}>
                  Clear
                </button>
              </span>
            </div>
            <label>
              Add player
              <input
                value={playerQuery}
                onChange={(event) => setPlayerQuery(event.target.value)}
                placeholder="Search a name"
              />
            </label>
            {suggestions.length > 0 && (
              <div className="lineup">
                {suggestions.map((player) => {
                  const owned = roster.some((item) => item.player_id === player.player_id);
                  const canStart = !owned && openSlot(player.position, roster) !== null;
                  const canBench = !owned && bench.length < BENCH_LIMIT;
                  return (
                    <div key={player.player_id} className="line">
                      <span className="line-hit">
                        <span className="pos">{player.position}</span>
                        <span className="who">{player.player_name}</span>
                        <span className="club">{player.team}</span>
                      </span>
                      {owned ? (
                        <span className="club">In</span>
                      ) : (
                        <span className="picks">
                          <button
                            type="button"
                            className="pick"
                            disabled={!canStart}
                            onClick={() => addToLineup(player)}
                          >
                            Lineup
                          </button>
                          <button
                            type="button"
                            className="pick"
                            disabled={!canBench}
                            onClick={() => addToBench(player)}
                          >
                            Bench
                          </button>
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
            <div className="roster-head">
              <p className="meta">Lineup {starters}/{SLOTS.length}</p>
            </div>
            <div className="lineup">
              {SLOTS.map((slot) => {
                const player = roster.find((item) => item.slotId === slot.id);
                return (
                  <div key={slot.id} className="line">
                    <span className="line-hit">
                      <span className="pos">{slot.label}</span>
                      <span className={player ? "who" : "who open"}>
                        {player ? player.player_name : "Open"}
                      </span>
                      <span className="club">{player?.team || ""}</span>
                    </span>
                    {player && (
                      <button
                        type="button"
                        className="x"
                        onClick={() => removePlayer(player.player_id)}
                        aria-label={`Remove ${player.player_name}`}
                      >
                        ×
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
            <div className="roster-head">
              <p className="meta">Bench {bench.length}/{BENCH_LIMIT}</p>
            </div>
            <div className="bench">
              {bench.map((player) => (
                <div key={player.player_id} className="line">
                  <span className="line-hit">
                    <span className="pos">{player.position}</span>
                    <span className="who">{player.player_name}</span>
                    <span className="club">{player.team}</span>
                  </span>
                  <button
                    type="button"
                    className="x"
                    onClick={() => removePlayer(player.player_id)}
                    aria-label={`Remove ${player.player_name}`}
                  >
                    ×
                  </button>
                </div>
              ))}
            </div>
          </section>
        </aside>
        <section className="panel ask-column">
          <nav className="tabs" aria-label="Recommendation tools">
            {(
              [
                ["search", "Search & Ask"],
                ["start-sit", "Start / Sit"],
                ["waivers", "Waivers"],
                ["trades", "Trades"],
              ] as const
            ).map(([tab, label]) => (
              <button
                key={tab}
                type="button"
                className={activeTab === tab ? "tab active" : "tab"}
                aria-pressed={activeTab === tab}
                onClick={() => {
                  setActiveTab(tab);
                  setFeatureError("");
                }}
              >
                {label}
              </button>
            ))}
          </nav>

          {activeTab === "search" && (
            <>
              <label>
                Question
                <input
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") ask();
                  }}
                />
              </label>
              <div className="actions">
                <button disabled={busy || !query.trim()} onClick={() => ask()}>
                  {busy ? "Asking..." : "Ask"}
                </button>
              </div>
              <div className="examples">
                {EXAMPLES.map((example) => (
                  <button
                    key={example}
                    type="button"
                    onClick={() => {
                      setQuery(example);
                      ask(example);
                    }}
                  >
                    {example}
                  </button>
                ))}
              </div>
              {status && status.ready === false && (
                <p className="callout">
                  Build the index from backend with python -m app.ingest, then refresh.
                </p>
              )}
              {error && <p className="callout">{error}</p>}
              {payload?.message && <div className="note"><p>{payload.message}</p></div>}
              {payload?.answer && (
                <article className="answer">
                  <p>{payload.answer}</p>
                </article>
              )}
              {payload && payload.results.length > 0 && (
                <div className="results">
                  <p className="meta">Retrieved evidence · expanded query: {payload.expanded_query}</p>
                  {payload.results.map((hit) => (
                    <article key={hit.id} className="card">
                      <p className="meta">
                        {hit.player_name || hit.doc_type} · {hit.position || "—"} · {hit.team || "—"}
                        {hit.week && hit.week > 0 ? ` · week ${hit.week}` : ""}
                      </p>
                      <p>{hit.text}</p>
                    </article>
                  ))}
                </div>
              )}
            </>
          )}

          {activeTab === "start-sit" && (
            <>
              <p className="meta">
                Optimizes the roster against QB, RB, WR, TE, and FLEX slots using projected PPR.
              </p>
              <div className="actions">
                <button disabled={featureBusy || roster.length === 0} onClick={runStartSit}>
                  {featureBusy ? "Calculating..." : "Optimize lineup"}
                </button>
              </div>
              {featureError && <p className="callout">{featureError}</p>}
              {startSitResult && (
                <>
                  <div className="note">
                    <p>
                      Week {startSitResult.target_week ?? "—"} · Current{" "}
                      {formatPpr(startSitResult.current_lineup.projected_ppr)} · Recommended{" "}
                      {formatPpr(startSitResult.recommended_lineup.projected_ppr)} · Change{" "}
                      {formatPpr(startSitResult.projected_improvement)}
                    </p>
                  </div>
                  <h2>Recommended lineup</h2>
                  <RecommendationsLineup slots={startSitResult.recommended_lineup.slots} />
                  {startSitResult.moves.length > 0 ? (
                    <div className="results">
                      <h2>Suggested changes</h2>
                      {startSitResult.moves.map((move) => (
                        <article key={move.start.player_id} className="card">
                          <p>
                            Start <strong>{move.start.player_name}</strong> ({formatPpr(move.start.projected_ppr)})
                            {move.sit
                              ? ` instead of ${move.sit.player_name} (${formatPpr(move.sit.projected_ppr)})`
                              : ""}
                          </p>
                        </article>
                      ))}
                    </div>
                  ) : (
                    <p className="note">Your current starters already form the highest-projected lineup.</p>
                  )}
                  {startSitResult.warnings.map((warning) => (
                    <p key={warning} className="callout">{warning}</p>
                  ))}
                </>
              )}
            </>
          )}

          {activeTab === "waivers" && (
            <>
              <p className="meta">
                Select only players confirmed available in your league; unselected players are not considered.
              </p>
              <label>
                Search available players
                <input
                  value={waiverQuery}
                  onChange={(event) => setWaiverQuery(event.target.value)}
                  placeholder="Search a name"
                />
              </label>
              {waiverSuggestions.length > 0 && (
                <div className="lineup">
                  {waiverSuggestions.map((player) => {
                    const selected = availablePlayers.some((item) => item.player_id === player.player_id);
                    const owned = roster.some((item) => item.player_id === player.player_id);
                    return (
                      <div key={player.player_id} className="line">
                        <span className="line-hit">
                          <span className="pos">{player.position}</span>
                          <span className="who">{player.player_name}</span>
                          <span className="club">{player.team}</span>
                        </span>
                        <button
                          type="button"
                          className="pick"
                          disabled={selected || owned}
                          onClick={() => addAvailablePlayer(player)}
                        >
                          {owned ? "Rostered" : selected ? "Selected" : "Available"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
              <div className="roster-head">
                <p className="meta">League-available pool · {availablePlayers.length}</p>
                <button type="button" onClick={() => setAvailablePlayers([])}>Clear pool</button>
              </div>
              <div className="lineup">
                {availablePlayers.map((player) => (
                  <div key={player.player_id} className="line">
                    <span className="line-hit">
                      <span className="pos">{player.position}</span>
                      <span className="who">{player.player_name}</span>
                      <span className="club">{player.team}</span>
                    </span>
                    <button
                      type="button"
                      className="x"
                      onClick={() =>
                        setAvailablePlayers((current) =>
                          current.filter((item) => item.player_id !== player.player_id),
                        )
                      }
                      aria-label={`Remove ${player.player_name} from available players`}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
              <div className="actions">
                <button
                  disabled={featureBusy || availablePlayers.length === 0}
                  onClick={runWaivers}
                >
                  {featureBusy ? "Ranking..." : "Rank selected players"}
                </button>
              </div>
              {featureError && <p className="callout">{featureError}</p>}
              {waiverResult && (
                <>
                  <p className="meta">
                    Week {waiverResult.target_week ?? "—"} · {waiverResult.available_candidates_considered} selected
                    candidates · Current lineup {formatPpr(waiverResult.current_projected_ppr)}
                  </p>
                  <div className="results">
                    {waiverResult.recommendations.map((item) => (
                      <article key={item.player_id} className="card">
                        <p className="meta">
                          {item.player_name} · {item.position} · {item.team} · Projected{" "}
                          {formatPpr(item.projected_ppr)}
                        </p>
                        <p>
                          {item.recommended
                            ? `Estimated lineup gain: ${formatPpr(item.projected_improvement)}`
                            : "No positive lineup gain identified"}
                          {item.position_need > 0 ? ` · Position need: ${item.position_need}` : ""}
                          {item.drop_candidate
                            ? ` · Consider replacing ${item.drop_candidate.player_name}`
                            : ""}
                        </p>
                      </article>
                    ))}
                  </div>
                  {waiverResult.warnings.map((warning) => (
                    <p key={warning} className="callout">{warning}</p>
                  ))}
                </>
              )}
            </>
          )}

          {activeTab === "trades" && (
            <>
              <p className="meta">
                Add the other manager’s actual roster. Only one-for-one trades that improve both optimized
                lineups are shown.
              </p>
              <label>
                Search other manager’s roster
                <input
                  value={opponentQuery}
                  onChange={(event) => setOpponentQuery(event.target.value)}
                  placeholder="Search a name"
                />
              </label>
              {opponentSuggestions.length > 0 && (
                <div className="lineup">
                  {opponentSuggestions.map((player) => {
                    const selected =
                      opponentRoster.some((item) => item.player_id === player.player_id) ||
                      roster.some((item) => item.player_id === player.player_id);
                    return (
                      <div key={player.player_id} className="line">
                        <span className="line-hit">
                          <span className="pos">{player.position}</span>
                          <span className="who">{player.player_name}</span>
                          <span className="club">{player.team}</span>
                        </span>
                        <button
                          type="button"
                          className="pick"
                          disabled={selected || opponentRoster.length >= 16}
                          onClick={() => addOpponentPlayer(player)}
                        >
                          {selected ? "Selected" : "Add"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
              <div className="roster-head">
                <p className="meta">Other manager’s roster · {opponentRoster.length}</p>
                <button type="button" onClick={() => setOpponentRoster([])}>Clear</button>
              </div>
              <div className="lineup">
                {opponentRoster.map((player) => (
                  <div key={player.player_id} className="line">
                    <span className="line-hit">
                      <span className="pos">{player.position}</span>
                      <span className="who">{player.player_name}</span>
                      <span className="club">{player.team}</span>
                    </span>
                    <button
                      type="button"
                      className="x"
                      onClick={() =>
                        setOpponentRoster((current) =>
                          current.filter((item) => item.player_id !== player.player_id),
                        )
                      }
                      aria-label={`Remove ${player.player_name} from other roster`}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
              <div className="actions">
                <button
                  disabled={featureBusy || roster.length === 0 || opponentRoster.length === 0}
                  onClick={runTrades}
                >
                  {featureBusy ? "Analyzing..." : "Analyze one-for-one trades"}
                </button>
              </div>
              {featureError && <p className="callout">{featureError}</p>}
              {tradeResult && (
                <>
                  <p className="meta">
                    Week {tradeResult.target_week ?? "—"} · Your lineup{" "}
                    {formatPpr(tradeResult.roster_a_projected_ppr)} · Other lineup{" "}
                    {formatPpr(tradeResult.roster_b_projected_ppr)}
                  </p>
                  {tradeResult.mutually_beneficial_trades.length === 0 ? (
                    <p className="note">
                      No one-for-one trade in the supplied rosters improves both lineups.
                    </p>
                  ) : (
                    <div className="results">
                      {tradeResult.mutually_beneficial_trades.slice(0, 10).map((trade) => (
                        <article
                          key={`${trade.roster_a_gives.player_id}-${trade.roster_a_receives.player_id}`}
                          className="card"
                        >
                          <p>
                            You give <strong>{trade.roster_a_gives.player_name}</strong> and receive{" "}
                            <strong>{trade.roster_a_receives.player_name}</strong>.
                          </p>
                          <p>
                            Your lineup: +{formatPpr(trade.roster_a_improvement)} · Other lineup: +
                            {formatPpr(trade.roster_b_improvement)}
                          </p>
                        </article>
                      ))}
                    </div>
                  )}
                  {tradeResult.warnings.map((warning) => (
                    <p key={warning} className="callout">{warning}</p>
                  ))}
                </>
              )}
            </>
          )}
        </section>
      </div>
    </main>
  );
}
