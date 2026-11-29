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

type RosterPlayer = {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  slot: "START" | "BN";
  slotId: string;
};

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
  const [suggestions, setSuggestions] = useState<RosterPlayer[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [payload, setPayload] = useState<SearchResponse | null>(null);

  useEffect(() => {
    fetch("/api/status")
      .then((response) => response.json())
      .then(setStatus)
      .catch(() => setStatus(null));
  }, []);

  useEffect(() => {
    localStorage.setItem(ROSTER_KEY, JSON.stringify(roster));
  }, [roster]);

  useEffect(() => {
    const needle = playerQuery.trim();
    if (needle.length < 2) {
      setSuggestions([]);
      return;
    }
    const timer = window.setTimeout(() => {
      fetch(`/api/players?q=${encodeURIComponent(needle)}`)
        .then((response) => response.json())
        .then((body) =>
          setSuggestions(
            (body.players || []).map((player: RosterPlayer) => ({
              ...player,
              slot: "BN" as const,
            })),
          ),
        )
        .catch(() => setSuggestions([]));
    }, 180);
    return () => window.clearTimeout(timer);
  }, [playerQuery]);

  function addToLineup(player: RosterPlayer) {
    setRoster((current) => {
      if (current.some((item) => item.player_id === player.player_id)) return current;
      const slotId = openSlot(player.position, current);
      if (!slotId) return current;
      return [...current, { ...player, slot: "START", slotId }];
    });
    setPlayerQuery("");
    setSuggestions([]);
  }

  function addToBench(player: RosterPlayer) {
    setRoster((current) => {
      if (current.some((item) => item.player_id === player.player_id)) return current;
      if (current.filter((item) => item.slot === "BN").length >= BENCH_LIMIT) return current;
      return [...current, { ...player, slot: "BN", slotId: "BN" }];
    });
    setPlayerQuery("");
    setSuggestions([]);
  }

  function removePlayer(playerId: string) {
    setRoster((current) => current.filter((player) => player.player_id !== playerId));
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
        body: JSON.stringify({
          query: text,
          roster: roster.map(({ player_id, player_name, position, team, slot }) => ({
            player_id,
            player_name,
            position,
            team,
            slot,
          })),
        }),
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

  const bench = roster.filter((player) => player.slot !== "START");
  const starters = roster.filter((player) => player.slot === "START").length;

  return (
    <main className="app">
      <header className="masthead">
        <div>
          <p className="kicker">ANA · search bench</p>
          <h1>Fantasy retrieval</h1>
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
                        <button type="button" className="pick" disabled={!canStart} onClick={() => addToLineup(player)}>
                          Lineup
                        </button>
                        <button type="button" className="pick" disabled={!canBench} onClick={() => addToBench(player)}>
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
                    <span className={player ? "who" : "who open"}>{player ? player.player_name : "Open"}</span>
                    <span className="club">{player?.team || ""}</span>
                  </span>
                  {player && (
                    <button type="button" className="x" onClick={() => removePlayer(player.player_id)} aria-label={`Remove ${player.player_name}`}>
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
                <button type="button" className="x" onClick={() => removePlayer(player.player_id)} aria-label={`Remove ${player.player_name}`}>
                  ×
                </button>
              </div>
            ))}
          </div>
        </section>
        </aside>
        <section className="panel ask-column">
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
          <p className="callout">Build the index from backend with python -m app.ingest, then refresh.</p>
        )}
        {error && <p className="callout">{error}</p>}
        {payload && (payload.answer || payload.message) && (
          <div>
            {payload.message && <div className="note"><p>{payload.message}</p></div>}
            {payload.answer && (
              <article className="answer">
                <p>{payload.answer}</p>
              </article>
            )}
          </div>
        )}
        </section>
      </div>
    </main>
  );
}
