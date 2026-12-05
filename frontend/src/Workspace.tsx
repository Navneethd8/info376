import { useEffect, useRef, useState } from "react";
import Field, { FIELD_SLOTS, FIELD_STARTER_COUNT } from "./Field";

type Status = {
  ready?: boolean;
  documents?: number;
  season?: number | null;
  llm_configured?: boolean;
  model?: string;
  projections_ready?: boolean;
};

type ProjectionWarmStatus = {
  ready: boolean;
  phase: string;
  message: string;
  players: number;
  error?: string | null;
};

type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  toolEvents?: { name: string; detail: string }[];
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
  filled_from_pool?: boolean;
  recommended_bench?: RecommendationPlayer[];
};

const ROSTER_KEY = "ana-roster-v5";
const CHAT_KEY = "ana-chat-v1";
const BENCH_LIMIT = 8;

const SAMPLE_ROSTER: RosterPlayer[] = [
  { slotId: "QB", slot: "START", player_id: "00-0034857", player_name: "Josh Allen", position: "QB", team: "BUF" },
  { slotId: "RB1", slot: "START", player_id: "00-0038542", player_name: "Bijan Robinson", position: "RB", team: "ATL" },
  { slotId: "RB2", slot: "START", player_id: "00-0032764", player_name: "Derrick Henry", position: "RB", team: "BAL" },
  { slotId: "WR1", slot: "START", player_id: "00-0036900", player_name: "Ja'Marr Chase", position: "WR", team: "CIN" },
  { slotId: "WR2", slot: "START", player_id: "00-0039075", player_name: "Puka Nacua", position: "WR", team: "LA" },
  { slotId: "WR3", slot: "START", player_id: "00-0036322", player_name: "Justin Jefferson", position: "WR", team: "MIN" },
  { slotId: "TE", slot: "START", player_id: "00-0039338", player_name: "Brock Bowers", position: "TE", team: "LV" },
  { slotId: "FLEX", slot: "START", player_id: "00-0036963", player_name: "Amon-Ra St. Brown", position: "WR", team: "DET" },
  { slotId: "BN", slot: "BN", player_id: "00-0034796", player_name: "Lamar Jackson", position: "QB", team: "BAL" },
  { slotId: "BN", slot: "BN", player_id: "00-0034844", player_name: "Saquon Barkley", position: "RB", team: "PHI" },
  { slotId: "BN", slot: "BN", player_id: "00-0030506", player_name: "Travis Kelce", position: "TE", team: "KC" },
];

const CHAT_PROMPTS = [
  "Who should I start this week?",
  "Optimize my offense from the bench",
  "Any waiver adds worth making from my pool?",
  "Find a mutually beneficial one-for-one trade",
  "Which of my WRs has the softer matchup?",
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

function openSlot(position: string, roster: RosterPlayer[], preferred?: string | null): string | null {
  const taken = new Set(roster.filter((player) => player.slot === "START").map((player) => player.slotId));
  if (preferred) {
    const preferredSlot = FIELD_SLOTS.find((item) => item.id === preferred);
    if (
      preferredSlot &&
      !taken.has(preferredSlot.id) &&
      (preferredSlot.accepts as readonly string[]).includes(position)
    ) {
      return preferredSlot.id;
    }
  }
  const slot = FIELD_SLOTS.find(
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
    const slot = FIELD_SLOTS.find((item) => item.id === player.slotId);
    const fits =
      slot &&
      !taken.has(slot.id) &&
      (slot.accepts as readonly string[]).includes(player.position);
    if (fits && slot && player.slot === "START") {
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
    if (raw === null) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return normalizeRoster(parsed);
  } catch {
    return [];
  }
}

function rosterFromRecommendation(
  result: StartSitResponse,
  current: RosterPlayer[] = [],
): RosterPlayer[] {
  const byId = new Map(current.map((player) => [player.player_id, player]));
  const starters: RosterPlayer[] = [];
  for (const slot of result.recommended_lineup.slots) {
    const recommended = slot.player;
    if (!recommended) continue;
    const existing = byId.get(recommended.player_id);
    starters.push({
      player_id: recommended.player_id,
      player_name: existing?.player_name || recommended.player_name,
      position: existing?.position || recommended.position,
      team: existing?.team || recommended.team,
      slot: "START",
      slotId: slot.slot,
    });
    byId.delete(recommended.player_id);
  }
  const leftoverBench = [...byId.values()];
  const suggestedBench = (result.recommended_bench || []).filter(
    (player) => !starters.some((starter) => starter.player_id === player.player_id),
  );
  const benchSource = result.filled_from_pool
    ? [
        ...suggestedBench.map((player) => ({
          player_id: player.player_id,
          player_name: player.player_name,
          position: player.position,
          team: player.team,
          slot: "BN" as const,
          slotId: "BN",
        })),
        ...leftoverBench,
      ]
    : leftoverBench;
  const bench = benchSource.slice(0, BENCH_LIMIT).map((player) => ({
    ...player,
    slot: "BN" as const,
    slotId: "BN",
  }));
  return [...starters, ...bench];
}

function loadChat(): ChatMessage[] {
  try {
    const raw = localStorage.getItem(CHAT_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item) =>
          item &&
          (item.role === "user" || item.role === "assistant") &&
          typeof item.content === "string",
      )
      .map((item, index) => ({
        id: String(item.id || `msg-${index}`),
        role: item.role,
        content: item.content,
        toolEvents: Array.isArray(item.toolEvents) ? item.toolEvents : undefined,
      }));
  } catch {
    return [];
  }
}

function newId(): string {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function formatPpr(value: number): string {
  return `${value.toFixed(1)} PPR`;
}

const WARM_PHASES = [
  { id: "loading_docs", label: "Load corpus" },
  { id: "features", label: "Matchup features" },
  { id: "training", label: "Fit GBM" },
  { id: "scoring", label: "Score players" },
  { id: "ready", label: "Ready" },
] as const;

function warmPhaseIndex(phase: string): number {
  const index = WARM_PHASES.findIndex((item) => item.id === phase);
  return index >= 0 ? index : 0;
}

type WorkspaceProps = {
  onHome: () => void;
};

export default function Workspace({ onHome }: WorkspaceProps) {
  const [status, setStatus] = useState<Status | null>(null);
  const [query, setQuery] = useState("");
  const [roster, setRoster] = useState<RosterPlayer[]>(loadRoster);
  const [playerQuery, setPlayerQuery] = useState("");
  const suggestions = usePlayerSuggestions(playerQuery);
  const [activeSlotId, setActiveSlotId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>(loadChat);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [waiverQuery, setWaiverQuery] = useState("");
  const waiverSuggestions = usePlayerSuggestions(waiverQuery);
  const [availablePlayers, setAvailablePlayers] = useState<DirectoryPlayer[]>([]);
  const [opponentQuery, setOpponentQuery] = useState("");
  const opponentSuggestions = usePlayerSuggestions(opponentQuery);
  const [opponentRoster, setOpponentRoster] = useState<RosterPlayer[]>([]);
  const [leftPanel, setLeftPanel] = useState<"squad" | "waivers" | "trades">("squad");
  const [optimizeBusy, setOptimizeBusy] = useState(false);
  const [optimizeError, setOptimizeError] = useState("");
  const [startSitResult, setStartSitResult] = useState<StartSitResponse | null>(null);
  const [projectionWarm, setProjectionWarm] = useState<ProjectionWarmStatus | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const fillTokenRef = useRef(0);

  useEffect(() => {
    let cancelled = false;

    function applyWarm(body: Partial<ProjectionWarmStatus> & { ready?: boolean }) {
      if (cancelled) return;
      setProjectionWarm({
        ready: Boolean(body.ready),
        phase: body.phase || (body.ready ? "ready" : "idle"),
        message: body.message || (body.ready ? "Projections ready." : "Warming projections…"),
        players: Number(body.players) || 0,
        error: body.error,
      });
    }

    fetch("/api/status")
      .then((response) => response.json())
      .then((body) => {
        if (cancelled) return;
        setStatus(body);
        if (body?.projections) applyWarm(body.projections);
      })
      .catch(() => {
        if (!cancelled) setStatus(null);
      });

    // Cold projections take ~40s; warm in the background and poll progress for the loader.
    fetch("/api/projections/warm", { method: "POST" })
      .then((response) => response.json())
      .then(applyWarm)
      .catch(() => undefined);

    const poll = window.setInterval(() => {
      fetch("/api/projections/status")
        .then((response) => response.json())
        .then((body) => {
          applyWarm(body);
          if (body.ready) window.clearInterval(poll);
        })
        .catch(() => undefined);
    }, 700);

    return () => {
      cancelled = true;
      window.clearInterval(poll);
    };
  }, []);

  useEffect(() => {
    localStorage.setItem(ROSTER_KEY, JSON.stringify(roster));
  }, [roster]);

  useEffect(() => {
    localStorage.setItem(CHAT_KEY, JSON.stringify(messages.slice(-40)));
  }, [messages]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  function addToLineup(player: DirectoryPlayer) {
    setRoster((current) => {
      if (current.some((item) => item.player_id === player.player_id)) return current;
      const slotId = openSlot(player.position, current, activeSlotId);
      if (!slotId) return current;
      return [...current, { ...player, slot: "START", slotId }];
    });
    setPlayerQuery("");
    setActiveSlotId(null);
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

  function promoteFromBench(player: RosterPlayer) {
    setRoster((current) => {
      const without = current.filter((item) => item.player_id !== player.player_id);
      const slotId = openSlot(player.position, without, activeSlotId);
      if (!slotId) return current;
      return [...without, { ...player, slot: "START", slotId }];
    });
    setActiveSlotId(null);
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

  async function revealRoster(players: RosterPlayer[]) {
    const token = ++fillTokenRef.current;
    setRoster([]);
    for (let index = 0; index < players.length; index += 1) {
      if (fillTokenRef.current !== token) return;
      setRoster(players.slice(0, index + 1));
      await new Promise((resolve) => window.setTimeout(resolve, 90));
    }
  }

  async function runStartSit() {
    setOptimizeBusy(true);
    setOptimizeError("");
    const emptyField = roster.every((player) => player.slot !== "START");
    try {
      const response = await fetch("/api/start-sit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ roster: rosterPayload(roster) }),
      });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(typeof body.detail === "string" ? body.detail : "Start/Sit failed");
      }
      setStartSitResult(body);
      if (emptyField || body.filled_from_pool) {
        await revealRoster(rosterFromRecommendation(body));
      }
    } catch (err) {
      setStartSitResult(null);
      setOptimizeError(err instanceof Error ? err.message : "Start/Sit failed");
    } finally {
      setOptimizeBusy(false);
    }
  }

  function applyRecommendedLineup() {
    if (!startSitResult) return;
    void revealRoster(rosterFromRecommendation(startSitResult, roster));
  }

  async function sendChat(nextQuery = query) {
    const text = nextQuery.trim();
    if (!text || busy) return;
    const userMessage: ChatMessage = { id: newId(), role: "user", content: text };
    const pending = [...messages, userMessage];
    setMessages(pending);
    setQuery("");
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: pending.map(({ role, content }) => ({ role, content })),
          roster: rosterPayload(roster),
          available_player_ids: availablePlayers.map((player) => player.player_id),
          roster_b: rosterPayload(opponentRoster),
        }),
      });
      const body = await response.json();
      if (!response.ok) {
        throw new Error(typeof body.detail === "string" ? body.detail : "Chat failed");
      }
      if (!body.llm_configured) {
        setMessages((current) => [
          ...current,
          {
            id: newId(),
            role: "assistant",
            content: body.message || "OpenRouter is not configured.",
          },
        ]);
        return;
      }
      setMessages((current) => [
        ...current,
        {
          id: newId(),
          role: "assistant",
          content: body.answer || body.message || "No answer returned.",
          toolEvents: body.tool_events || [],
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Chat failed");
      setMessages((current) => [
        ...current,
        {
          id: newId(),
          role: "assistant",
          content: "Something went wrong talking to ANA. Try again in a moment.",
        },
      ]);
    } finally {
      setBusy(false);
    }
  }

  const bench = roster.filter((player) => player.slot !== "START");
  const starterCount = roster.filter((player) => player.slot === "START").length;
  const projectionsReady = projectionWarm?.ready === true;
  const showWarmOverlay = projectionWarm !== null && !projectionWarm.ready;
  const warmStep = warmPhaseIndex(projectionWarm?.phase || "idle");
  const scoringShare =
    projectionWarm?.phase === "scoring"
      ? Math.min(35, Math.round(((projectionWarm.players || 0) / 860) * 35))
      : 0;
  const warmProgress = projectionsReady
    ? 100
    : Math.min(96, Math.round(((warmStep + 1) / WARM_PHASES.length) * 55) + scoringShare);

  return (
    <div className="pitch-shell">
      {showWarmOverlay && projectionWarm && (
        <div className="warm-overlay" role="status" aria-live="polite">
          <div className="warm-card">
            <div className="warm-stripes" aria-hidden="true" />
            <p className="warm-kicker">Model warm-up</p>
            <h2>Building weekly projections</h2>
            <p className="warm-copy">{projectionWarm.message}</p>
            <div className="warm-track" aria-hidden="true">
              <div className="warm-fill" style={{ width: `${warmProgress}%` }} />
            </div>
            <ol className="warm-steps">
              {WARM_PHASES.map((phase, index) => (
                <li
                  key={phase.id}
                  className={
                    index < warmStep ? "done" : index === warmStep ? "active" : undefined
                  }
                >
                  {phase.label}
                </li>
              ))}
            </ol>
            {projectionWarm.error ? (
              <p className="callout">{projectionWarm.error}</p>
            ) : (
              <p className="warm-note">First load can take about 40 seconds. Later opens are instant.</p>
            )}
          </div>
        </div>
      )}

      <header className="pitch-topbar">
        <button type="button" className="home-link dark" onClick={onHome}>
          ANA
        </button>
        <div className="pitch-top-meta">
          <span>
            {starterCount}/{FIELD_STARTER_COUNT} on field
          </span>
          <span>{bench.length} bench</span>
          <span className={status?.ready ? "good" : ""}>
            {status?.ready ? `${status.documents ?? 0} docs` : "index off"}
          </span>
          <span className={projectionsReady ? "good" : ""}>
            {projectionsReady
              ? `${projectionWarm?.players || "—"} projections`
              : projectionWarm
                ? "warming model…"
                : "checking model…"}
          </span>
          <span className={status?.llm_configured ? "good" : ""}>
            {status?.llm_configured ? "assistant on" : "assistant off"}
          </span>
        </div>
      </header>

      <div className="pitch-layout">
        <aside className="squad-rail" aria-label="Squad controls">
          <div className="rail-tabs">
            {(
              [
                ["squad", "Squad"],
                ["waivers", "Waivers"],
                ["trades", "Trades"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                className={leftPanel === id ? "rail-tab active" : "rail-tab"}
                onClick={() => setLeftPanel(id)}
              >
                {label}
              </button>
            ))}
          </div>

          {leftPanel === "squad" && (
            <div className="rail-body">
              <div className="rail-actions">
                <button type="button" onClick={() => setRoster(SAMPLE_ROSTER)}>
                  Sample
                </button>
                <button type="button" onClick={() => setRoster([])}>
                  Clear
                </button>
              </div>
              <label>
                Add player
                <input
                  value={playerQuery}
                  onChange={(event) => setPlayerQuery(event.target.value)}
                  placeholder={activeSlotId ? `Fill ${activeSlotId}` : "Search a name"}
                />
              </label>
              {activeSlotId && (
                <p className="rail-hint">
                  Filling <strong>{activeSlotId}</strong> ·{" "}
                  <button type="button" className="textish" onClick={() => setActiveSlotId(null)}>
                    cancel
                  </button>
                </p>
              )}
              {suggestions.length > 0 && (
                <div className="rail-list">
                  {suggestions.map((player) => {
                    const owned = roster.some((item) => item.player_id === player.player_id);
                    const canStart = !owned && openSlot(player.position, roster, activeSlotId) !== null;
                    const canBench = !owned && bench.length < BENCH_LIMIT;
                    return (
                      <div key={player.player_id} className="rail-row">
                        <div>
                          <strong>{player.player_name}</strong>
                          <span>
                            {player.position} · {player.team}
                          </span>
                        </div>
                        {owned ? (
                          <em>In</em>
                        ) : (
                          <span className="rail-picks">
                            <button type="button" disabled={!canStart} onClick={() => addToLineup(player)}>
                              Field
                            </button>
                            <button type="button" disabled={!canBench} onClick={() => addToBench(player)}>
                              Bench
                            </button>
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
              <p className="rail-label">Bench</p>
              <div className="bench-strip">
                {bench.length === 0 && <p className="rail-hint">No bench players yet.</p>}
                {bench.map((player) => (
                  <div key={player.player_id} className="bench-chip">
                    <button type="button" className="bench-main" onClick={() => promoteFromBench(player)}>
                      <span>{player.position}</span>
                      <strong>{player.player_name}</strong>
                    </button>
                    <button
                      type="button"
                      className="rail-x"
                      onClick={() => removePlayer(player.player_id)}
                      aria-label={`Remove ${player.player_name}`}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
              <p className="rail-hint">Tap a bench player to promote into an open field slot.</p>
            </div>
          )}

          {leftPanel === "waivers" && (
            <div className="rail-body">
              <p className="rail-hint">Mark free agents here so chat can rank waivers.</p>
              <label>
                Available player
                <input
                  value={waiverQuery}
                  onChange={(event) => setWaiverQuery(event.target.value)}
                  placeholder="Search a name"
                />
              </label>
              {waiverSuggestions.length > 0 && (
                <div className="rail-list">
                  {waiverSuggestions.map((player) => {
                    const selected =
                      availablePlayers.some((item) => item.player_id === player.player_id) ||
                      roster.some((item) => item.player_id === player.player_id);
                    return (
                      <div key={player.player_id} className="rail-row">
                        <div>
                          <strong>{player.player_name}</strong>
                          <span>
                            {player.position} · {player.team}
                          </span>
                        </div>
                        <button type="button" disabled={selected} onClick={() => addAvailablePlayer(player)}>
                          {selected ? "In" : "Add"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
              <div className="rail-actions">
                <span className="rail-label">Pool · {availablePlayers.length}</span>
                <button type="button" onClick={() => setAvailablePlayers([])}>
                  Clear
                </button>
              </div>
              <div className="rail-list">
                {availablePlayers.map((player) => (
                  <div key={player.player_id} className="rail-row">
                    <div>
                      <strong>{player.player_name}</strong>
                      <span>
                        {player.position} · {player.team}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="rail-x"
                      onClick={() =>
                        setAvailablePlayers((current) =>
                          current.filter((item) => item.player_id !== player.player_id),
                        )
                      }
                      aria-label={`Remove ${player.player_name}`}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {leftPanel === "trades" && (
            <div className="rail-body">
              <p className="rail-hint">Add the other manager’s roster for trade chat.</p>
              <label>
                Their player
                <input
                  value={opponentQuery}
                  onChange={(event) => setOpponentQuery(event.target.value)}
                  placeholder="Search a name"
                />
              </label>
              {opponentSuggestions.length > 0 && (
                <div className="rail-list">
                  {opponentSuggestions.map((player) => {
                    const selected =
                      opponentRoster.some((item) => item.player_id === player.player_id) ||
                      roster.some((item) => item.player_id === player.player_id);
                    return (
                      <div key={player.player_id} className="rail-row">
                        <div>
                          <strong>{player.player_name}</strong>
                          <span>
                            {player.position} · {player.team}
                          </span>
                        </div>
                        <button
                          type="button"
                          disabled={selected || opponentRoster.length >= 16}
                          onClick={() => addOpponentPlayer(player)}
                        >
                          {selected ? "In" : "Add"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
              <div className="rail-actions">
                <span className="rail-label">Partner · {opponentRoster.length}</span>
                <button type="button" onClick={() => setOpponentRoster([])}>
                  Clear
                </button>
              </div>
              <div className="rail-list">
                {opponentRoster.map((player) => (
                  <div key={player.player_id} className="rail-row">
                    <div>
                      <strong>{player.player_name}</strong>
                      <span>
                        {player.position} · {player.team}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="rail-x"
                      onClick={() =>
                        setOpponentRoster((current) =>
                          current.filter((item) => item.player_id !== player.player_id),
                        )
                      }
                      aria-label={`Remove ${player.player_name}`}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>

        <section className="field-stage" aria-label="Team on the field">
          <div className="field-toolbar">
            <div>
              <p className="kicker">Lineup optimizer</p>
              <h2>Start / Sit</h2>
            </div>
            <div className="field-toolbar-actions">
              <button
                type="button"
                className="optimize-btn large"
                disabled={optimizeBusy || !projectionsReady}
                onClick={runStartSit}
              >
                {optimizeBusy
                  ? "Optimizing…"
                  : !projectionsReady
                    ? "Warming model…"
                    : roster.every((player) => player.slot !== "START")
                      ? "Fill best lineup"
                      : "Optimize lineup"}
              </button>
              {startSitResult &&
                startSitResult.projected_improvement > 0 &&
                !startSitResult.filled_from_pool && (
                <button type="button" className="apply-btn" onClick={applyRecommendedLineup}>
                  Apply to field
                </button>
              )}
            </div>
          </div>

          {optimizeError && <p className="callout">{optimizeError}</p>}

          {startSitResult && (
            <div className="optimize-panel">
              <p className="optimize-summary">
                Week {startSitResult.target_week ?? "—"} · Current{" "}
                {formatPpr(startSitResult.current_lineup.projected_ppr)} → Recommended{" "}
                {formatPpr(startSitResult.recommended_lineup.projected_ppr)} ·{" "}
                <strong>{formatPpr(startSitResult.projected_improvement)} gain</strong>
              </p>
              {startSitResult.moves.length === 0 ? (
                <p className="rail-hint">Your current starters already form the highest-projected offense.</p>
              ) : (
                <ul className="optimize-moves">
                  {startSitResult.moves.map((move, index) => (
                    <li key={`${move.start.player_id}-${index}`}>
                      <strong>Start {move.start.player_name}</strong> (
                      {formatPpr(move.start.projected_ppr)})
                      {move.sit
                        ? ` instead of ${move.sit.player_name} (${formatPpr(move.sit.projected_ppr)})`
                        : ""}
                    </li>
                  ))}
                </ul>
              )}
              {startSitResult.warnings.length > 0 && (
                <ul className="optimize-warnings">
                  {startSitResult.warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          <Field
            roster={roster}
            onRemove={removePlayer}
            activeSlotId={activeSlotId}
            onSelectSlot={(slotId) =>
              setActiveSlotId((current) => (current === slotId ? null : slotId))
            }
          />
        </section>

        <aside className="chat-dock" aria-label="ANA assistant">
          <div className="chat-dock-head">
            <div>
              <p className="kicker">Assistant</p>
              <h2>ANA</h2>
            </div>
            <button type="button" className="textish" onClick={() => setMessages([])}>
              Clear
            </button>
          </div>

          <div className="suggest-window" aria-label="Suggested prompts">
            {CHAT_PROMPTS.map((prompt) => (
              <button key={prompt} type="button" disabled={busy} onClick={() => sendChat(prompt)}>
                {prompt}
              </button>
            ))}
          </div>

          <div className="chat-log docked" aria-live="polite">
            {messages.length === 0 && (
              <div className="chat-empty">
                <p>
                  Ask about the squad on the field. Waiver and trade tools use the pools in the left
                  rail.
                </p>
              </div>
            )}
            {messages.map((message) => (
              <article
                key={message.id}
                className={message.role === "user" ? "bubble user" : "bubble assistant"}
              >
                <p className="bubble-role">{message.role === "user" ? "You" : "ANA"}</p>
                <p className="bubble-body">{message.content}</p>
                {message.toolEvents && message.toolEvents.length > 0 && (
                  <details className="tool-trace">
                    <summary>Tools ({message.toolEvents.length})</summary>
                    <ul>
                      {message.toolEvents.map((event, index) => (
                        <li key={`${message.id}-tool-${index}`}>
                          <strong>{event.name}</strong>
                          <pre>{event.detail}</pre>
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </article>
            ))}
            {busy && <p className="meta chat-typing">ANA is thinking…</p>}
            <div ref={chatEndRef} />
          </div>

          {error && <p className="callout">{error}</p>}

          <form
            className="chat-composer docked"
            onSubmit={(event) => {
              event.preventDefault();
              sendChat();
            }}
          >
            <textarea
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  sendChat();
                }
              }}
              placeholder="Ask ANA about your lineup…"
              rows={1}
            />
            <button type="submit" disabled={busy || !query.trim()}>
              {busy ? "…" : "Send"}
            </button>
          </form>
        </aside>
      </div>
    </div>
  );
}
