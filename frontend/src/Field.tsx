type FieldPlayer = {
  player_id: string;
  player_name: string;
  position: string;
  team: string;
  slot: "START" | "BN";
  slotId: string;
};

type FieldSlot = {
  id: string;
  label: string;
  unit: "offense" | "special" | "defense";
  accepts: readonly string[];
};

/** Full fantasy pitch: offense skill slots + ST + IDP-style defense. */
export const FIELD_SLOTS: FieldSlot[] = [
  // Defense (front → secondary)
  { id: "DE1", label: "DE", unit: "defense", accepts: ["DE", "DL", "EDGE"] },
  { id: "DT", label: "DT", unit: "defense", accepts: ["DT", "DL", "NT"] },
  { id: "DE2", label: "DE", unit: "defense", accepts: ["DE", "DL", "EDGE"] },
  { id: "LB1", label: "LB", unit: "defense", accepts: ["LB", "ILB", "OLB", "MLB"] },
  { id: "LB2", label: "LB", unit: "defense", accepts: ["LB", "ILB", "OLB", "MLB"] },
  { id: "CB1", label: "CB", unit: "defense", accepts: ["CB", "DB"] },
  { id: "S1", label: "S", unit: "defense", accepts: ["S", "SS", "FS", "DB"] },
  { id: "CB2", label: "CB", unit: "defense", accepts: ["CB", "DB"] },
  { id: "DST", label: "DST", unit: "defense", accepts: ["DST", "DEF"] },
  // Special teams
  { id: "K", label: "K", unit: "special", accepts: ["K"] },
  { id: "P", label: "P", unit: "special", accepts: ["P"] },
  // Offense
  { id: "WR1", label: "WR", unit: "offense", accepts: ["WR"] },
  { id: "WR2", label: "WR", unit: "offense", accepts: ["WR"] },
  { id: "WR3", label: "WR", unit: "offense", accepts: ["WR"] },
  { id: "RB1", label: "RB", unit: "offense", accepts: ["RB"] },
  { id: "TE", label: "TE", unit: "offense", accepts: ["TE"] },
  { id: "RB2", label: "RB", unit: "offense", accepts: ["RB"] },
  { id: "FLEX", label: "FLEX", unit: "offense", accepts: ["RB", "WR", "TE"] },
  { id: "QB", label: "QB", unit: "offense", accepts: ["QB"] },
];

export const FIELD_STARTER_COUNT = FIELD_SLOTS.length;

type FieldProps = {
  roster: FieldPlayer[];
  onRemove: (playerId: string) => void;
  onSelectSlot?: (slotId: string) => void;
  activeSlotId?: string | null;
};

function slotPlayer(roster: FieldPlayer[], slotId: string) {
  return roster.find((player) => player.slot === "START" && player.slotId === slotId);
}

function Chip({
  slot,
  player,
  active,
  onRemove,
  onSelect,
}: {
  slot: FieldSlot;
  player?: FieldPlayer;
  active?: boolean;
  onRemove: (playerId: string) => void;
  onSelect?: () => void;
}) {
  return (
    <div className={`pitch-chip${player ? " filled" : " empty"}${active ? " active" : ""}`}>
      <button type="button" className="pitch-chip-main" onClick={onSelect}>
        <span className="pitch-slot">{slot.label}</span>
        <span className="pitch-name" title={player ? player.player_name : "Empty"}>
          {player ? player.player_name : "Empty"}
        </span>
        <span className="pitch-meta" title={player ? player.team : "Tap to fill"}>
          {player ? player.team : "Tap to fill"}
        </span>
      </button>
      {player && (
        <button
          type="button"
          className="pitch-x"
          aria-label={`Remove ${player.player_name}`}
          onClick={() => onRemove(player.player_id)}
        >
          ×
        </button>
      )}
    </div>
  );
}

function Row({
  ids,
  roster,
  activeSlotId,
  onRemove,
  onSelectSlot,
  byId,
}: {
  ids: string[];
  roster: FieldPlayer[];
  activeSlotId?: string | null;
  onRemove: (playerId: string) => void;
  onSelectSlot?: (slotId: string) => void;
  byId: (id: string) => FieldSlot;
}) {
  return (
    <div className="pitch-row" data-cols={ids.length}>
      {ids.map((id) => (
        <Chip
          key={id}
          slot={byId(id)}
          player={slotPlayer(roster, id)}
          active={activeSlotId === id}
          onRemove={onRemove}
          onSelect={() => onSelectSlot?.(id)}
        />
      ))}
    </div>
  );
}

export default function Field({ roster, onRemove, onSelectSlot, activeSlotId }: FieldProps) {
  const byId = (id: string) => FIELD_SLOTS.find((slot) => slot.id === id)!;
  const rowProps = { roster, activeSlotId, onRemove, onSelectSlot, byId };

  return (
    <div className="pitch-wrap">
      <div className="pitch" aria-label="Fantasy lineup on the field">
        <div className="pitch-haze" aria-hidden="true" />
        <div className="pitch-yard" aria-hidden="true" />

        <section className="pitch-unit defense">
          <p className="pitch-unit-label">Defense</p>
          <Row ids={["DE1", "DT", "DE2"]} {...rowProps} />
          <Row ids={["LB1", "LB2"]} {...rowProps} />
          <Row ids={["CB1", "S1", "CB2"]} {...rowProps} />
          <Row ids={["DST"]} {...rowProps} />
        </section>

        <section className="pitch-unit special">
          <p className="pitch-unit-label">Special teams</p>
          <Row ids={["K", "P"]} {...rowProps} />
        </section>

        <section className="pitch-unit offense">
          <p className="pitch-unit-label">Offense</p>
          <Row ids={["WR1", "WR2", "WR3"]} {...rowProps} />
          <Row ids={["RB1", "TE", "RB2"]} {...rowProps} />
          <Row ids={["FLEX", "QB"]} {...rowProps} />
        </section>
      </div>
    </div>
  );
}
