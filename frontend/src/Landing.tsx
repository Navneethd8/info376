import { motion, useReducedMotion } from "motion/react";
import {
  BENCHMARK_NOTE,
  CORPUS,
  PROJECTION_MAE,
  RETRIEVAL,
  START_SIT,
  WAIVERS,
} from "./metrics";

type LandingProps = {
  onEnter: () => void;
  statusReady?: boolean;
  documents?: number;
};

const ease = [0.22, 1, 0.36, 1] as const;

/* Stays in the upper-right apex so it doesn't cut through low hero copy or the tools band. */
const RACING_PATH =
  "M 180 210 C 320 40, 420 -10, 560 55 S 780 210, 980 160 S 1120 90, 1220 70";

function RacingLine({ reduce }: { reduce: boolean | null }) {
  const stripes = [
    { className: "stripe light", width: 28, delay: 0 },
    { className: "stripe dark", width: 28, delay: 0.12 },
    { className: "stripe red", width: 18, delay: 0.24 },
  ];

  return (
    <svg
      className="racing-line"
      viewBox="0 0 1100 480"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
    >
      {stripes.map((stripe) => (
        <motion.path
          key={stripe.className}
          className={stripe.className}
          d={RACING_PATH}
          fill="none"
          strokeWidth={stripe.width}
          strokeLinecap="round"
          strokeLinejoin="round"
          initial={reduce ? false : { pathLength: 0, opacity: 0.2 }}
          animate={{ pathLength: 1, opacity: 1 }}
          transition={{ duration: 1.45, ease, delay: stripe.delay }}
        />
      ))}
    </svg>
  );
}

export default function Landing({ onEnter, statusReady, documents }: LandingProps) {
  const reduce = useReducedMotion();
  const fadeUp = (delay = 0) =>
    reduce
      ? {}
      : {
          initial: { opacity: 0, y: 22 },
          animate: { opacity: 1, y: 0 },
          transition: { duration: 0.7, ease, delay },
        };
  const reveal = reduce
    ? {}
    : {
        initial: { opacity: 0, y: 24 },
        whileInView: { opacity: 1, y: 0 },
        viewport: { once: true, amount: 0.35 },
        transition: { duration: 0.65, ease },
      };

  const maxMae = Math.max(...PROJECTION_MAE.map((row) => row.value));

  return (
    <div className="landing">
      <header className="landing-nav">
        <a className="brand-mark" href="#/" aria-label="ANA home">
          ANA
        </a>
        <button type="button" className="nav-cta" onClick={onEnter}>
          Open recommender
        </button>
      </header>

      <section className="hero" aria-label="ANA introduction">
        <div className="hero-field" aria-hidden="true">
          <div className="track-grain" />
          <div className="track-apex" />
          <RacingLine reduce={reduce} />
        </div>
        <div className="hero-copy">
          <motion.p className="brand-lockup" {...fadeUp(0.35)}>
            ANA
          </motion.p>
          <motion.h1 {...fadeUp(0.45)}>ROSTER-AWARE FANTASY CALLS</motion.h1>
          <motion.p className="hero-lede" {...fadeUp(0.55)}>
            Search the season, set Start/Sit, stream waivers, and pressure-test trades on one local
            model — scored against 2025 play.
          </motion.p>
          <motion.div className="hero-actions" {...fadeUp(0.65)}>
            <button type="button" className="cta-primary" onClick={onEnter}>
              Open the recommender
            </button>
            <a className="cta-ghost" href="#results">
              See the evals
            </a>
          </motion.div>
          <motion.p className="hero-meta" {...fadeUp(0.72)}>
            {statusReady
              ? `${(documents ?? CORPUS.documents).toLocaleString()} indexed docs · ${CORPUS.seasons}`
              : `Built for ${CORPUS.seasons} · index offline`}
          </motion.p>
        </div>
      </section>

      <section className="band tools-band" aria-labelledby="tools-heading">
        <motion.div {...reveal}>
          <p className="section-kicker">What ships</p>
          <h2 id="tools-heading">Field first. Coach on the side.</h2>
          <p className="section-lede">
            Set your squad on a pitch view — offense, special teams, and defense — then talk to ANA
            in the assistant rail.
          </p>
          <ul className="tool-strip">
            <li>
              <strong>Pitch</strong>
              <span>FPL-style field with starters and bench</span>
            </li>
            <li>
              <strong>Chat</strong>
              <span>Assistant with suggestions and ranking tools</span>
            </li>
            <li>
              <strong>Waivers</strong>
              <span>Mark free agents for the coach to rank</span>
            </li>
            <li>
              <strong>Trades</strong>
              <span>Partner roster for mutually beneficial swaps</span>
            </li>
          </ul>
        </motion.div>
      </section>

      <section id="results" className="band results-band" aria-labelledby="results-heading">
        <motion.div {...reveal}>
          <p className="section-kicker">Measured on 2025</p>
          <h2 id="results-heading">Where the model lands</h2>
          <p className="section-lede">
            Walk-forward projections over {CORPUS.playerWeeks.toLocaleString()} player-weeks. Lower
            MAE is a tighter weekly miss in PPR points.
          </p>

          <div className="mae-chart" role="img" aria-label="Weekly projection MAE comparison">
            {PROJECTION_MAE.map((row) => (
              <div
                key={row.id}
                className={`mae-row${"external" in row && row.external ? " external" : ""}${row.id === "ana" ? " highlight" : ""}`}
              >
                <div className="mae-label">
                  <span>{row.label}</span>
                  <small>{row.note}</small>
                </div>
                <div className="mae-track">
                  <motion.div
                    className="mae-fill"
                    initial={reduce ? false : { width: 0 }}
                    whileInView={{ width: `${(row.value / maxMae) * 100}%` }}
                    viewport={{ once: true, amount: 0.6 }}
                    transition={{ duration: 0.9, ease }}
                  />
                </div>
                <div className="mae-value">{row.value.toFixed(2)}</div>
              </div>
            ))}
          </div>
          <p className="footnote">{BENCHMARK_NOTE}</p>
        </motion.div>
      </section>

      <section className="band stats-band" aria-labelledby="system-heading">
        <motion.div {...reveal}>
          <p className="section-kicker">System check</p>
          <h2 id="system-heading">Decision quality beyond raw MAE</h2>
          <div className="stat-grid">
            <div className="stat">
              <p className="stat-value">{START_SIT.gbmPct}%</p>
              <p className="stat-label">Start/Sit share of hindsight-optimal lineup</p>
              <p className="stat-note">Random valid lineups hit {START_SIT.randomPct}%</p>
            </div>
            <div className="stat">
              <p className="stat-value">{WAIVERS.gbmHit}%</p>
              <p className="stat-label">Waiver add/drop weeks that raised actual starters</p>
              <p className="stat-note">Mean realized gain +{WAIVERS.gbmGain} PPR</p>
            </div>
            <div className="stat">
              <p className="stat-value">{RETRIEVAL.bm25Ndcg.toFixed(2)}</p>
              <p className="stat-label">Best retrieval nDCG@10 (BM25 on 43 labeled queries)</p>
              <p className="stat-note">
                Hybrid ANA ({RETRIEVAL.bm25Weight}/{RETRIEVAL.vectorWeight}) at{" "}
                {RETRIEVAL.hybridNdcg.toFixed(2)}
              </p>
            </div>
            <div className="stat">
              <p className="stat-value">{(documents ?? CORPUS.documents).toLocaleString()}</p>
              <p className="stat-label">Documents in the local index</p>
              <p className="stat-note">
                {CORPUS.weekly.toLocaleString()} weekly cards · {CORPUS.reports} report chunks
              </p>
            </div>
          </div>
        </motion.div>
      </section>

      <section className="band close-band">
        <motion.div {...reveal}>
          <div className="close-stripes" aria-hidden="true" />
          <h2>Ready for your roster</h2>
          <p className="section-lede">
            Load a lineup, ask a natural-language question, or jump straight into Start/Sit.
          </p>
          <button type="button" className="cta-primary" onClick={onEnter}>
            Open the recommender
          </button>
        </motion.div>
      </section>

      <footer className="landing-foot">
        <span>ANA · INFO 376</span>
        <span>Local search · GBM projections · roster tools</span>
      </footer>
    </div>
  );
}
