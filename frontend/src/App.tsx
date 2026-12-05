import { useEffect, useState } from "react";
import Landing from "./Landing";
import Workspace from "./Workspace";

type Status = {
  ready?: boolean;
  documents?: number;
  season?: number | null;
};

function routeFromHash(): "home" | "app" {
  const hash = window.location.hash.replace(/^#/, "");
  return hash === "/app" || hash === "app" ? "app" : "home";
}

export default function App() {
  const [view, setView] = useState<"home" | "app">(routeFromHash);
  const [status, setStatus] = useState<Status | null>(null);

  useEffect(() => {
    const onHash = () => setView(routeFromHash());
    window.addEventListener("hashchange", onHash);
    if (!window.location.hash) {
      window.location.hash = "#/";
    }
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    fetch("/api/status")
      .then((response) => response.json())
      .then(setStatus)
      .catch(() => setStatus(null));
  }, []);

  function goHome() {
    window.location.hash = "#/";
    setView("home");
  }

  function goApp() {
    window.location.hash = "#/app";
    setView("app");
  }

  if (view === "app") {
    return (
      <div className="app-shell">
        <Workspace onHome={goHome} />
      </div>
    );
  }

  return (
    <Landing
      onEnter={goApp}
      statusReady={Boolean(status?.ready)}
      documents={status?.documents}
    />
  );
}
