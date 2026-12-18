import { useEffect, useState } from "react";
import { AgentPage } from "@/pages/Agent";
import { EvalsPage } from "@/pages/Evals";
import { EventsPage } from "@/pages/Events";
import { ExperimentPage } from "@/pages/Experiment";
import { GatewayPage } from "@/pages/Gateway";
import { HubPage } from "@/pages/Hub";
import { agentInstrument, agentSession, InstrumentAgentPage, sessionApiBase } from "@/pages/hub/InstrumentAgent";
import { GridsPage } from "@/pages/Grids";
import { LamellaePage } from "@/pages/Lamellae";
import { MicroscopePage } from "@/pages/Microscope";
import { PositionsPage } from "@/pages/Positions";
import { SimplePage } from "@/pages/Simple";
import { Notices } from "@/shell/Notices";
import { Pair } from "@/shell/Pair";
import { QuickSearch } from "@/shell/QuickSearch";
import { Rail } from "@/shell/Rail";
import { Settings } from "@/shell/Settings";
import { TopLine } from "@/shell/TopLine";
import { forgotten, getToken, loadToken, onTokenChange, setAgentBase, setApiBase } from "@/lib/api";
import { AGENT_SERVER_PREFIX, useRecordAt } from "@/pages/agent/Cards";
import { useEventLoop } from "@/lib/events";
import { useAgentReleased, useVolume } from "@/lib/experiment";
import { type Page, usePage, useSettingsPath } from "@/lib/route";

// Each page's heading, for a screen reader: the rail shows the same names.
const TITLES: Record<Page, string> = {
  microscope: "Microscope",
  experiment: "Experiment",
  lamellae: "Lamellae",
  grids: "Grids",
  positions: "Positions",
  agent: "Agent",
  events: "Events",
};

function Shell() {
  const [asked, go] = usePage();
  // Volume's items are positions: a link to lamellae or grids opens them there.
  const volume = useVolume();
  const agent = useAgentReleased();
  const page =
    volume === true && (asked === "lamellae" || asked === "grids")
      ? "positions"
      : volume === false && asked === "positions"
        ? "lamellae"
        : asked;
  const [settings, setSettings] = useSettingsPath(page);
  useEventLoop();
  return (
    <div className="flex h-full flex-col md:flex-row">
      <Rail page={page} go={go} openSettings={() => setSettings(true)} />
      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <TopLine go={go} />
        <main className="min-h-0 flex-1 overflow-auto">
          <h1 className="sr-only">{TITLES[page]}</h1>
          {page === "microscope" && <MicroscopePage />}
          {page === "experiment" && <ExperimentPage />}
          {page === "lamellae" && <LamellaePage />}
          {page === "grids" && <GridsPage go={go} />}
          {page === "positions" && <PositionsPage />}
          {page === "agent" && agent && <AgentPage />}
          {page === "events" && <EventsPage />}
        </main>
      </div>
      {agent && <Notices page={page} go={go} />}
      <Settings open={settings} onOpenChange={setSettings} />
      {/* The Agent page has its own, with the agent's commands and record. */}
      {!(page === "agent" && agent) && (
        <QuickSearch page={page} go={go} agent={!!agent} volume={volume} openSettings={() => setSettings(true)} />
      )}
    </div>
  );
}

export function App() {
  // The eval review page has its own local server (python -m fibsem.ai.evals
  // serve) and needs no pairing.
  if (location.pathname.startsWith("/ui/evals")) return <EvalsPage />;
  return <Paired />;
}

function Paired() {
  const [token, setToken] = useState(loadToken);
  const [wasPaired] = useState(() => token !== null);
  useEffect(() => onTokenChange(() => setToken(getToken())), []);
  if (!token)
    return (
      <Pair
        note={
          forgotten === "unpaired"
            ? "This browser was unpaired. Pair it again to use it."
            : wasPaired
              ? "This browser's token was refused. It may have been unpaired: pair it again."
              : undefined
        }
      />
    );
  // Keyed on the token, so a new pairing starts with nothing cached. The
  // gateway (fibsem-gateway) serves the same files and has one page.
  if (location.pathname.startsWith("/ui/gateway")) return <GatewayPage key={token} />;
  // The Hub (agent-hub) serves the same files: its own page, and each
  // instrument's Agent page with its calls passed through the Hub.
  const instrument = agentInstrument(location.pathname);
  if (instrument !== null) {
    setApiBase(`/hub/instruments/${encodeURIComponent(instrument)}`);
    return <InstrumentAgentPage key={token} name={instrument} />;
  }
  // An agent with no instrument: its own Agent Server, held by the Hub.
  const session = agentSession(location.pathname);
  if (session !== null) {
    setApiBase(sessionApiBase(session));
    return <InstrumentAgentPage key={token} session={session} />;
  }
  if (location.pathname.startsWith("/ui/hub")) return <HubPage key={token} />;
  // AutoLamella's simple mode: its own page, with no rail.
  if (location.pathname.startsWith("/ui/simple")) return <SimplePage key={token} />;
  return <OwnShell key={token} />;
}

/** The app's pages, with the agent's own calls sent to the gateway's Agent
 * Server while the agent it runs keeps its record there. */
function OwnShell() {
  const recordAt = useRecordAt();
  if (recordAt === undefined) return null;
  setAgentBase(recordAt === "host" ? AGENT_SERVER_PREFIX : null);
  return <Shell key={recordAt ?? "app"} />;
}
