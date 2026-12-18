import { Folder } from "lucide-react";
import { useEffect, useMemo } from "react";
import { useEventLoop } from "@/lib/events";
import { ownApi, setAgentBase } from "@/lib/api";
import { AgentPage } from "@/pages/Agent";
import { AGENT_SERVER_PREFIX, useRecordAt } from "@/pages/agent/Cards";
import type { AgentFolder } from "@/pages/agent/attach";
import type { ColumnTab } from "@/pages/agent/SideColumn";
import { FilesTab } from "@/pages/hub/Files";
import { agentPagePath, hubPath, sessionApiBase, sessionPagePath } from "@/pages/hub/paths";
import { HubSidebar, useHubAgents } from "@/pages/hub/Sidebar";

export { agentInstrument, agentPagePath, agentSession, sessionApiBase, sessionPagePath } from "@/pages/hub/paths";

/** An Agent page served by the Hub: the same page a microscope computer shows,
 * with every call sent where `setApiBase` says (set before this renders),
 * and the Hub's sidebar beside it, to go to another agent in one click.
 * With *name*, an instrument's, passed through the Hub to its gateway, which
 * decides what is done from here. Without, a session with no instrument,
 * served by its own Agent Server on the hub computer. An agent that runs on the
 * hub computer also gets a Files tab: what is in its own work folder. */
export function InstrumentAgentPage({ name, session }: { name?: string; session?: string }) {
  useEventLoop();
  const agents = useHubAgents();
  // The session on this hub computer, whose files the Hub can show.
  const onHubPc = session ?? agents.data?.agents.find((a) => a.instrument === name && a.state !== "ended")?.session_id;
  const here = name !== undefined ? agentPagePath(name) : sessionPagePath(session ?? "");
  useEffect(() => {
    // A link on the page to another page (the microscope, a lamella): those
    // are not served here, so the address stays this page's.
    const stay = () => {
      if (location.pathname !== here) history.replaceState(null, "", here);
    };
    addEventListener("popstate", stay);
    return () => removeEventListener("popstate", stay);
  }, [here]);
  // An agent with no instrument has no experiment: what a person attaches
  // goes to its own folder, through the Hub.
  const folder = useMemo<AgentFolder | undefined>(() => {
    if (!session) return undefined;
    const at = `/hub/sessions/${encodeURIComponent(session)}/files`;
    return {
      uploadTo: `${at}/upload`,
      files: () => ownApi<{ files: { path: string; size: number }[] }>(at).then((found) => found.files),
    };
  }, [session]);
  const extraTabs = useMemo<ColumnTab[]>(
    () =>
      onHubPc
        ? [{ id: "files", label: "Files", icon: <Folder size={14} />, render: () => <FilesTab session={onHubPc} /> }]
        : [],
    [onHubPc],
  );
  // An instrument's newest agent here: one that keeps its record on this hub
  // computer is read here, and only acts through the gateway.
  const row = name !== undefined ? agents.data?.agents.find((a) => a.instrument === name) : undefined;
  const recordHere = row?.record_at === "hub" ? row.session_id : null;
  // One the instrument's gateway runs may keep its record on the gateway's
  // Agent Server.
  const recordAt = useRecordAt();
  if (name !== undefined && (agents.isPending || recordAt === undefined)) return null;
  const onGateway = !recordHere && name !== undefined && recordAt === "host";
  setAgentBase(
    recordHere
      ? sessionApiBase(recordHere)
      : onGateway
        ? `/hub/instruments/${encodeURIComponent(name)}${AGENT_SERVER_PREFIX}`
        : null,
  );
  return (
    <div className="flex h-full flex-col overflow-hidden sm:flex-row">
      <HubSidebar current={{ instrument: name, session }} go={(to) => location.assign(hubPath(to))} />
      <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-auto">
        {recordHere && row?.state === "away" && (
          <div className="border-b px-4 py-2 text-[13px] text-[var(--fibsem-warn-color)]">
            {row.why === "waiting for the instrument"
              ? `Waiting for ${name}: the agent can read, plan and talk, and acts once ${name} answers.`
              : `${name} is out of reach: the agent can read, plan and talk, but can't act until it's back.`}
          </div>
        )}
        <AgentPage
          key={recordHere ?? (onGateway ? "agent-server" : "gateway")}
          extraTabs={extraTabs}
          noInstrument={name === undefined}
          folder={folder}
        />
      </div>
    </div>
  );
}
