import { Folder } from "lucide-react";
import { useEffect, useMemo } from "react";
import { useEventLoop } from "@/lib/events";
import { ownApi } from "@/lib/api";
import { AgentPage } from "@/pages/Agent";
import type { AgentFolder } from "@/pages/agent/attach";
import type { ColumnTab } from "@/pages/agent/SideColumn";
import { AgentFolders } from "@/pages/hub/AgentFolders";
import { FilesTab } from "@/pages/hub/Files";
import { agentPagePath, hubPath, sessionPagePath } from "@/pages/hub/paths";
import { HubSidebar, useHubAgents } from "@/pages/hub/Sidebar";

export { agentInstrument, agentPagePath, agentSession, sessionApiBase, sessionPagePath } from "@/pages/hub/paths";

/** An Agent page served by the Hub: the same page a microscope computer shows,
 * with every call sent where `setApiBase` says (set before this renders),
 * and the Hub's sidebar beside it, to go to another agent in one click.
 * With *name*, an instrument's, passed through the Hub to its gateway, which
 * decides what is done from here. Without, a session with no instrument,
 * served by its own Agent Server on the hub computer. An agent that runs on the
 * hub computer also gets a Files tab: what is in its own work folder, and,
 * with no instrument, its data folders and one more to give it. */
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
        ? [
            {
              id: "files",
              label: "Files",
              icon: <Folder size={14} />,
              render: () => (
                <div className="flex flex-col gap-2.5">
                  <AgentFolders session={onHubPc} />
                  <FilesTab session={onHubPc} />
                </div>
              ),
            },
          ]
        : [],
    [onHubPc],
  );
  return (
    <div className="flex h-full flex-col overflow-hidden sm:flex-row">
      <HubSidebar current={{ instrument: name, session }} go={(to) => location.assign(hubPath(to))} />
      <div className="min-h-0 min-w-0 flex-1 overflow-auto">
        <AgentPage extraTabs={extraTabs} noInstrument={name === undefined} folder={folder} />
      </div>
    </div>
  );
}
