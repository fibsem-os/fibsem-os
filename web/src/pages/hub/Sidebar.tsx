import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { MessageSquare, Plus, Square } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { ownApi } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import { type Given, givenWords } from "@/pages/hub/Given";
import { agentPagePath, type Go, sessionPagePath, type Tab } from "@/pages/hub/paths";

export interface Piece {
  status: string;
  detail?: string;
  since?: number;
}

/** An instrument as the hub last read it (`fibsem.hub.hub.InstrumentState`). */
export interface Instrument {
  name: string;
  url: string | null;
  ssh: string | null;
  paired: boolean;
  reachable: boolean | null;
  since: number | null;
  why: string | null;
  gateway: {
    mode?: "off" | "running";
    version?: string;
    app?: string;
    experiment?: string;
    since?: number;
  } | null;
  agent: {
    session_id?: string;
    state?: "running" | "waiting";
    playbook?: string;
    goal?: string;
    level?: string;
  } | null;
  /** Its tunnel, when the Hub opens one: the port on this PC that reaches
   * its gateway. */
  tunnel: { open?: boolean; gateway_port?: number } | null;
  health: { app?: Piece; microscope?: Piece } | null;
  api_version: string | null;
  // False when its gateway is a version this Hub was not written for.
  same_version: boolean | null;
}

export interface HubState {
  instruments: Instrument[];
  /** This hub PC's simulated instrument: whether the Hub runs it now, and
   * whether it is in the list. */
  simulator: { name: string; running: boolean; listed: boolean } | null;
}

/** The statuses that need someone's eye, and how each reads. */
export const UNWELL: Record<string, string> = {
  slow: "Slow",
  not_answering: "Not answering",
  halted: "Halted",
  fault: "Fault",
  unknown: "Can't tell",
};
export type Colour = "ok" | "warn" | "off";

export function Dot({ colour }: { colour: Colour }) {
  return (
    <span
      aria-hidden
      className={cn(
        "inline-block size-2 shrink-0 rounded-full",
        colour === "ok"
          ? "bg-[var(--fibsem-ok-color)]"
          : colour === "warn"
            ? "bg-[var(--fibsem-semantic-warning-color)]"
            : "bg-[var(--fibsem-pending-color)]",
      )}
    />
  );
}

export const unwell = (i: Instrument) =>
  [i.health?.app, i.health?.microscope].some((p) => p && p.status in UNWELL);

/** An instrument in one dot: grey while it can't be read, amber when it needs
 * someone, green otherwise. */
export function colour(i: Instrument): Colour {
  if (!i.reachable) return "off";
  if (!i.paired || unwell(i) || i.agent?.state === "waiting") return "warn";
  return "ok";
}

/** An agent on this hub PC, for an instrument or for none
 * (`fibsem.hub.agents`). */
export interface HubPcAgent {
  instrument: string | null;
  session_id: string;
  state: "running" | "waiting" | "away" | "ended";
  why: string | null;
  started?: string | null;
  playbook?: string;
  goal?: string | null;
  level?: string;
  who?: string | null;
  budget_usd?: number | null;
  resumed?: boolean;
  settings?: Given | null;
  /** Whether the Hub serves its Agent page itself. */
  page: boolean;
}

export interface HubPcAgents {
  /** How many agents with no instrument run at once. */
  limit: number;
  agents: HubPcAgent[];
  at_this_pc: boolean;
  default_budget_usd: number | null;
}

export const useHubAgents = () =>
  useQuery({
    queryKey: ["hub/agents"],
    queryFn: () => ownApi<HubPcAgents>("/hub/agents"),
    refetchInterval: 2000,
  });

export const NO_INSTRUMENT = "No instrument";

export function NavRow({
  current,
  onClick,
  children,
}: {
  current: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      onClick={onClick}
      aria-current={current ? "page" : undefined}
      className={cn(
        "flex w-full cursor-pointer items-center gap-2.5 rounded border-0 px-3 py-1.5 text-left text-[13px]",
        current
          ? "bg-accent text-foreground"
          : "bg-transparent text-muted-foreground hover:bg-accent hover:text-foreground",
      )}
    >
      {children}
    </button>
  );
}

const ROW =
  "group flex items-center rounded text-[13px] text-muted-foreground hover:bg-accent hover:text-foreground";
const ROW_MAIN =
  "flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 border-0 bg-transparent px-3 py-1.5 text-left text-inherit no-underline";
const ROW_ACTION =
  "mr-1.5 flex shrink-0 cursor-pointer rounded border-0 bg-transparent p-1 text-muted-foreground hover:text-foreground";

/** An instrument in one line: why it can't be used, else its agent. */
function instrumentLine(i: Instrument, onHubPc?: HubPcAgent): string {
  if (i.reachable === null) return "Reading…";
  if (!i.reachable) return "Not Available";
  if (!i.paired) return "Not paired";
  if (!i.agent && !onHubPc) return "No agent";
  const goal = (onHubPc?.goal ?? i.agent?.goal ?? "").split("\n")[0];
  if ((onHubPc?.state ?? i.agent?.state) === "waiting") return goal ? `Waiting · ${goal}` : "Agent waiting";
  return goal ? `Agent · ${goal}` : "Agent running";
}

/** An agent with no instrument in one line. */
function agentLine(a: HubPcAgent): string {
  if (a.state === "ended") return "ended";
  if (a.state === "waiting") return "waiting on you";
  return a.started ? `running · since ${fmt.clock(a.started)}` : "running";
}

/** Everything else about an agent, said on hover. */
const about = (a: HubPcAgent) =>
  [
    a.goal || "No goal given",
    a.budget_usd != null && `budget $${a.budget_usd}`,
    ...givenWords(a.settings),
    a.who,
    a.started && `${a.resumed ? "resumed" : "started"} ${fmt.when(a.started)}`,
    a.state === "ended" && `ended: ${a.why ?? "it ended"}`,
  ]
    .filter(Boolean)
    .join("\n");

const ENDED_SHOWN = 3;
const ORDER = { waiting: 0, running: 1, away: 1, ended: 2 };

/** An agent with no instrument: its row opens its Agent page, and a running
 * one can be ended from here. */
function AgentRow({ agent, current }: { agent: HubPcAgent; current: boolean }) {
  const client = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const end = useMutation({
    mutationFn: () =>
      ownApi<unknown>(`/hub/agents/${encodeURIComponent(agent.session_id)}/end`, { method: "POST", body: "{}" }),
    onSuccess: () => {
      setConfirm(false);
      client.invalidateQueries({ queryKey: ["hub/agents"] });
    },
  });
  const ended = agent.state === "ended";
  return (
    <div className={cn(ROW, current && "bg-accent text-foreground")}>
      <a
        href={sessionPagePath(agent.session_id)}
        aria-current={current ? "page" : undefined}
        title={about(agent)}
        className={ROW_MAIN}
      >
        <Dot colour={ended ? "off" : agent.state === "running" ? "ok" : "warn"} />
        <span className="flex min-w-0 flex-col">
          <span className={cn("line-clamp-2 break-words", !ended && "text-foreground")}>
            {(agent.goal ?? "").split("\n")[0] || "No goal given"}
          </span>
          <span className="truncate text-xs text-muted-foreground">{agentLine(agent)}</span>
        </span>
      </a>
      {!ended && (
        <button
          title="End the agent"
          aria-label="End the agent"
          onClick={() => setConfirm(true)}
          className={cn(ROW_ACTION, "opacity-0 group-hover:opacity-100 focus:opacity-100")}
        >
          <Square size={12} />
        </button>
      )}
      <Dialog
        open={confirm}
        onOpenChange={(open) => {
          setConfirm(open);
          if (!open) end.reset();
        }}
      >
        <DialogContent title="End the agent?" className="w-[min(460px,calc(100vw-32px))]">
          <div className="flex flex-col gap-2 px-4 py-3.5 text-[13px] text-foreground">
            <p className="m-0">The agent stops now. Its session stays in Sessions, where it can be resumed.</p>
            {end.error && <p className="m-0 text-destructive">{(end.error as Error).message}</p>}
            <div className="flex justify-end gap-2.5 pt-2">
              <Button onClick={() => setConfirm(false)}>Cancel</Button>
              <Button variant="danger" disabled={end.isPending} onClick={() => end.mutate()}>
                {end.isPending ? "Ending…" : "End the agent"}
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}

function GroupHead({ label, add, onAdd }: { label: string; add: string; onAdd: () => void }) {
  return (
    <div className="flex items-center justify-between px-3 pt-1 pb-1">
      <span className="text-xs font-semibold text-muted-foreground">{label}</span>
      <Button variant="ghost" className="px-1.5 py-1" title={add} aria-label={add} onClick={onAdd}>
        <Plus size={14} />
      </Button>
    </div>
  );
}

const PAGES: [Tab, string][] = [
  ["sessions", "Sessions"],
  ["history", "History"],
  ["pairing", "Browsers"],
  ["customise", "Customise"],
  ["settings", "Settings"],
];

/** The Hub's sidebar, the same on its own page and on every Agent page it
 * serves: the instruments, always listed, each with its agent; under them
 * the agents with no instrument; then the Hub's other pages. *current* is
 * what the page beside it shows, and *go* opens a part of the Hub's page. */
export function HubSidebar({
  current,
  go,
  simulator,
}: {
  current: { tab?: Tab; instrument?: string | null; session?: string };
  go: (to: Go) => void;
  /** The "Start a simulator" row, where the page can start one. */
  simulator?: { pending: boolean; hint: string; start: () => void };
}) {
  const hub = useQuery({
    queryKey: ["hub"],
    queryFn: () => ownApi<HubState>("/hub"),
    refetchInterval: 2000,
  });
  const found = useHubAgents();
  const health = useQuery({
    queryKey: ["hub/health"],
    queryFn: () => fetch("/health").then((r) => r.json() as Promise<{ version: string }>),
    staleTime: Infinity,
  });
  const instruments = hub.data?.instruments ?? [];
  const agents = found.data?.agents ?? [];
  const onHubPc = (name: string) => agents.find((a) => a.instrument === name && a.state !== "ended");
  const plain = agents
    .filter((a) => a.instrument === null)
    .sort((a, b) => ORDER[a.state] - ORDER[b.state]);
  const shown = [
    ...plain.filter((a) => a.state !== "ended"),
    ...plain.filter((a) => a.state === "ended").slice(0, ENDED_SHOWN),
  ];
  return (
    <nav className="flex shrink-0 flex-col gap-0.5 overflow-y-auto border-b border-border px-3 py-3 sm:w-60 sm:border-r sm:border-b-0 sm:py-5">
      <div className="px-3 pb-3">
        <div className="text-[15px] font-semibold">Agent Hub</div>
        <div className="text-xs text-muted-foreground">{location.host}</div>
      </div>
      <GroupHead label="Instruments" add="New instrument" onAdd={() => go({ add: "instrument" })} />
      <div className="flex gap-0.5 overflow-x-auto sm:flex-col sm:overflow-x-visible">
        {instruments.map((i) => {
          const agent = onHubPc(i.name);
          const picked = current.instrument === i.name;
          return (
            <div key={i.name} className={cn(ROW, picked && "bg-accent text-foreground")}>
              <button
                aria-current={picked ? "page" : undefined}
                title={agent ? about(agent) : (i.agent?.goal ?? undefined)}
                onClick={() => go({ tab: "instruments", instrument: i.name })}
                className={ROW_MAIN}
              >
                <Dot colour={colour(i)} />
                <span className="flex min-w-0 flex-col">
                  <span className="truncate text-foreground">{i.name}</span>
                  <span className="truncate text-xs text-muted-foreground">{instrumentLine(i, agent)}</span>
                </span>
              </button>
              {(agent || i.agent) && i.paired && i.reachable && (
                <a
                  href={agentPagePath(i.name)}
                  title="Open the Agent page"
                  aria-label={`Open the Agent page of ${i.name}`}
                  className={ROW_ACTION}
                >
                  <MessageSquare size={13} />
                </a>
              )}
            </div>
          );
        })}
        {hub.data && instruments.length === 0 && (
          <span className="px-3 py-1.5 text-xs text-muted-foreground">None yet</span>
        )}
        {simulator && hub.data?.simulator && !hub.data.simulator.listed && instruments.length > 0 && (
          <NavRow current={false} onClick={simulator.start}>
            <Plus size={12} className="shrink-0" />
            <span title={simulator.hint}>{simulator.pending ? "Starting the simulator…" : "Start a simulator"}</span>
          </NavRow>
        )}
      </div>
      <div className="mt-2">
        <GroupHead label="Agents" add="New agent" onAdd={() => go({ add: "agent" })} />
      </div>
      <div className="flex gap-0.5 overflow-x-auto sm:flex-col sm:overflow-x-visible">
        {shown.map((a) => (
          <AgentRow key={a.session_id} agent={a} current={current.session === a.session_id} />
        ))}
        {found.data && shown.length === 0 && (
          <span className="px-3 py-1.5 text-xs text-muted-foreground">None running</span>
        )}
      </div>
      <div className="mt-3 flex gap-0.5 border-t border-border pt-3 sm:flex-col">
        {PAGES.map(([tab, label]) => (
          <NavRow key={tab} current={current.tab === tab} onClick={() => go({ tab })}>
            {label}
          </NavRow>
        ))}
      </div>
      <div className="mt-auto hidden px-3 pt-4 text-xs text-muted-foreground sm:block">
        {health.data && <div>fibsemOS {health.data.version}</div>}
      </div>
    </nav>
  );
}
