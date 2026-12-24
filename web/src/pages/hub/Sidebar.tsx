import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ListFilter, Menu, MessageSquare, MoreHorizontal, PanelLeftClose, Pin, Plus } from "lucide-react";
import { type CSSProperties, type ReactNode, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { MENU_ITEM, MenuAt } from "@/components/ui/menu";
import { ownApi } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import { Choice } from "@/pages/Events";
import { Field, FIELD } from "@/pages/gateway/AgentCard";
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
  /** Its tunnel, when the Hub opens one: the port on this computer that reaches
   * its gateway. */
  tunnel: { open?: boolean; gateway_port?: number } | null;
  health: { app?: Piece; microscope?: Piece } | null;
  api_version: string | null;
  // False when its gateway is a version this Hub was not written for.
  same_version: boolean | null;
}

export interface HubState {
  instruments: Instrument[];
  /** This hub computer's simulated instrument: whether the Hub runs it now, and
   * whether it is in the list. */
  simulator: { name: string; running: boolean; listed: boolean } | null;
}

/** The statuses that need someone's eye, and how each reads. */
export const UNWELL: Record<string, string> = {
  slow: "Slow",
  not_answering: "Not answering",
  halted: "Halted",
  fault: "Fault",
  shared: "Shared",
  unknown: "Can't tell",
};
export type Colour = "ok" | "warn" | "bad" | "hold" | "off";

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
            : colour === "bad"
              ? "bg-[var(--fibsem-error-color)]"
              : colour === "hold"
                ? "border border-[var(--fibsem-ok-color)]"
                : "bg-[var(--fibsem-pending-color)]",
      )}
    />
  );
}

export const unwell = (i: Instrument) => [i.health?.app, i.health?.microscope].some((p) => p && p.status in UNWELL);

/** An instrument in one dot: grey while it can't be used (not read, or not
 * paired), red when a part of it is unwell, a ring while its agent is paused
 * (waiting for its app, not for a person), green otherwise. Amber is kept for
 * an agent that waits on a person. */
export function colour(i: Instrument): Colour {
  if (!i.reachable || !i.paired) return "off";
  if (unwell(i)) return "bad";
  if (i.agent?.state === "waiting") return "hold";
  return "ok";
}

/** An agent on this hub computer, for an instrument or for none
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
  /** Whether it asked a person and has stopped until they answer. */
  waits?: boolean;
  /** Once ended: whether a person asked for the end. */
  asked?: boolean;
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

export function NavRow({ current, onClick, children }: { current: boolean; onClick: () => void; children: ReactNode }) {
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

const ROW = "group flex items-center rounded text-[13px] text-muted-foreground hover:bg-accent hover:text-foreground";
const ROW_MAIN =
  "flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 border-0 bg-transparent px-3 py-1.5 text-left text-inherit no-underline";
const ROW_ACTION =
  "mr-1.5 flex shrink-0 cursor-pointer rounded border-0 bg-transparent p-1 text-muted-foreground hover:text-foreground";

/** An instrument in one line: why it can't be used, else its agent. */
export function instrumentLine(i: Instrument, onHubPc?: HubPcAgent): string {
  if (i.reachable === null) return "Reading…";
  // Its agent here keeps going and asks for the slot again once it answers.
  if (!i.reachable) return onHubPc ? "Link down, trying again" : "Not Available";
  if (!i.paired) return "Not paired";
  if (!i.agent && !onHubPc) return "No agent";
  if (onHubPc?.state === "away") return "Link down, trying again";
  const goal = (onHubPc?.goal ?? i.agent?.goal ?? "").split("\n")[0];
  if ((onHubPc?.state ?? i.agent?.state) === "waiting") return goal ? `Paused · ${goal}` : "Agent paused";
  return goal ? `Agent · ${goal}` : "Agent running";
}

/** Everything else about an instrument's agent on the hub computer, said on hover. */
const about = (a: HubPcAgent) =>
  [
    a.goal || "No goal given",
    a.budget_usd != null && `budget $${a.budget_usd}`,
    ...givenWords(a.settings),
    a.who,
    a.started && `${a.resumed ? "resumed" : "started"} ${fmt.when(a.started)}`,
  ]
    .filter(Boolean)
    .join("\n");

/** A session with no instrument as the sidebar's list has it
 * (`fibsem.hub.sessions.recent`). */
interface RecentSession {
  session_id: string;
  started: string | null;
  goal: string | null;
  who?: string | null;
  spent_usd?: number | null;
  status_reason?: string | null;
  last_budget_usd?: number | null;
  settings?: Given | null;
  /** The name a person gave it here, and whether they pinned it. */
  title: string | null;
  pinned: boolean;
}

const useRecent = () =>
  useQuery({
    queryKey: ["hub/agents/recent"],
    queryFn: () => ownApi<{ sessions: RecentSession[] }>("/hub/agents/recent"),
    refetchInterval: 5000,
  });

/** One row of the Agents list: a session, and its agent while it runs. */
interface Listed {
  id: string;
  /** "waiting": it asked a person and stopped; "paused": parked by the Hub. */
  state: "running" | "waiting" | "paused" | "ended";
  title: string | null;
  goal: string | null;
  started: string | null;
  pinned: boolean;
  budget: number | null;
  about: string;
}

const ORDER = { waiting: 0, running: 1, paused: 1, ended: 2 };

const stateOf = (a: HubPcAgent): Listed["state"] =>
  a.waits ? "waiting" : a.state === "waiting" ? "paused" : "running";

/** How the Agents list is ordered under the pinned ones, and which of its
 * rows are left out; kept per browser. */
type Sort = "needs" | "newest" | "name";
interface AgentsView {
  sort: Sort;
  /** "running" and "ended": the rows left out. */
  off: string[];
}
const VIEW_KEY = "fibsem.hub.sidebar.agents";
const SORTS: [Sort, string][] = [
  ["needs", "Needs you first"],
  ["newest", "Newest first"],
  ["name", "Name"],
];

function savedView(): AgentsView {
  try {
    const kept = JSON.parse(loadSide(VIEW_KEY) ?? "{}");
    return {
      sort: SORTS.some(([sort]) => sort === kept.sort) ? kept.sort : "needs",
      off: Array.isArray(kept.off) ? kept.off.filter((key: unknown) => key === "running" || key === "ended") : [],
    };
  } catch {
    return { sort: "needs", off: [] };
  }
}

/** The Agents list: pinned first, then as *view* orders them (by default
 * waiting, running and the ones that ended, newest first). A row *view*
 * leaves out is still listed while it is pinned or waits on a person. An
 * agent the Hub runs now says its own state. */
function listed(recent: RecentSession[] | undefined, agents: HubPcAgent[], view: AgentsView): Listed[] {
  const live = new Map(
    agents.filter((a) => a.instrument === null && a.state !== "ended").map((a) => [a.session_id, a]),
  );
  const rows: Listed[] = (recent ?? []).map((r) => {
    const agent = live.get(r.session_id);
    live.delete(r.session_id);
    return {
      id: r.session_id,
      state: agent ? stateOf(agent) : "ended",
      title: r.title,
      goal: r.goal,
      started: r.started,
      pinned: r.pinned,
      budget: r.last_budget_usd ?? null,
      about: [
        agent?.waits ? "Waiting on you" : agent?.state === "waiting" ? "Paused" : null,
        r.goal || "No goal given",
        ...givenWords(r.settings),
        r.who,
        r.started && `started ${fmt.when(r.started)}`,
        !agent && r.status_reason,
        r.spent_usd != null && `$${r.spent_usd.toFixed(2)}`,
      ]
        .filter(Boolean)
        .join("\n"),
    };
  });
  // An agent started a moment ago, before the list was read again.
  for (const a of live.values())
    rows.unshift({
      id: a.session_id,
      state: stateOf(a),
      title: null,
      goal: a.goal ?? null,
      started: a.started ?? null,
      pinned: false,
      budget: a.budget_usd ?? null,
      about: a.goal || "No goal given",
    });
  const kept = rows.filter(
    (row) => row.pinned || row.state === "waiting" || !view.off.includes(row.state === "ended" ? "ended" : "running"),
  );
  const rank = (row: Listed) => (row.pinned ? -1 : view.sort === "needs" ? ORDER[row.state] : 0);
  const called = (row: Listed) => (row.title || row.goal || "").toLowerCase();
  return kept
    .map((row, at) => ({ row, at }))
    .sort(
      (a, b) =>
        rank(a.row) - rank(b.row) ||
        (view.sort === "name" ? called(a.row).localeCompare(called(b.row)) : 0) ||
        a.at - b.at,
    )
    .map(({ row }) => row);
}

/** When it started, short: the time today, else the day. */
const startedShort = (started: string | null) =>
  !started ? "" : fmt.day(started) === "Today" ? fmt.clock(started, true) : fmt.day(started);

type Asked = "rename" | "resume" | "end" | "keep" | "notes" | "unkeep" | null;

/** A persistent agent (fibsem.hub.persistent): one agent with no instrument
 * kept over many sessions, by name. */
export interface Kept {
  name: string;
  events: boolean;
  session_id: string | null;
}

/** The Hub's persistent agents. */
export function useKept() {
  return useQuery({
    queryKey: ["hub/persistent"],
    queryFn: () => ownApi<{ agents: Kept[] }>("/hub/persistent"),
    refetchInterval: 5000,
  });
}

const keptPath = (name: string) => `/hub/persistent/${encodeURIComponent(name)}`;

/** An agent with no instrument: its row opens its Agent page, and its menu
 * (the … button, or a right click) renames, pins, resumes or ends it, and
 * keeps it as a persistent agent. *kept* is the persistent agent whose
 * current session it is. */
function AgentRow({ agent, current, kept }: { agent: Listed; current: boolean; kept?: Kept }) {
  const client = useQueryClient();
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [asked, setAsked] = useState<Asked>(null);
  const [title, setTitle] = useState("");
  const [budget, setBudget] = useState("");
  const [notes, setNotes] = useState<string | null>(null);
  const at = `/hub/sessions/${encodeURIComponent(agent.id)}`;
  const again = () => {
    client.invalidateQueries({ queryKey: ["hub/agents"] });
    client.invalidateQueries({ queryKey: ["hub/agents/recent"] });
    client.invalidateQueries({ queryKey: ["hub/sessions"] });
    client.invalidateQueries({ queryKey: ["hub/persistent"] });
  };
  const done = () => {
    setAsked(null);
    again();
  };
  const keep = useMutation({
    mutationFn: () =>
      ownApi<unknown>("/hub/persistent", {
        method: "POST",
        body: JSON.stringify({ name: title.trim(), session_id: agent.id }),
      }),
    onSuccess: done,
  });
  const kept_ = useMutation({
    mutationFn: (what: "wake" | "events" | "unkeep" | "notes") =>
      ownApi<unknown>(
        what === "wake"
          ? `${keptPath(kept!.name)}/wake`
          : what === "notes"
            ? `${keptPath(kept!.name)}/notes`
            : keptPath(kept!.name),
        what === "wake"
          ? { method: "POST", body: "{}" }
          : what === "events"
            ? { method: "PUT", body: JSON.stringify({ events: !kept!.events }) }
            : what === "notes"
              ? { method: "PUT", body: JSON.stringify({ notes }) }
              : { method: "DELETE" },
      ),
    onSuccess: done,
  });
  const openNotes = async () => {
    setNotes(null);
    setAsked("notes");
    setNotes((await ownApi<{ notes: string }>(`${keptPath(kept!.name)}/notes`)).notes);
  };
  const mark = useMutation({
    mutationFn: (body: { title?: string; pinned?: boolean }) =>
      ownApi<unknown>(`${at}/mark`, { method: "PUT", body: JSON.stringify(body) }),
    onSuccess: () => {
      setAsked(null);
      again();
    },
  });
  const end = useMutation({
    mutationFn: () =>
      ownApi<unknown>(`/hub/agents/${encodeURIComponent(agent.id)}/end`, { method: "POST", body: "{}" }),
    onSuccess: () => {
      setAsked(null);
      again();
    },
  });
  const resume = useMutation({
    mutationFn: () =>
      ownApi<unknown>("/hub/agents/resume", {
        method: "POST",
        body: JSON.stringify({ session_id: agent.id, ...(budget.trim() ? { budget_usd: budget.trim() } : {}) }),
      }),
    onSuccess: () => {
      again();
      location.assign(sessionPagePath(agent.id));
    },
  });
  const ended = agent.state === "ended";
  const goal = (agent.goal ?? "").split("\n")[0];
  const name = kept?.name || agent.title || goal;
  const close = () => {
    setAsked(null);
    mark.reset();
    end.reset();
    resume.reset();
    keep.reset();
    kept_.reset();
  };
  const pick = (what: () => void) => () => {
    setMenu(null);
    what();
  };
  const failed = (mark.error ?? end.error ?? resume.error ?? keep.error ?? kept_.error) as Error | null;
  return (
    <div
      className={cn(ROW, (current || menu) && "bg-accent text-foreground")}
      onContextMenu={(event) => {
        event.preventDefault();
        setMenu({ x: event.clientX, y: event.clientY });
      }}
    >
      <a
        href={sessionPagePath(agent.id)}
        aria-current={current ? "page" : undefined}
        title={agent.about}
        className={ROW_MAIN}
      >
        <Dot colour={ended ? "off" : agent.state === "waiting" ? "warn" : agent.state === "paused" ? "hold" : "ok"} />
        <span className={cn("min-w-0 flex-1 truncate", !ended && "text-foreground")}>{name || "No goal"}</span>
        <span className="shrink-0 text-[11px] text-muted-foreground tabular-nums">{startedShort(agent.started)}</span>
        {agent.pinned && <Pin size={11} className="shrink-0 text-muted-foreground" aria-label="Pinned" />}
      </a>
      <button
        title="More"
        aria-label={`More for ${name || "this agent"}`}
        aria-haspopup="menu"
        onClick={(event) => {
          const box = event.currentTarget.getBoundingClientRect();
          setMenu({ x: box.right + 4, y: box.top });
        }}
        className={cn(ROW_ACTION, "opacity-0 group-hover:opacity-100 focus:opacity-100", menu && "opacity-100")}
      >
        <MoreHorizontal size={13} />
      </button>
      {menu && (
        <MenuAt at={menu} onClose={() => setMenu(null)}>
          {kept && ended && (
            <button role="menuitem" className={MENU_ITEM} onClick={pick(() => kept_.mutate("wake"))}>
              Wake
            </button>
          )}
          {!kept && ended && (
            <button
              role="menuitem"
              className={MENU_ITEM}
              onClick={pick(() => {
                setBudget(agent.budget != null ? String(agent.budget) : "");
                setAsked("resume");
              })}
            >
              Resume…
            </button>
          )}
          <button
            role="menuitem"
            className={MENU_ITEM}
            onClick={pick(() => {
              setTitle(agent.title ?? goal);
              setAsked("rename");
            })}
          >
            Rename
          </button>
          <button role="menuitem" className={MENU_ITEM} onClick={pick(() => mark.mutate({ pinned: !agent.pinned }))}>
            {agent.pinned ? "Unpin" : "Pin"}
          </button>
          {!ended && (
            <button role="menuitem" className={MENU_ITEM} onClick={pick(() => setAsked("end"))}>
              End
            </button>
          )}
          {kept ? (
            <>
              <button role="menuitem" className={MENU_ITEM} onClick={pick(openNotes)}>
                Notes…
              </button>
              <button
                role="menuitemcheckbox"
                aria-checked={kept.events}
                className={MENU_ITEM}
                onClick={pick(() => kept_.mutate("events"))}
              >
                {kept.events ? "✓ " : ""}Wake on the Hub's events
              </button>
              <button role="menuitem" className={MENU_ITEM} onClick={pick(() => setAsked("unkeep"))}>
                Stop keeping
              </button>
            </>
          ) : (
            !ended && (
              <button
                role="menuitem"
                className={MENU_ITEM}
                title="Keep it as a persistent agent: it sleeps when idle, and later sessions carry on its job with its notes."
                onClick={pick(() => {
                  setTitle(agent.title ?? "");
                  setAsked("keep");
                })}
              >
                Keep…
              </button>
            )
          )}
        </MenuAt>
      )}
      <Dialog open={asked !== null} onOpenChange={(open) => !open && close()}>
        <DialogContent
          title={
            asked === "rename"
              ? "Rename"
              : asked === "resume"
                ? "Resume the agent"
                : asked === "keep"
                  ? "Keep this agent"
                  : asked === "notes"
                    ? `${kept?.name}'s notes`
                    : asked === "unkeep"
                      ? `Stop keeping ${kept?.name}?`
                      : "End the agent?"
          }
          className="w-[min(460px,calc(100vw-32px))]"
        >
          <form
            className="flex flex-col gap-2 px-4 py-3.5 text-[13px] text-foreground"
            onSubmit={(event) => {
              event.preventDefault();
              if (asked === "rename") mark.mutate({ title });
              else if (asked === "resume") resume.mutate();
              else if (asked === "keep") keep.mutate();
              else if (asked === "notes") kept_.mutate("notes");
              else if (asked === "unkeep") kept_.mutate("unkeep");
              else end.mutate();
            }}
          >
            {asked === "rename" && (
              <input
                autoFocus
                value={title}
                maxLength={80}
                aria-label="Name"
                placeholder={goal || "Name"}
                onChange={(event) => setTitle(event.target.value)}
                className={FIELD}
              />
            )}
            {asked === "resume" && (
              <Field label="Budget for this run ($)">
                <input
                  autoFocus
                  inputMode="decimal"
                  value={budget}
                  onChange={(event) => setBudget(event.target.value)}
                  className={FIELD}
                />
              </Field>
            )}
            {asked === "end" && (
              <p className="m-0">The agent stops now. Its session stays in Sessions, where it can be resumed.</p>
            )}
            {asked === "keep" && (
              <input
                autoFocus
                value={title}
                maxLength={40}
                aria-label="Name"
                placeholder="Name"
                onChange={(event) => setTitle(event.target.value)}
                className={FIELD}
              />
            )}
            {asked === "notes" && (
              <textarea
                autoFocus
                rows={10}
                aria-label="Notes"
                value={notes ?? ""}
                disabled={notes === null}
                onChange={(event) => setNotes(event.target.value)}
                className={cn(FIELD, "font-mono text-xs")}
              />
            )}
            {asked === "unkeep" && (
              <p className="m-0">This session carries on until it ends. Nothing wakes it by name after.</p>
            )}
            {failed && <p className="m-0 text-destructive">{failed.message}</p>}
            <div className="flex justify-end gap-2.5 pt-2">
              <Button type="button" onClick={close}>
                Cancel
              </Button>
              {asked === "end" || asked === "unkeep" ? (
                <Button type="submit" variant="danger" disabled={end.isPending || kept_.isPending}>
                  {asked === "unkeep" ? "Stop keeping" : end.isPending ? "Ending…" : "End the agent"}
                </Button>
              ) : (
                <Button
                  type="submit"
                  variant="primary"
                  disabled={
                    mark.isPending ||
                    resume.isPending ||
                    keep.isPending ||
                    kept_.isPending ||
                    (asked === "keep" && !title.trim())
                  }
                >
                  {asked === "rename" || asked === "notes"
                    ? "Save"
                    : asked === "keep"
                      ? "Keep"
                      : resume.isPending
                        ? "Resuming…"
                        : "Resume"}
                </Button>
              )}
            </div>
          </form>
        </DialogContent>
      </Dialog>
    </div>
  );
}

function GroupHead({
  label,
  add,
  onAdd,
  children,
}: {
  label: string;
  add: string;
  onAdd: () => void;
  children?: ReactNode;
}) {
  return (
    <div className="flex items-center gap-0.5 px-3 pt-1 pb-1">
      <span className="flex-1 text-xs font-semibold text-muted-foreground">{label}</span>
      {children}
      <Button variant="ghost" className="px-1.5 py-1" title={add} aria-label={add} onClick={onAdd}>
        <Plus size={14} />
      </Button>
    </div>
  );
}

const MENU_HEAD = "px-2 py-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase";

// The sidebar's width, dragged at its edge and kept per browser.
const SIDE_KEY = "fibsem.hub.sidebar.width";
const SIDE_DEFAULT = 240;
const SIDE_MIN = 180;
const SIDE_MAX = 480;
const sideWidth = (width: number) => Math.round(Math.min(SIDE_MAX, Math.max(SIDE_MIN, width)));

const FOLDED_KEY = "fibsem.hub.sidebar.folded";

function loadSide(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function keepSide(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // A browser that keeps nothing starts from the defaults next time.
  }
}

function savedWidth(): number {
  const kept = Number(loadSide(SIDE_KEY));
  return kept ? sideWidth(kept) : SIDE_DEFAULT;
}

const keepWidth = (width: number) => keepSide(SIDE_KEY, String(width));

const PAGES: [Tab, string][] = [
  ["sessions", "Sessions"],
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
  const kept = useKept();
  const health = useQuery({
    queryKey: ["hub/health"],
    queryFn: () => ownApi<{ version: string }>("/health"),
    staleTime: Infinity,
  });
  const instruments = hub.data?.instruments ?? [];
  const agents = found.data?.agents ?? [];
  const onHubPc = (name: string) => agents.find((a) => a.instrument === name && a.state !== "ended");
  // The agent this hub computer ran for an instrument, when it ended with no person asking.
  const lostOn = (name: string) =>
    agents.find((a) => a.instrument === name && a.state === "ended" && a.asked === false);
  const [width, setWidth] = useState(savedWidth);
  const drag = useRef<{ x: number; width: number } | null>(null);
  const [folded, setFolded] = useState(() => loadSide(FOLDED_KEY) === "1");
  const recent = useRecent();
  const [view, setView] = useState(savedView);
  const [viewAt, setViewAt] = useState<{ x: number; y: number } | null>(null);
  const see = (to: AgentsView) => {
    setView(to);
    keepSide(VIEW_KEY, JSON.stringify(to));
  };
  const shown = listed(recent.data?.sessions, agents, view);
  const fold = (to: boolean) => {
    setFolded(to);
    keepSide(FOLDED_KEY, to ? "1" : "");
  };
  // Folded, it is one button; amber when an agent waits on someone.
  const waiting = shown.filter((a) => a.state === "waiting").length;
  if (folded)
    return (
      <div className="hidden shrink-0 flex-col items-center border-r border-border px-1.5 py-4 sm:flex">
        <Button
          variant="ghost"
          className="relative px-1.5 py-1"
          title={waiting ? `Show the sidebar · ${waiting} waiting on you` : "Show the sidebar"}
          aria-label="Show the sidebar"
          onClick={() => fold(false)}
        >
          <Menu size={16} />
          {waiting > 0 && (
            <span className="absolute top-0.5 right-0.5 size-1.5 rounded-full bg-[var(--fibsem-semantic-warning-color)]" />
          )}
        </Button>
      </div>
    );
  return (
    <div
      className="relative flex shrink-0 flex-col sm:w-[var(--hub-sidebar)]"
      style={{ "--hub-sidebar": `${width}px` } as CSSProperties}
    >
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize the sidebar"
        aria-valuemin={SIDE_MIN}
        aria-valuemax={SIDE_MAX}
        aria-valuenow={width}
        title="Drag to resize; double-click for the default width"
        className="absolute inset-y-0 -right-[3px] z-10 hidden w-[6px] cursor-col-resize hover:bg-primary/40 sm:block"
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId);
          drag.current = { x: event.clientX, width };
        }}
        onPointerMove={(event) => {
          if (drag.current) setWidth(sideWidth(drag.current.width + event.clientX - drag.current.x));
        }}
        onPointerUp={() => {
          drag.current = null;
          keepWidth(width);
        }}
        onDoubleClick={() => {
          setWidth(SIDE_DEFAULT);
          keepWidth(SIDE_DEFAULT);
        }}
      />
      <nav className="flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto border-b border-border px-3 py-3 sm:border-r sm:border-b-0 sm:py-5">
        <div className="flex items-start px-3 pb-3">
          <div className="min-w-0 flex-1">
            <button
              type="button"
              title="The Hub's page"
              onClick={() => go({ tab: "instruments", overview: true })}
              className="cursor-pointer border-0 bg-transparent p-0 text-left text-[15px] font-semibold text-inherit hover:underline"
            >
              Agent Hub
            </button>
            <div className="truncate text-xs text-muted-foreground">{location.host}</div>
          </div>
          <Button
            variant="ghost"
            className="hidden px-1.5 py-1 sm:flex"
            title="Hide the sidebar"
            aria-label="Hide the sidebar"
            onClick={() => fold(true)}
          >
            <PanelLeftClose size={14} />
          </Button>
        </div>
        <GroupHead label="Instruments" add="New instrument" onAdd={() => go({ add: "instrument" })} />
        <div className="flex gap-0.5 overflow-x-auto sm:flex-col sm:overflow-x-visible">
          {instruments.map((i) => {
            const agent = onHubPc(i.name);
            const lost = !agent && !i.agent && i.reachable !== null ? lostOn(i.name) : undefined;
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
                    {lost ? (
                      <span className="truncate text-xs text-destructive" title={lost.why ?? undefined}>
                        Agent ended: {lost.why ?? "no reason given"}
                      </span>
                    ) : (
                      <span className="truncate text-xs text-muted-foreground">{instrumentLine(i, agent)}</span>
                    )}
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
          <GroupHead label="Agents" add="New agent" onAdd={() => go({ add: "agent" })}>
            <Button
              variant="ghost"
              className={cn("px-1.5 py-1", view.off.length > 0 && "text-foreground")}
              title={view.off.length ? "Some agents are hidden" : "Filter and sort"}
              aria-label="Filter and sort the agents"
              aria-haspopup="menu"
              onClick={(event) => {
                const box = event.currentTarget.getBoundingClientRect();
                setViewAt({ x: box.left, y: box.bottom + 4 });
              }}
            >
              <ListFilter size={14} />
            </Button>
            {viewAt && (
              <MenuAt at={viewAt} onClose={() => setViewAt(null)} height={240}>
                <div className="flex flex-col divide-y divide-border">
                  <div className="flex flex-col py-1">
                    <div className={MENU_HEAD}>Show</div>
                    {(
                      [
                        ["running", "Running"],
                        ["ended", "Ended"],
                      ] as const
                    ).map(([key, label]) => (
                      <Choice
                        key={key}
                        on={!view.off.includes(key)}
                        label={label}
                        toggle={() =>
                          see({
                            ...view,
                            off: view.off.includes(key) ? view.off.filter((k) => k !== key) : [...view.off, key],
                          })
                        }
                      />
                    ))}
                  </div>
                  <div className="flex flex-col py-1">
                    <div className={MENU_HEAD}>Sort</div>
                    {SORTS.map(([sort, label]) => (
                      <Choice key={sort} on={view.sort === sort} label={label} toggle={() => see({ ...view, sort })} />
                    ))}
                  </div>
                </div>
              </MenuAt>
            )}
          </GroupHead>
        </div>
        <div className="flex gap-0.5 overflow-x-auto sm:flex-col sm:overflow-x-visible">
          {shown.map((a) => (
            <AgentRow
              key={a.id}
              agent={a}
              current={current.session === a.id}
              kept={kept.data?.agents.find((k) => k.session_id === a.id)}
            />
          ))}
          {found.data && recent.data && shown.length === 0 && (
            <span className="px-3 py-1.5 text-xs text-muted-foreground">None yet</span>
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
    </div>
  );
}
