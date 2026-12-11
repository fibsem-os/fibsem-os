import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, Facts } from "@/components/ui/card";
import { useApi } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import {
  type AgentState,
  dollars,
  ResumeForm,
  type Session,
} from "@/pages/gateway/AgentCard";
import { ErrorLine } from "@/components/ui/status";

/** One start or stop of the app, as the gateway's history file has it. */
export interface Switch {
  at: number;
  // older lines name the modes before the app had one start: window, headless
  to_mode: string;
  from_mode: string;
  who: string;
  via: string;
  result: string;
  app: string | null;
  experiment: string | null;
  window?: boolean | null;
  /** "agent": an agent the operator allowed or denied, or a setting changed;
   * "event": something the gateway noticed itself. Else a start or stop. */
  kind?: string | null;
}

type Kind = "app" | "agent" | "event";
type Entry =
  | { kind: "app"; at: number; switch: Switch }
  | { kind: "agent"; at: number; session: Session; running: boolean };

/** One line of the history in words: what happened to which app. */
export function happened(s: Switch, name: string): string {
  if (s.result.startsWith("refused"))
    return `Refused: ${s.result.replace(/^refused:\s*/, "")}`;
  if (s.result === "started")
    return `Started ${name}${s.window === true ? " with its window" : s.window === false ? " without a window" : ""}`;
  if (s.result === "stopped")
    return s.window ? `Closed ${name}'s window` : `Stopped ${name}`;
  if (s.result === "closed") return `${name}'s window was closed at the computer`;
  const exit = s.result.match(/^exited \((.*)\)$/);
  if (exit) return `${name} ended on its own (exit ${exit[1]})`;
  return s.result;
}

const lastPart = (folder: string) =>
  folder.split(/[\\/]/).filter(Boolean).pop();

/** A session's status in words: what the shared list says, else its end. */
function said(s: Session): string {
  switch (s.status) {
    case "waiting":
      return "waiting for its app";
    case "left":
      return "left unfinished when the gateway closed";
    case "crashed":
      return "stopped without saying why";
    case "running":
      return "running";
    case "ended":
      return s.status_reason ?? s.ended ?? "ended";
    default:
      return s.ended ?? "running";
  }
}

/** Whether a session has stopped for good: Resume may carry it on. */
export const stopped = (s: Session) =>
  s.status ? ["ended", "left", "crashed"].includes(s.status) : s.ended != null;

const ROW =
  "grid grid-cols-1 gap-0.5 border-t border-border py-2 text-[13px] sm:grid-cols-[170px_52px_minmax(0,1fr)_fit-content(40%)] sm:gap-3";

const TAG: Record<Kind, string> = { app: "App", agent: "Agent", event: "Gateway" };

/** Which filter a history line is under: an agent allowed or denied is an
 * Agent line, something the gateway noticed a Gateway line. */
export const lineKind = (s: Switch): Kind =>
  s.kind === "agent" ? "agent" : s.kind === "event" ? "event" : "app";

/** A history line in words: a start or stop as `happened` says it, else
 * the line's own words. */
export const lineWords = (s: Switch, name: string): string =>
  lineKind(s) === "app" ? happened(s, name) : s.result;

function Tag({ kind }: { kind: Kind }) {
  return (
    <span
      className={
        kind === "agent"
          ? "text-[var(--fibsem-agent-mark-color)]"
          : "text-muted-foreground"
      }
    >
      {TAG[kind]}
    </span>
  );
}

function AppRow({ s, name }: { s: Switch; name: string }) {
  const kind = lineKind(s);
  return (
    <div className={ROW}>
      <span className="text-muted-foreground tabular-nums">
        {fmt.when(s.at)}
      </span>
      <Tag kind={kind} />
      <span
        className={cn(
          "min-w-0 break-words",
          s.result.startsWith("refused") &&
            "text-[var(--fibsem-semantic-warning-color)]",
        )}
      >
        {lineWords(s, name)}
        {s.experiment && (
          <span className="text-muted-foreground" title={s.experiment}>
            {" "}
            · {lastPart(s.experiment)}
          </span>
        )}
      </span>
      <span className="text-muted-foreground">
        {s.via ? `${s.who} · ${s.via}` : s.who}
      </span>
    </div>
  );
}

export function AgentRow({
  session,
  running,
  canResume,
  ready,
  where,
  resumePath,
  noLevel,
}: {
  session: Session;
  running: boolean;
  canResume: boolean;
  ready: string | null;
  /** The row's last column, in place of how it was started: on the Hub's
   * page, which instrument and which computer. */
  where?: ReactNode;
  resumePath?: string;
  /** A session with no instrument: resumed with no level. */
  noLevel?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [resuming, setResuming] = useState(false);
  const status = running ? "running" : said(session);
  const rows: [string, ReactNode][] = [
    [
      "Playbook",
      <>
        {session.playbook ?? "–"}
        {session.playbook_hash && (
          <span className="text-muted-foreground">
            {" "}
            · {session.playbook_hash}
          </span>
        )}
      </>,
    ],
    ["Goal", session.goal ?? "None given"],
    ["Spent", session.spent_usd != null ? dollars(session.spent_usd) : "–"],
    ["Ended", running ? "Still running" : (session.ended ?? "–")],
  ];
  if (session.experiment)
    rows.push([
      "Experiment",
      <span title={session.experiment.path}>
        {session.experiment.name ?? lastPart(session.experiment.path)}
        {session.experiment.on_this_pc === false && (
          <span className="text-muted-foreground"> · not on this computer</span>
        )}
      </span>,
    ]);
  if (session.last_active)
    rows.push(["Last active", fmt.when(session.last_active)]);
  if (session.output)
    rows.push([
      "Last said",
      <span className="font-mono text-xs">{session.output}</span>,
    ]);
  if (session.cannot_resume) rows.push(["Can't resume", session.cannot_resume]);
  if (session.session_id)
    rows.push([
      "Session",
      <span className="font-mono text-xs">{session.session_id}</span>,
    ]);
  const Chevron = open ? ChevronDown : ChevronRight;
  return (
    <>
      <div className={ROW}>
        <span className="text-muted-foreground tabular-nums">
          {fmt.when(session.started)}
        </span>
        <Tag kind="agent" />
        <button
          onClick={() => setOpen(!open)}
          aria-expanded={open}
          className="flex min-w-0 cursor-pointer items-start gap-1 border-0 bg-transparent p-0 text-left text-[13px] text-foreground"
        >
          <Chevron size={14} className="mt-0.5 shrink-0 text-muted-foreground" />
          <span className="min-w-0 break-words">
            {session.playbook ?? "no playbook"}
            {session.goal && ` · ${session.goal}`}
            {session.experiment && (
              <span className="text-muted-foreground" title={session.experiment.path}>
                {" "}
                · {session.experiment.name ?? lastPart(session.experiment.path)}
              </span>
            )}
            <span
              className={cn(
                "text-muted-foreground",
                (status === "restarts used up" || session.status === "crashed") &&
                  "text-[var(--fibsem-semantic-warning-color)]",
              )}
            >
              {" "}
              · {status}
              {session.spent_usd != null && ` · ${dollars(session.spent_usd)}`}
            </span>
          </span>
        </button>
        <span className="min-w-0 break-words text-muted-foreground">
          {where ?? (session.gateway ? "gateway" : "by hand")}
        </span>
      </div>
      {open && (
        <div className="flex flex-col gap-2.5 bg-background/40 px-3 py-2.5 sm:ml-[234px]">
          <Facts className="[&_dd]:text-left" rows={rows} />
          {canResume && !resuming && (
            <div className="flex justify-end">
              <Button onClick={() => setResuming(true)}>Resume…</Button>
            </div>
          )}
          {canResume && resuming && (
            <ResumeForm
              session={session}
              ready={ready}
              onDone={() => setResuming(false)}
              path={resumePath}
              noLevel={noLevel}
            />
          )}
        </div>
      )}
    </>
  );
}

// Read per "Show older": starts and stops of the app, and agent sessions.
const APP_PAGE = 50;
const AGENT_PAGE = 20;

/** Starts and stops of the app and this computer's agent sessions, newest first. */
export function History({
  apps,
  ready,
}: {
  apps: { key: string; name: string }[];
  /** Why a session can't be resumed yet; null when it can. */
  ready: string | null;
}) {
  const api = useApi();
  const [shown, setShown] = useState<Kind | "all">("all");
  // Pages shown: each "Show older" reads one more page of each list.
  const [pages, setPages] = useState(1);
  const history = useQuery({
    queryKey: ["gateway/history", pages],
    queryFn: () =>
      api<{ switches: Switch[]; more?: boolean }>(
        `/gateway/history?limit=${APP_PAGE * pages}`,
      ),
    refetchInterval: 5000,
    placeholderData: keepPreviousData,
  });
  const agent = useQuery({
    queryKey: ["gateway/agent"],
    queryFn: () => api<AgentState>("/gateway/agent"),
    refetchInterval: 5000,
  });
  const sessions = useQuery({
    queryKey: ["gateway/agent/sessions", pages],
    queryFn: () =>
      api<{ sessions: Session[]; more?: boolean }>(
        `/gateway/agent/sessions?limit=${AGENT_PAGE * pages}`,
      ),
    refetchInterval: 5000,
    placeholderData: keepPreviousData,
  });
  const state = agent.data;
  const listed = (sessions.data?.sessions ?? state?.sessions ?? []).filter(
    (s) => s.session_id !== state?.running?.session_id,
  );
  const appEntries = (history.data?.switches ?? []).map(
    (s): Entry => ({ kind: "app", at: s.at * 1000, switch: s }),
  );
  const shownAs = (e: Entry): Kind =>
    e.kind === "app" ? lineKind(e.switch) : e.kind;
  const agentEntries = [...(state?.running ? [state.running] : []), ...listed]
    .filter((s) => s.started)
    .map(
      (s): Entry => ({
        kind: "agent",
        at: Date.parse(s.started!),
        session: s,
        running: s === state?.running,
      }),
    );
  // A list with older entries not read yet shows down to its oldest read, so
  // the two lists don't leave a gap where one has stopped and the other not.
  const appMore = !!history.data?.more;
  const agentMore = !!sessions.data?.more;
  const oldest = (entries: Entry[], more: boolean) =>
    more && entries.length ? Math.min(...entries.map((e) => e.at)) : -Infinity;
  const floor =
    shown === "all"
      ? Math.max(oldest(appEntries, appMore), oldest(agentEntries, agentMore))
      : -Infinity;
  const entries: Entry[] = [...appEntries, ...agentEntries]
    .filter((e) => shown === "all" || shownAs(e) === shown)
    .filter((e) => e.at >= floor)
    .sort((a, b) => b.at - a.at);
  const more = shown === "agent" ? agentMore : shown === "all" ? appMore || agentMore : appMore;
  const error = (history.error ?? agent.error ?? sessions.error) as Error | null;
  return (
    <Card className="flex flex-col gap-2">
      <div className="flex gap-1.5 pb-1">
        {(["all", "app", "agent", "event"] as const).map((k) => (
          <Button
            key={k}
            variant={shown === k ? "default" : "ghost"}
            onClick={() => setShown(k)}
          >
            {k === "all" ? "All" : TAG[k]}
          </Button>
        ))}
      </div>
      {error && (
        <ErrorLine error={error} />
      )}
      {entries.length === 0 && !error && (
        <p className="m-0 text-[13px] text-muted-foreground">
          Nothing yet.
        </p>
      )}
      {entries.map((e, i) =>
        e.kind === "app" ? (
          <AppRow
            key={`app-${i}`}
            s={e.switch}
            name={
              apps.find((a) => a.key === e.switch.app)?.name ??
              e.switch.app ??
              "the app"
            }
          />
        ) : (
          <AgentRow
            key={e.session.session_id ?? `agent-${i}`}
            session={e.session}
            running={e.running}
            canResume={
              !e.running &&
              stopped(e.session) &&
              !!e.session.session_id &&
              !e.session.cannot_resume &&
              !state?.running
            }
            ready={ready}
          />
        ),
      )}
      {more && (
        <Button
          variant="ghost"
          className="self-start"
          onClick={() => setPages((n) => n + 1)}
        >
          Show older
        </Button>
      )}
    </Card>
  );
}
