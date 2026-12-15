import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowDown,
  BookOpen,
  Bot,
  Check,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ClipboardCheck,
  Compass,
  FileText,
  Layers,
  ListChecks,
  ListFilter,
  MessageCircle,
  MessageSquare,
  Loader,
  Microscope,
  PanelRight,
  Search,
  Settings as SettingsIcon,
  SlidersHorizontal,
  SquareSlash,
} from "lucide-react";
import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Popup } from "@/components/ui/popup";
import { api, imageUrl } from "@/lib/api";
import { ago, duration } from "@/lib/format";
import { onEvents } from "@/lib/events";
import { plain, Prose } from "@/lib/markdown";
import type {
  ItemSummary,
  ReviewItem,
  AgentPlan,
  AgentState,
  Capabilities,
  RecentRow,
  ReportedSession,
  TranscriptLine,
} from "@/lib/types";
import { cn, scrollMotion } from "@/lib/utils";
import { Announce } from "./agent/Announce";
import { ConnectCard, RequestCard, useGatewayAsk } from "./agent/Cards";
import { type AgentFolder, carriesFiles, splitAttached, useAttachments } from "./agent/attach";
import { SentFiles } from "./agent/Attachments";
import { useAct } from "./agent/act";
import { COMMANDS, compose, Composer } from "./agent/Composer";
import { KnowledgeDialog } from "./agent/Knowledge";
import { MicroscopeCustomise, MicroscopeMain, MicroscopeTab, useMicroscopeShown } from "./agent/MicroscopeTab";
import { LiveLine } from "./agent/Now";
import { SessionMain } from "./agent/SessionMain";
import { EvidenceImage } from "./agent/Pictures";
import { ImageViewer } from "@/components/images";
import { FileRoute } from "@/lib/files";
import { Palette, PALETTE_KEY, type PaletteEntry, usePaletteKey } from "./agent/Palette";
import { PlanDialog } from "./agent/PlanDialog";
import { say, since } from "./agent/steps";
import { asking, SideChat } from "./agent/SideChat";
import { RunMessage, RunNow, RunsLine, RunTag, runNow } from "./agent/Runs";
import { VerdictNote, verdictOf } from "./agent/Verdict";
import { waitingOn } from "@/shell/Notices";
import { ReviewTab, useReview } from "./agent/ReviewTab";
import {
  type ColumnTab,
  MainSwitch,
  type MainView,
  SafetyRow,
  SideColumn,
  useMainView,
  useSafetyActions,
  useWide,
} from "./agent/SideColumn";
import { hasPanel, SidePanel } from "./agent/SidePanel";
import { ErrorLine } from "@/components/ui/status";

// The agent's news (lib/events.ts) reads it, its session and its plan again at once.
// Last heard, spend and the transcript move with no news, so they are also read on one
// clock: every 10 s while the agent works, every minute while none is heard.
const WORKING_EVERY_MS = 10000;
const IDLE_EVERY_MS = 60000;
// Heard this recently: working (fibsem.server.access.levels.AGENT_LISTENING_S).
const WORKING_S = 120;
// While it works, the app's events also read the transcript, at most this often;
// fibsem-agent's own agent_transcript event reads it at once.
const TRANSCRIPT_GAP_MS = 3000;
// Rows the chat reads at first, and each Show earlier adds (recent.SIZE).
const CHAT_PAGE = 50;

const working = (agent: AgentState | undefined) => agent?.last_heard_s != null && agent.last_heard_s < WORKING_S;

const SHOWS = [
  ["all", "Everything"],
  ["conversation", "Conversation"],
  ["actions", "Actions"],
  ["transcript", "Transcript"],
] as const;
type Show = (typeof SHOWS)[number][0];

// Whether steps show their tool calls rather than words, kept in this browser.
const CALLS_KEY = "fibsem.agent.toolCalls";
function readCalls(): boolean {
  try {
    return localStorage.getItem(CALLS_KEY) === "1";
  } catch {
    return false;
  }
}
function keepCalls(on: boolean) {
  try {
    localStorage.setItem(CALLS_KEY, on ? "1" : "0");
  } catch {
    // A browser that keeps nothing still shows the choice until reload.
  }
}

const TONE: Record<string, string> = {
  ok: "text-[var(--fibsem-ok-color)]",
  error: "text-destructive",
  waiting: "text-[var(--fibsem-semantic-warning-color)]",
  running: "text-link",
  muted: "text-muted-foreground",
};

/** Another page of the app, as the rail opens it. */
function openPage(path: string) {
  history.pushState(null, "", path);
  dispatchEvent(new PopStateEvent("popstate"));
}

const capital = (text: string) => text.replace(/^./, (c) => c.toUpperCase());

function Time({ when }: { when: string }) {
  return <div className="w-12 shrink-0 pt-0.5 text-[12px] text-muted-foreground tabular-nums">{when}</div>;
}

/** Why a message isn't read yet, and when it will be; the last says whether the
 * agent is mid turn, so Interrupt now can reach it. */
function unreadWhy(agent: AgentState | undefined): [string, string, boolean] {
  if (agent?.last_heard_s == null) return ["No agent connected", "An agent reads it when one connects.", false];
  if (agent.level === "off") return ["The agent is off", "The agent reads it when its level is back on.", false];
  return [
    "The agent is working...",
    "The agent reads it when its current turn ends. Interrupt now, or start a message with /now, to have it read it at once.",
    true,
  ];
}

/** Cut the agent's turn short so it reads this waiting message now. */
function InterruptNow({ id }: { id: string }) {
  const { act, busy, error } = useAct();
  const [asked, setAsked] = useState(false);
  if (asked) return <span className="font-normal">Interrupting...</span>;
  return (
    <button
      type="button"
      disabled={busy}
      title={error ?? "Stop the agent's turn so it reads this message now. The run carries on."}
      className="cursor-pointer rounded border border-input px-1.5 font-normal text-foreground hover:bg-accent disabled:opacity-50"
      onClick={async () => {
        if ((await act(`/app/agent/messages/${encodeURIComponent(id)}/interrupt`)) !== undefined) setAsked(true);
      }}
    >
      {error ? "Retry interrupt" : "Interrupt now"}
    </button>
  );
}

function Message({ row, unread }: { row: RecentRow; unread?: [string, string, boolean] }) {
  const sent = splitAttached(row.text);
  if (row.kind === "you")
    return (
      <div
        data-row={row.at || undefined}
        className={cn("my-1 flex gap-2 rounded-md bg-card py-2 pr-2.5 pl-2.5", unread && "opacity-75")}
      >
        <Time when={row.when} />
        <div className="min-w-0 flex-1">
          <div className="flex gap-2 text-[12px] font-semibold text-muted-foreground">
            You
            {unread && (
              <span className="ml-auto cursor-help font-normal" title={unread[1]}>
                Not read yet. {unread[0]}
              </span>
            )}
            {unread?.[2] && row.message_id && <InterruptNow id={row.message_id} />}
          </div>
          <Prose text={sent.text} />
          <SentFiles files={sent.files} />
          {row.evidence && <EvidenceImage id={row.evidence.evidence_id} />}
        </div>
      </div>
    );
  return (
    <div data-row={row.at || undefined} className="my-2 flex gap-2 rounded-md py-1 pl-2.5">
      <Time when={row.when} />
      <div className="min-w-0 flex-1 break-words">
        <div className="text-[12px] font-semibold text-[var(--fibsem-agent-text-color)]">
          {row.kind === "note" ? "Agent · note" : "Agent"}
        </div>
        {/* Softer than headings and a line short enough to read in one sweep. */}
        <NoteText row={row} />
        {row.evidence && <EvidenceImage id={row.evidence.evidence_id} />}
      </div>
    </div>
  );
}

/** The agent's words, or a Verifier's `[verdict]` note laid out rather than
 * as its one line of JSON. */
function NoteText({ row }: { row: RecentRow }) {
  const look = "max-w-[72ch] text-[14px] leading-[1.6] text-[var(--fibsem-text-color)]";
  const verdict = row.kind === "note" ? verdictOf(row.text) : null;
  if (verdict) return <VerdictNote verdict={verdict} className={look} />;
  return <Prose text={row.text} className={look} />;
}

function Action({ row }: { row: RecentRow }) {
  const [evidence, setEvidence] = useState(false);
  const at = row.level ? `at ${capital(row.level)}` : "";
  const tip = [row.why ? `${row.outcome}: ${row.why}` : row.outcome, [at, row.when].filter(Boolean).join(" · ")].join(
    "\n",
  );
  return (
    <>
      <span className={cn("text-[13px]", TONE[row.tone] ?? "")} title={tip}>
        {capital(row.outcome)}
      </span>
      <span className="min-w-0 text-[13px] break-words">
        {row.text}
        {row.why && row.tone === "error" && <span className="text-muted-foreground"> · {row.why}</span>}
        {row.evidence && (
          <button
            className="ml-1.5 cursor-pointer border-0 bg-transparent p-0 text-[12px] text-link"
            onClick={() => setEvidence(!evidence)}
          >
            evidence
          </button>
        )}
        {evidence && row.evidence && (
          <div className="mt-1.5">
            <EvidenceImage id={row.evidence.evidence_id} />
          </div>
        )}
      </span>
    </>
  );
}

/** A run of actions in one line, "4 actions, 1 refused". A run seen running stays
 * open when it finishes, so the list doesn't jump; the reader folds it. */
function Actions({ rows, folded }: { rows: RecentRow[]; folded: boolean }) {
  const live = rows.some((r) => r.tone === "running" || r.tone === "waiting");
  const [open, setOpen] = useState(live);
  useEffect(() => {
    if (live) setOpen(true);
  }, [live]);
  const shown = !folded || open;
  const counts = new Map<string, number>();
  for (const r of rows) if (r.tone !== "ok") counts.set(r.outcome, (counts.get(r.outcome) ?? 0) + 1);
  const summary = [
    `${rows.length} ${rows.length === 1 ? "action" : "actions"}`,
    ...[...counts].map(([outcome, n]) => `${n} ${outcome}`),
  ].join(", ");
  return (
    <div className="flex gap-2 py-1.5 pl-2.5">
      <Time when={rows[0].when} />
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        {folded && (
          <button
            className="flex cursor-pointer items-center gap-1.5 border-0 bg-transparent p-0 text-left text-[13px] text-muted-foreground hover:text-foreground"
            onClick={() => setOpen(!shown)}
            aria-expanded={shown}
          >
            {shown ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            {summary}
          </button>
        )}
        {shown && (
          <div className={cn("grid grid-cols-[72px_minmax(0,1fr)] gap-x-2.5 gap-y-1", folded && "pl-5")}>
            {rows.map((r, i) => (
              <Action key={i} row={r} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/** How long a step took, when it took long enough to say: "12 s", "3 min 5 s". */
/** Now, ticking each second while *on*: the running step's clock. */
function useClock(on: boolean): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!on) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [on]);
  return now;
}

// A step that took under 2 s says nothing about how long.
const took = (s: number | undefined) => (s == null || s < 2 ? null : duration(s));

/** A step's answer, done or failed, by its session and number. */
type Answers = Map<string, TranscriptLine>;
const stepKey = (session: string, seq: number | undefined) => `${session}|${seq}`;
/** A line that answers a step: shown on the step, never on its own. */
const answers = (l: TranscriptLine) => (l.kind === "done" || l.kind === "failed") && l.step != null;
/** A step's pictures, by its session and number. */
type Pictures = Map<string, TranscriptLine[]>;
/** A subagent run's lines, by the session and number of the Agent call. */
type Runs = Map<string, TranscriptLine[]>;

/** A picture a step answered with (a lab's tool's, or what a subagent saw), as
 * a card like the agent's evidence: a click shows it large. */
function StepPicture({ line, title }: { line: TranscriptLine; title?: string }) {
  const name = line.path?.split("/").pop() ?? "";
  const { data: url } = useQuery({
    queryKey: ["app/agent/transcript/pictures", name],
    queryFn: () => imageUrl(`/app/agent/transcript/pictures/${encodeURIComponent(name)}`),
    enabled: !!name,
    staleTime: Infinity,
  });
  const [open, setOpen] = useState(false);
  if (!url) return null;
  return (
    <div className="my-1 max-w-[420px]">
      <button
        className="block w-full cursor-zoom-in border-0 bg-transparent p-0"
        onClick={() => setOpen(true)}
        title={title || line.text || "The step's picture"}
      >
        <img src={url} alt={line.text || "The step's picture"} className="block w-full rounded" />
      </button>
      {open && (
        <FileRoute.Provider value={PICTURE_ROUTE}>
          <ImageViewer paths={[name]} at={0} onClose={() => setOpen(false)} />
        </FileRoute.Provider>
      )}
    </div>
  );
}

const PICTURE_ROUTE = (name: string) => `/app/agent/transcript/pictures/${encodeURIComponent(name)}/read`;

/** What fibsem-agent printed between two rows, in one line, "Working · 6 steps".
 * Open while the agent still adds to it, and it stays open when the agent moves
 * on, as a run of actions does; the reader folds it. *answered* holds every
 * step's answer, which may come after the next row; a done step says how long
 * it took. *running* says whether a step still runs (`Record`). */
function Working({
  lines,
  folded,
  live,
  ...rest
}: {
  lines: TranscriptLine[];
  folded: boolean;
  live: boolean;
} & Shared) {
  const [open, setOpen] = useState(live);
  useEffect(() => {
    if (live) setOpen(true);
  }, [live]);
  const shown = !folded || open;
  const { answered } = rest;
  const answerOf = (l: TranscriptLine) => (l.kind === "step" ? answered.get(stepKey(l.session_id, l.seq)) : undefined);
  const steps = lines.filter((l) => l.kind === "step").length;
  const failed = lines.filter((l) => l.kind === "failed" || answerOf(l)?.kind === "failed").length;
  // A block of the agent's words alone is "Working", not "Working · 0 steps".
  const count = steps ? [`${steps} ${steps === 1 ? "step" : "steps"}`] : [];
  const summary = ["Working", ...count, ...(failed ? [`${failed} failed`] : [])].join(" · ");
  return (
    <div className="flex gap-2 py-0.5 pl-2.5 opacity-80">
      <Time when="" />
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        {folded && (
          <button
            className="flex cursor-pointer items-center gap-1.5 border-0 bg-transparent p-0 text-left text-[13px] text-muted-foreground hover:text-foreground"
            onClick={() => setOpen(!shown)}
            aria-expanded={shown}
          >
            {shown ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            {summary}
          </button>
        )}
        {shown && <Lines lines={lines} live={live} className={cn(folded && "pl-5")} {...rest} />}
      </div>
    </div>
  );
}

/** What a block of lines needs from the whole transcript (`Record`). *runs*
 * holds each subagent run's lines, by the Agent call that started it. */
type Shared = {
  answered: Answers;
  pictures: Pictures;
  runs: Runs;
  running: (step: TranscriptLine) => boolean;
  now?: string | null;
  calls: boolean;
  /** Shows a run in the side column's Subagents tab. */
  onOpen?: (call: TranscriptLine) => void;
  /** A run started inside these lines shows as one line (`RunLine`), not a card. */
  runLines?: boolean;
};

/** The lines of a Working block, or of a subagent's run: its words, and a row
 * per step. An Agent call shows as its run (`RunCard`). */
function Lines({
  lines,
  live,
  className,
  ...shared
}: { lines: TranscriptLine[]; live: boolean; className?: string } & Shared) {
  const { answered, pictures, running, now, calls } = shared;
  const [shownCall, setShownCall] = useState<number | null>(null);
  const clock = useClock(live);
  const answerOf = (l: TranscriptLine) => (l.kind === "step" ? answered.get(stepKey(l.session_id, l.seq)) : undefined);
  // In the Subagents tab, each step's time stands in a column of its own.
  const timed = !!shared.runLines;
  const whole = timed ? "col-span-3" : "col-span-2";
  return (
    <div
      className={cn(
        "grid gap-x-2.5 gap-y-0.5 text-[12px]",
        timed ? "grid-cols-[72px_minmax(0,1fr)_auto]" : "grid-cols-[72px_minmax(0,1fr)]",
        className,
      )}
    >
      {lines.map((l, i) => {
        if (l.kind === "said")
          return <Prose key={i} text={l.text} className={cn(whole, "text-muted-foreground italic")} />;
        if (l.kind === "context") {
          const [head, ...rest] = l.text.split(": ");
          return (
            <div key={i} className={cn(whole, "break-words")}>
              <span className="font-medium">{rest.length ? head : l.text}</span>
              {rest.length > 0 && <span className="text-muted-foreground"> · {rest.join(": ")}</span>}
            </div>
          );
        }
        const answer = answerOf(l);
        if (l.kind === "step" && l.subagent != null)
          return shared.runLines ? (
            <RunLine key={i} call={l} answer={answer} clock={clock} {...shared} />
          ) : (
            <RunCard key={i} call={l} answer={answer} live={live} {...shared} />
          );
        const reason = l.kind === "failed" ? l.text : answer?.kind === "failed" ? answer.text : undefined;
        const runs = l.kind === "step" && !answer && running(l);
        const duration = took(answer?.took_s);
        const said = l.kind === "step" ? say(l.verb ?? "Called", l.text) : null;
        return (
          <div key={i} className="contents">
            <span
              className={cn("flex items-center gap-1", reason != null ? "text-destructive" : "text-muted-foreground")}
            >
              {l.kind === "failed" ? "Failed" : calls ? l.verb : runs ? "Running" : (said?.verb ?? l.verb)}
              {runs && <Loader size={11} className="shrink-0 animate-spin" aria-label="running" />}
            </span>
            <span className="min-w-0 break-words">
              {said && calls && <span className="font-mono text-[12px]">{l.text}</span>}
              {said && !calls && (
                <button
                  className="cursor-pointer border-0 bg-transparent p-0 text-left text-foreground"
                  title={said.call ? "Show the call" : undefined}
                  onClick={() => setShownCall(shownCall === i ? null : i)}
                >
                  {runs && now ? now : said.words}
                </button>
              )}
              {runs && !timed && (
                <span className="text-muted-foreground">
                  {" · "}
                  {calls && now ? `${now} · ` : ""}
                  {since(l.t, clock)}
                </span>
              )}
              {duration && reason == null && !timed && <span className="text-muted-foreground"> · {duration}</span>}
              {said?.call && !calls && shownCall === i && (
                <span className="block font-mono text-[12px] text-muted-foreground">{said.call}</span>
              )}
              {reason != null && (
                <span className="text-muted-foreground">
                  {l.kind === "step" ? " · failed: " : ""}
                  {reason}
                </span>
              )}
            </span>
            {timed && (
              <span className="text-right whitespace-nowrap text-muted-foreground tabular-nums">
                {runs ? since(l.t, clock) : reason == null ? (duration ?? "") : ""}
              </span>
            )}
            {l.kind === "step" &&
              pictures.get(stepKey(l.session_id, l.seq))?.map((p) => (
                <span key={p.seq} className={timed ? "col-start-2 col-end-4" : "col-start-2"}>
                  <StepPicture line={p} title={said ? `${said.verb} ${said.words}` : undefined} />
                </span>
              ))}
          </div>
        );
      })}
    </div>
  );
}

/** "verifier" as "Verifier", "autolamella-verifier" as "Verifier",
 * "autolamella-site-finder" as "Site finder": the app's prefix goes. */
function agentName(agent: string): string {
  const parts = agent.split(/[-_:]/).filter(Boolean);
  const name = (parts.length > 1 ? parts.slice(1) : parts).join(" ") || "Subagent";
  return name.charAt(0).toUpperCase() + name.slice(1);
}

/** What fibsem-agent says of a step its run ended before answering
 * (harness.STEP_ENDED): the run stopped, not failed. */
const STEP_ENDED = "Ended without an answer";

/** When a run started: "2 h ago" today, else "Mon 16 Nov". */
function when(t: string, now: number): string {
  const at = new Date(t);
  if (now - at.getTime() < 20 * 3600 * 1000) return ago(t, now);
  return at.toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
}

/** A run's state: running, done or failed, and its badge when the subagent
 * gave a verdict or asked for attention. */
function runState(call: TranscriptLine, answer: TranscriptLine | undefined, runs: boolean, clock: number) {
  const stopped = answer?.kind === "failed" && answer.text.startsWith(STEP_ENDED);
  const failed = answer?.kind === "failed" && !stopped;
  const verdict = answer?.verdict;
  const badge = verdict
    ? { text: verdict === "agree" ? "Agrees" : "Concern", warn: verdict === "concern" }
    : answer?.attention
      ? { text: "Needs attention", warn: true }
      : null;
  const text = stopped
    ? ["Stopped", took(answer?.took_s)].filter(Boolean).join(" after ")
    : failed
      ? "Failed"
      : answer
        ? [badge ? "" : "Done", took(answer.took_s)].filter(Boolean).join(" · ")
        : runs
          ? `Running · ${since(call.t, clock)}`
          : "Stopped";
  return { failed, badge, text };
}

/** A run's name in a line: its kind and what it was for. */
const runTitle = (call: TranscriptLine) => `${agentName(call.subagent ?? "")}${call.text ? ` · ${call.text}` : ""}`;

function RunBadge({ badge }: { badge: { text: string; warn: boolean } | null }) {
  if (!badge) return null;
  return (
    <span
      className={cn(
        "rounded-full bg-muted px-2 py-px font-semibold",
        badge.warn ? "text-[var(--fibsem-warn-color)]" : "text-[var(--fibsem-ok-color)]",
      )}
    >
      {badge.text}
    </span>
  );
}

/** A run another run started, as one of that run's steps: "Asked", its name,
 * and how it stands; a click opens it. */
function RunLine({
  call,
  answer,
  clock,
  running,
  onOpen,
}: { call: TranscriptLine; answer?: TranscriptLine; clock: number } & Shared) {
  const going = !answer && running(call);
  const state = runState(call, answer, going, clock);
  const flag = state.failed ? "Failed" : state.badge?.warn ? state.badge.text : null;
  return (
    <>
      <span className="flex items-center gap-1 text-muted-foreground">
        Asked
        {going && <Loader size={11} className="shrink-0 animate-spin" aria-label="running" />}
      </span>
      <button
        className="min-w-0 cursor-pointer truncate border-0 bg-transparent p-0 text-left text-[12px] text-foreground hover:text-link"
        onClick={() => onOpen?.(call)}
        title={runTitle(call)}
      >
        {runTitle(call)}
      </button>
      <span
        className={cn(
          "text-right whitespace-nowrap tabular-nums",
          state.failed ? "text-destructive" : flag ? "text-[var(--fibsem-warn-color)]" : "text-muted-foreground",
        )}
      >
        {going ? duration((clock - time(call.t)) / 1000) : (flag ?? took(answer?.took_s) ?? "")}
      </span>
    </>
  );
}

/** A run's name and one line on it, as the Subagents tab heads it: how it
 * ended or how long it has run, and who asked for it. */
function TabHeader({
  call,
  answer,
  runs,
  clock,
  parent,
  onOpen,
}: {
  call: TranscriptLine;
  answer?: TranscriptLine;
  runs: boolean;
  clock: number;
  parent?: TranscriptLine;
  onOpen?: (call: TranscriptLine) => void;
}) {
  const state = runState(call, answer, runs, clock);
  const flag = state.failed ? "Failed" : state.badge?.warn ? state.badge.text : null;
  const stopped = !runs && !flag && state.text.startsWith("Stopped");
  const word = runs ? "Running" : (flag ?? (stopped ? "Stopped" : (state.badge?.text ?? "Done")));
  const colour = runs
    ? "text-link"
    : state.failed
      ? "text-destructive"
      : flag
        ? "text-[var(--fibsem-warn-color)]"
        : stopped
          ? "text-muted-foreground"
          : "text-[var(--fibsem-ok-color)]";
  const length = runs ? duration((clock - time(call.t)) / 1000) : took(answer?.took_s);
  // Said only when it is not the usual: a run the lead waits for in the
  // foreground, asked by the lead.
  const how = runs ? (call.background ? "background" : call.run == null ? "lead waits" : null) : when(call.t, clock);
  return (
    <>
      <span className="font-semibold text-foreground">
        {agentName(call.subagent ?? "")}
        {call.text && <span className="font-normal text-muted-foreground"> · {call.text}</span>}
      </span>
      <span className="flex flex-wrap items-center gap-x-1.5 text-[12px]">
        {runs && <Loader size={11} className="animate-spin text-link" aria-hidden />}
        <span className={cn("font-medium", colour)}>{word}</span>
        {length && <span className="text-foreground tabular-nums">{length}</span>}
        {how && <span className="text-muted-foreground">· {how}</span>}
        {parent && (
          <span className="min-w-0 truncate text-muted-foreground">
            · from{" "}
            {onOpen ? (
              <button
                className="cursor-pointer border-0 bg-transparent p-0 text-left text-[12px] text-link hover:underline"
                onClick={() => onOpen(parent)}
                title={runTitle(parent)}
              >
                {agentName(parent.subagent ?? "")}
              </button>
            ) : (
              agentName(parent.subagent ?? "")
            )}
          </span>
        )}
      </span>
    </>
  );
}

/** A subagent's run, where the agent called it: one card with what it was
 * asked, whether it still runs, and its answer once it gives one. Its own steps
 * and words fold under it; Open shows the run in the side column's Subagents tab.
 * *tab*: the run as that tab shows it, its lines always open. */
function RunCard({
  call,
  answer,
  live,
  tab = false,
  parent,
  back,
  ...shared
}: {
  call: TranscriptLine;
  answer?: TranscriptLine;
  live: boolean;
  tab?: boolean;
  parent?: TranscriptLine;
  /** In the Subagents tab: the way back to the list, kept with the run's name
   * and state at the top while its lines scroll. */
  back?: { count: number; onBack: () => void };
} & Shared) {
  const [open, setOpen] = useState(false);
  const lines = shared.runs.get(stepKey(call.session_id, call.seq)) ?? [];
  const steps = lines.filter((l) => l.kind === "step").length;
  const runs = !answer && shared.running(call);
  // Its own clock ticks while it runs, whether or not the turn around it is
  // still live: a card in a finished group showed a frozen time.
  const clock = useClock(live || runs);
  const state = runState(call, answer, runs, clock);
  const shown = tab || open;
  const follow = useFollowNewest(tab, stepKey(call.session_id, call.seq), lines.length);
  if (!tab && shared.onOpen) {
    // In the chat, one line where the lead started it, and its answer once it
    // gives one; its brief and steps are in the Subagents tab.
    const onOpen = shared.onOpen;
    const flag = state.failed ? "Failed" : state.badge?.warn ? state.badge.text : null;
    const stopped = !runs && !flag && state.text.startsWith("Stopped");
    const colour = state.failed
      ? "var(--destructive)"
      : flag
        ? "var(--fibsem-warn-color)"
        : stopped
          ? "var(--fibsem-text-muted-color)"
          : "var(--fibsem-ok-color)";
    const length = runs ? duration((clock - time(call.t)) / 1000) : took(answer?.took_s);
    const how = runs && (call.background ? "background" : call.run == null ? "lead waits" : null);
    const now = runs ? runNow(lines) : null;
    return (
      <div
        className="col-span-2 my-1 flex max-w-[640px] cursor-pointer flex-col overflow-hidden rounded-md border border-border bg-card text-[13px] text-foreground hover:bg-muted/40"
        // The whole card opens the run; a link in its answer, or text being
        // selected, does not.
        onClick={(event) => {
          if ((event.target as HTMLElement).closest("a") || window.getSelection()?.toString()) return;
          onOpen(call);
        }}
      >
        <button
          className="grid cursor-pointer grid-cols-[14px_minmax(0,1fr)_auto] items-baseline gap-x-2 border-0 bg-transparent px-3 py-1.5 text-left text-[13px] text-foreground"
          title="Show this run in the Subagents tab"
        >
          <RunMark running={runs} colour={colour} />
          <span className="min-w-0 truncate">
            <span className="font-medium">{agentName(call.subagent ?? "")}</span>
            {call.text && <span className="text-muted-foreground"> · {call.text}</span>}
          </span>
          <span className="flex items-baseline gap-1.5 text-[12px] whitespace-nowrap">
            {flag && (
              <span className={state.failed ? "text-destructive" : "text-[var(--fibsem-warn-color)]"}>{flag}</span>
            )}
            {stopped && <span className="text-muted-foreground">Stopped</span>}
            {length && <span className="text-muted-foreground tabular-nums">{length}</span>}
            {how && <span className="text-muted-foreground">· {how}</span>}
          </span>
        </button>
        {now && <span className="-mt-1 truncate px-3 pb-1.5 pl-[34px] text-[12px] text-muted-foreground">{now}</span>}
        {answer?.text && (
          <Prose
            text={answer.text}
            className={cn(
              "-mt-1 px-3 pb-2 pl-[34px] text-[12.5px]",
              state.failed ? "text-muted-foreground" : "text-foreground/90",
            )}
          />
        )}
      </div>
    );
  }
  return (
    <div
      ref={follow.ref}
      className={cn(
        "flex flex-col gap-1 text-[13px]",
        tab ? "" : "col-span-2 my-1 max-w-[640px] rounded-md border bg-card px-3 py-2",
      )}
    >
      <div
        className={cn(
          back &&
            "sticky -top-4 z-10 -mx-6 -mt-4 flex flex-col gap-1 border-b border-border bg-background px-6 pt-4 pb-2",
        )}
      >
        {back && (
          <button
            className="flex w-fit cursor-pointer items-center gap-1 border-0 bg-transparent p-0 text-[12px] text-muted-foreground hover:text-foreground"
            onClick={back.onBack}
          >
            <ChevronLeft size={13} />
            All runs
          </button>
        )}
        {back ? (
          <TabHeader call={call} answer={answer} runs={runs} clock={clock} parent={parent} onOpen={shared.onOpen} />
        ) : (
          <div className="flex items-baseline justify-between gap-3">
            <span
              className={cn("min-w-0", back ? "truncate" : "break-words")}
              title={back ? runTitle(call) : undefined}
            >
              <span className="font-semibold text-foreground">{agentName(call.subagent ?? "")}</span>
              {call.text && <span className="text-foreground"> · {call.text}</span>}
            </span>
            <span
              className={cn(
                "flex shrink-0 items-center gap-1 text-[12px]",
                state.failed ? "text-destructive" : "text-muted-foreground",
              )}
            >
              {runs && <Loader size={11} className="animate-spin" aria-label="running" />}
              <RunTag call={call} running={runs} />
              <RunBadge badge={state.badge} />
              {state.text}
            </span>
          </div>
        )}
        {!back && <RunNow lines={lines} running={runs} />}
      </div>
      {answer?.text && (
        <Prose text={answer.text} className={state.failed ? "text-muted-foreground" : "text-foreground"} />
      )}
      {call.brief && (
        <details className="text-[12px] text-muted-foreground">
          <summary className="w-fit cursor-pointer hover:text-foreground">Brief</summary>
          <div className="mt-1 max-h-[320px] overflow-y-auto rounded-sm bg-muted/40 px-2 py-1.5 text-foreground">
            <Prose text={call.brief} />
          </div>
        </details>
      )}
      {!tab && (lines.length > 0 || shared.onOpen) && (
        <div className="flex items-center justify-between gap-3">
          {lines.length > 0 ? (
            <button
              className="flex w-fit cursor-pointer items-center gap-1.5 border-0 bg-transparent p-0 text-left text-[12px] text-muted-foreground hover:text-foreground"
              onClick={() => setOpen(!open)}
              aria-expanded={open}
            >
              {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              {steps ? `${steps} ${steps === 1 ? "step" : "steps"}` : "What it said"}
            </button>
          ) : (
            <span />
          )}
          {shared.onOpen && (
            <button
              className="cursor-pointer border-0 bg-transparent p-0 text-[12px] text-link underline underline-offset-2"
              onClick={() => shared.onOpen?.(call)}
              title="Show this run in the side column"
            >
              Open
            </button>
          )}
        </div>
      )}
      {tab && lines.length === 0 && <p className="m-0 text-[12px] text-muted-foreground">Nothing from it yet.</p>}
      {tab && steps > 0 && (
        <h4 className="m-0 mt-2 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
          Steps · {steps}
        </h4>
      )}
      {shown && lines.length > 0 && (
        <Lines lines={lines} live={live && runs} className={cn(tab ? "mt-1" : "pl-5")} {...shared} runLines={tab} />
      )}
      {follow.newer && (
        <div className="sticky bottom-2 flex h-0 justify-center overflow-visible">
          <button
            className="flex -translate-y-full cursor-pointer items-center gap-1.5 rounded-md border border-input bg-popover px-3 py-1.5 text-[12px] text-foreground shadow-[0_4px_14px_rgba(0,0,0,0.4)] hover:bg-accent"
            onClick={follow.toNewest}
          >
            <ArrowDown size={14} />
            Newer messages
          </button>
        </div>
      )}
      {tab && runs && <RunMessage call={call} name={agentName(call.subagent ?? "")} />}
    </div>
  );
}

/** In the Subagents tab, as in the chat: the run opens at its newest line and
 * stays there as lines come in, unless the reader has scrolled up, when a
 * "Newer messages" button takes them back down. The tab's panel scrolls. */
function useFollowNewest(on: boolean, run: string, count: number) {
  const ref = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const [newer, setNewer] = useState(false);
  const panel = () => (ref.current?.closest('[role="tabpanel"]') as HTMLElement | null) ?? null;
  const toBottom = (smooth = false) => {
    const el = panel();
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: smooth ? scrollMotion() : "auto" });
  };
  // A run opened starts at its newest line.
  useLayoutEffect(() => {
    if (!on) return;
    pinned.current = true;
    setNewer(false);
    toBottom();
  }, [on, run]);
  useEffect(() => {
    const el = panel();
    if (!on || !el) return;
    const onScroll = () => {
      pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
      if (pinned.current) setNewer(false);
    };
    el.addEventListener("scroll", onScroll, { passive: true });
    // Pictures land after the lines are drawn: keep the newest in view.
    const watcher = new ResizeObserver(() => pinned.current && toBottom());
    if (ref.current) watcher.observe(ref.current);
    return () => {
      el.removeEventListener("scroll", onScroll);
      watcher.disconnect();
    };
  }, [on, run]);
  const seen = useRef(count);
  useLayoutEffect(() => {
    if (!on || count === seen.current) return;
    const grew = count > seen.current;
    seen.current = count;
    if (pinned.current) toBottom();
    else if (grew) setNewer(true);
  }, [on, count]);
  return {
    ref,
    newer: on && newer,
    toNewest: () => {
      pinned.current = true;
      setNewer(false);
      toBottom(true);
    },
  };
}

/** A run's mark in the list: a spinner while it runs, else a dot for how it
 * ended (red failed, amber flagged, green done, grey stopped). */
function RunMark({ running, colour }: { running: boolean; colour: string }) {
  if (running) return <Loader size={11} className="animate-spin self-center text-link" aria-label="running" />;
  return <span aria-hidden className="size-[7px] self-center rounded-full" style={{ background: colour }} />;
}

/** The subagent runs: those running first, each run a subagent started under
 * the one that started it, with what it does now; then the earlier ones,
 * newest first, one line each, a word only where something went wrong. Each
 * opens in the Subagents tab. */
function SubagentList({
  calls,
  answered,
  running,
  lines,
  onOpen,
}: {
  calls: TranscriptLine[];
  answered: Answers;
  running: (step: TranscriptLine) => boolean;
  /** Each run's lines, by the Agent call that started it. */
  lines: Runs;
  onOpen: (call: TranscriptLine) => void;
}) {
  const runs = (c: TranscriptLine) => !answered.has(stepKey(c.session_id, c.seq)) && running(c);
  const clock = useClock(calls.some(runs));
  if (!calls.length) return null;
  const answerOf = (c: TranscriptLine) => answered.get(stepKey(c.session_id, c.seq));
  const newest = [...calls].sort((a, b) => time(b.t) - time(a.t));
  const live = newest.filter(runs);
  const earlier = newest.filter((c) => !runs(c));
  const childrenOf = (c: TranscriptLine) => live.filter((k) => k.session_id === c.session_id && k.run === c.seq);
  const isChild = (c: TranscriptLine) => live.some((p) => p.session_id === c.session_id && c.run === p.seq);
  const row = (c: TranscriptLine, depth: number) => {
    const going = runs(c);
    const answer = answerOf(c);
    const state = runState(c, answer, going, clock);
    const stopped = !going && !state.failed && state.text.startsWith("Stopped");
    const flag = state.failed ? "Failed" : state.badge?.warn ? state.badge.text : null;
    const colour = state.failed
      ? "var(--destructive)"
      : flag
        ? "var(--fibsem-warn-color)"
        : stopped
          ? "var(--fibsem-text-muted-color)"
          : "var(--fibsem-ok-color)";
    const right = going
      ? duration((clock - time(c.t)) / 1000)
      : flag
        ? flag
        : stopped
          ? "Stopped"
          : (took(answer?.took_s) ?? "");
    const now = going ? runNow(lines.get(stepKey(c.session_id, c.seq)) ?? []) : null;
    const under = going ? [c.background && "In the background", now].filter(Boolean).join(" · ") : "";
    return (
      <button
        key={stepKey(c.session_id, c.seq)}
        className="-mx-1.5 grid w-[calc(100%+12px)] cursor-pointer grid-cols-[14px_minmax(0,1fr)_auto] items-baseline gap-x-2 rounded border-0 bg-transparent px-1.5 py-1 text-left text-[13px] text-foreground hover:bg-muted/50"
        style={depth ? { paddingLeft: 6 + depth * 20 } : undefined}
        onClick={() => onOpen(c)}
        title={c.text || undefined}
      >
        <RunMark running={going} colour={colour} />
        <span className="min-w-0 truncate">
          {agentName(c.subagent ?? "")}
          {c.text && <span className="text-muted-foreground"> · {c.text}</span>}
        </span>
        <span
          className={cn(
            "text-[12px] whitespace-nowrap",
            state.failed
              ? "text-destructive"
              : flag
                ? "text-[var(--fibsem-warn-color)]"
                : "text-muted-foreground/80 tabular-nums",
          )}
        >
          {right}
        </span>
        {under && (
          <span className="col-start-2 col-end-4 min-w-0 truncate text-[12px] text-muted-foreground">{under}</span>
        )}
      </button>
    );
  };
  const tree = (c: TranscriptLine, depth: number): ReactNode[] => [
    row(c, depth),
    ...childrenOf(c).flatMap((k) => tree(k, depth + 1)),
  ];
  const heading = "m-0 mb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase";
  return (
    <div className="flex flex-col gap-4">
      {live.length > 0 && (
        <section>
          <h4 className={heading}>Running</h4>
          {live.filter((c) => !isChild(c)).flatMap((c) => tree(c, 0))}
        </section>
      )}
      {earlier.length > 0 && (
        <section>
          <h4 className={heading}>Earlier · {earlier.length}</h4>
          {earlier.map((c) => row(c, 0))}
        </section>
      )}
    </div>
  );
}

const time = (t: string) => Date.parse(t);
const LIVE_FOR_MS = 60_000;

/** The transcript's lines sorted for showing: each step's answer and pictures
 * by the step, each subagent run's lines by its Agent call, and the agent's own
 * lines (*top*). *heard*: the agent was heard from lately (`Record`);
 * *live*: the session it reports, whose steps alone may still run. */
function indexLines(lines: TranscriptLine[], heard: boolean, live?: string | null) {
  const answered: Answers = new Map();
  const lastAnswered = new Map<string, number>();
  const pictures: Pictures = new Map();
  const runs: Runs = new Map();
  // A subagent's steps are answered beside the agent's, so each run, and the
  // agent's own lines, count their answers apart.
  const flow = (l: TranscriptLine) => `${l.session_id}|${l.run ?? ""}`;
  for (const l of lines) {
    if (l.kind === "picture" && l.step != null && l.path) {
      const key = stepKey(l.session_id, l.step);
      pictures.set(key, [...(pictures.get(key) ?? []), l]);
    }
    if (!answers(l)) continue;
    answered.set(stepKey(l.session_id, l.step), l);
    lastAnswered.set(flow(l), Math.max(lastAnswered.get(flow(l)) ?? 0, l.step ?? 0));
  }
  const saysDone = lines.some((l) => l.kind === "done");
  const lastStep = [...lines].reverse().find((l) => l.kind === "step");
  // Only the live session runs (else the newest): an older one's open steps,
  // and a step its run ended before answering (`ended`), stopped with it.
  const newest = live ?? (lines.length ? lines[lines.length - 1].session_id : null);
  const running = (step: TranscriptLine) =>
    heard &&
    !step.ended &&
    step.session_id === newest &&
    (step.subagent != null
      ? !answered.has(stepKey(step.session_id, step.seq))
      : saysDone
        ? (step.seq ?? 0) > (lastAnswered.get(flow(step)) ?? 0)
        : step === lastStep);
  // The answers and pictures show on their steps, not as lines of their own,
  // and a subagent's lines under its run.
  const shown = lines.filter((l) => !answers(l) && l.kind !== "picture");
  for (const l of shown) {
    if (l.run == null) continue;
    const key = stepKey(l.session_id, l.run);
    runs.set(key, [...(runs.get(key) ?? []), l]);
  }
  const calls = shown.filter((l) => l.kind === "step" && l.subagent != null);
  return { answered, pictures, runs, running, calls, top: shown.filter((l) => l.run == null) };
}

/** Every subagent run in the experiment, however old, not only those the chat
 * has loaded: read again when a loaded run starts or ends. *shown*, a run the
 * chat hasn't loaded: its own lines, read when the Subagents tab opens it. */
function useAllRuns(lines: TranscriptLine[], shown: string | null) {
  const calls = new Set<string>();
  for (const l of lines) if (l.kind === "step" && l.subagent != null) calls.add(stepKey(l.session_id, l.seq));
  const seen = [...calls]
    .map((key) => (lines.some((l) => answers(l) && stepKey(l.session_id, l.step) === key) ? `${key}+` : key))
    .join(",");
  const all = useQuery({
    queryKey: ["app/agent/transcript-runs", seen],
    queryFn: () => api<{ entries: TranscriptLine[] }>("/app/agent/transcript/runs"),
    placeholderData: keepPreviousData,
  });
  const [session, call] = shown
    ? [shown.slice(0, shown.lastIndexOf("|")), shown.slice(shown.lastIndexOf("|") + 1)]
    : [];
  const loaded = shown != null && lines.some((l) => l.run != null && stepKey(l.session_id, l.run) === shown);
  const run = useQuery({
    queryKey: ["app/agent/transcript-runs", "run", shown],
    queryFn: () =>
      api<{ entries: TranscriptLine[] }>(
        `/app/agent/transcript/runs/${encodeURIComponent(session!)}/${encodeURIComponent(call!)}`,
      ),
    enabled: shown != null && !loaded && /^\d+$/.test(call ?? ""),
  });
  return { all: all.data?.entries ?? [], run: loaded ? [] : (run.data?.entries ?? []) };
}

/** The chat's index with every run in it: the calls and answers of *all*, and
 * the lines of *run*, a run the chat hasn't loaded. */
function withAllRuns(idx: ReturnType<typeof indexLines>, all: TranscriptLine[], run: TranscriptLine[]) {
  const answered: Answers = new Map(idx.answered);
  const pictures: Pictures = new Map(idx.pictures);
  const runs: Runs = new Map(idx.runs);
  const byKey = new Map<string, TranscriptLine>();
  for (const l of [...all, ...run]) {
    if (answers(l)) {
      if (!answered.has(stepKey(l.session_id, l.step))) answered.set(stepKey(l.session_id, l.step), l);
    } else if (l.kind === "picture" && l.step != null && l.path) {
      const key = stepKey(l.session_id, l.step);
      if (!idx.pictures.has(key)) pictures.set(key, [...(pictures.get(key) ?? []), l]);
    } else {
      if (l.run != null) {
        const key = stepKey(l.session_id, l.run);
        if (!idx.runs.has(key)) runs.set(key, [...(runs.get(key) ?? []), l]);
      }
      // A run a subagent started (a worker asking the Verifier) is a line of
      // its parent's run and a run of its own.
      if (l.kind === "step" && l.subagent != null) byKey.set(stepKey(l.session_id, l.seq), l);
    }
  }
  // The loaded lines win: they are the newest read.
  for (const c of idx.calls) byKey.set(stepKey(c.session_id, c.seq), c);
  const calls = [...byKey.values()].sort((a, b) => time(a.t) - time(b.t));
  return { ...idx, answered, pictures, runs, calls };
}

/** *heard*: the agent was heard from lately, so a step it started may still run
 * with no lines coming (a long milling call). A step runs until its answer
 * comes, while the agent is heard from and no later step of its session has
 * been answered (a call cut short never answers). An agent that never says a
 * step is done shows only its newest step as running. */
function Record({
  rows,
  lines: all,
  show,
  heard,
  live,
  now,
  calls,
  onOpen,
}: {
  rows: RecentRow[];
  lines: TranscriptLine[];
  show: Show;
  heard: boolean;
  live?: string | null;
  now?: string | null;
  calls: boolean;
  onOpen?: (call: TranscriptLine) => void;
}) {
  const out: JSX.Element[] = [];
  let run: RecentRow[] = [];
  let working: TranscriptLine[] = [];
  const indexed = indexLines(all, heard, live);
  const { answered, pictures, runs, running } = indexed;
  // An agent often prints its answer and sends it as a message too: the
  // message is shown, so the same words are left out of its Working block.
  const sameWords = (text: string) => text.replace(/\s+/g, " ").trim();
  const told = new Set(rows.filter((row) => row.kind !== "action").map((row) => sameWords(row.text ?? "")));
  const lines = indexed.top.filter((l) => !(l.kind === "said" && told.has(sameWords(l.text))));
  // Keyed by what a row says, not where it sits: the oldest rows drop off the
  // window, and a run keyed by position would lose whether the reader opened it.
  const seen = new Map<string, number>();
  const keyOf = (row: RecentRow) => {
    const base = `${row.kind}|${row.when}|${row.text}`;
    const n = seen.get(base) ?? 0;
    seen.set(base, n + 1);
    return `${base}|${n}`;
  };
  const end = () => {
    if (run.length) out.push(<Actions key={keyOf(run[0])} rows={run} folded={show === "all"} />);
    run = [];
  };
  const endWorking = (live = false) => {
    if (working.length) {
      end();
      out.push(
        <Working
          key={`w|${working[0].session_id}|${working[0].seq ?? working[0].t}`}
          lines={working}
          folded={show === "all"}
          live={live}
          answered={answered}
          pictures={pictures}
          runs={runs}
          running={running}
          onOpen={onOpen}
          now={now}
          calls={calls}
        />,
      );
    }
    working = [];
  };
  const transcript = show === "all" || show === "transcript";
  let next = 0;
  for (const row of rows) {
    // What the agent printed before this row, between it and the one before.
    while (next < lines.length && row.at && time(lines[next].t) < time(row.at)) working.push(lines[next++]);
    if (transcript) endWorking();
    else working = [];
    if (row.kind === "action") {
      if (show !== "conversation") run.push(row);
    } else if (show !== "actions") {
      end();
      out.push(<Message key={keyOf(row)} row={row} />);
    }
  }
  end();
  if (transcript) {
    working.push(...lines.slice(next));
    // The newest block is live, and open, while its lines still arrive or a
    // step in it still runs.
    const last = working[working.length - 1];
    const stillRuns = working.some(
      (l) => l.kind === "step" && !answered.has(stepKey(l.session_id, l.seq)) && running(l),
    );
    endWorking(!!last && (stillRuns || Date.now() - time(last.t) < LIVE_FOR_MS));
  }
  return <>{out}</>;
}

// How long a message found by the quick search stays lit.
const FOUND_MS = 1600;

// The app's pages, as the quick search lists them.
const PAGE_LINKS: [string, string][] = [
  ["microscope", "Microscope"],
  ["experiment", "Experiment"],
  ["lamellae", "Lamellae"],
  ["grids", "Grids"],
  ["positions", "Positions"],
  ["events", "Events"],
];
const LEVELS: [string, string][] = [
  ["off", "the agent can read and do nothing"],
  ["watch", "it reads and adds notes, acts on nothing"],
  ["assist", "each action waits for your approval"],
  ["drive", "it acts on the session itself"],
];

/** What the quick search lists on the agent page: commands, panels, pages and,
 * once something is typed, the chat, review items, plan steps, lamellae and
 * subagent runs the page has read. Stop and the safety buttons stay where they are. */
function paletteEntries(p: {
  tabs: ColumnTab[];
  rows: RecentRow[];
  review: ReviewItem[];
  steps: AgentPlan["steps"];
  lamellae: ItemSummary[];
  runs: TranscriptLine[];
  show: Show;
  calls: boolean;
  onTab: (id: string) => void;
  onPlan: () => void;
  onKnowledge: () => void;
  onShow: (show: Show) => void;
  onCalls: () => void;
  onReview: (id: string) => void;
  onRun: (call: TranscriptLine) => void;
  onMessage: (at: string) => void;
}): PaletteEntry[] {
  const out: PaletteEntry[] = [];
  const slash = <SquareSlash size={14} />;
  for (const c of COMMANDS) {
    if (c.name === "/level") continue;
    out.push({
      id: `cmd${c.name}`,
      group: "Commands",
      label: c.name,
      detail: c.say,
      icon: slash,
      run: () => compose(`${c.name} `),
    });
  }
  for (const [level, say] of LEVELS)
    out.push({
      id: `level-${level}`,
      group: "Commands",
      label: `/level ${level}`,
      detail: `Set the level: ${say}`,
      icon: slash,
      words: "level",
      run: () => compose(`/level ${level}`),
    });
  const panel = <PanelRight size={14} />;
  out.push({
    id: "plan",
    group: "Panels",
    label: "Open the plan",
    icon: <FileText size={14} />,
    words: "plan.md steps",
    run: p.onPlan,
  });
  for (const t of p.tabs)
    out.push({
      id: `tab-${t.id}`,
      group: "Panels",
      label: t.label,
      detail: "Side column",
      icon: t.icon ?? panel,
      run: () => p.onTab(t.id),
    });
  out.push({
    id: "knowledge",
    group: "Panels",
    label: "Knowledge",
    detail: "The lab's notes and skills",
    icon: <BookOpen size={14} />,
    run: p.onKnowledge,
  });
  for (const [key, word] of SHOWS)
    if (key !== p.show)
      out.push({
        id: `show-${key}`,
        group: "Panels",
        label: `Show ${word.toLowerCase()}`,
        detail: "In the chat",
        icon: <ListFilter size={14} />,
        words: "filter",
        run: () => p.onShow(key),
      });
  out.push({
    id: "calls",
    group: "Panels",
    label: p.calls ? "Hide tool calls" : "Show tool calls",
    detail: "In the chat",
    icon: <SlidersHorizontal size={14} />,
    run: p.onCalls,
  });
  for (const [page, name] of PAGE_LINKS)
    out.push({
      id: `page-${page}`,
      group: "Go to",
      label: name,
      detail: "Page",
      icon: <Compass size={14} />,
      run: () => openPage(`/ui/${page}`),
    });
  out.push({
    id: "page-settings",
    group: "Go to",
    label: "Settings",
    icon: <SettingsIcon size={14} />,
    run: () => openPage("/ui/settings"),
  });
  // Found only once something is typed, newest first.
  for (const item of [...p.review].reverse())
    out.push({
      id: `review-${item.id}`,
      group: "Review",
      label: item.title,
      detail: item.about || item.text,
      words: `${item.text} ${item.state.replace("_", " ")}`,
      icon: <ClipboardCheck size={14} />,
      find: true,
      run: () => p.onReview(item.id),
    });
  p.steps.forEach((step, i) =>
    out.push({
      id: `step-${i}`,
      group: "Plan",
      label: step.text,
      detail: [step.group, step.done ? "done" : ""].filter(Boolean).join(" · "),
      icon: step.done ? <Check size={14} /> : <ListChecks size={14} />,
      find: true,
      run: p.onPlan,
    }),
  );
  for (const item of p.lamellae)
    out.push({
      id: `item-${item.item_name}`,
      group: "Lamellae",
      label: item.item_name,
      detail: item.last_completed_task ? `Last: ${item.last_completed_task}` : undefined,
      words: "lamella item",
      icon: <Layers size={14} />,
      find: true,
      run: () => openPage(`/ui/lamellae?item=${encodeURIComponent(item.item_name)}`),
    });
  for (const c of [...p.runs].reverse())
    out.push({
      id: `run-${stepKey(c.session_id, c.seq)}`,
      group: "Subagents",
      label: agentName(c.subagent ?? ""),
      detail: c.text,
      words: "subagent run",
      icon: <Bot size={14} />,
      find: true,
      run: () => p.onRun(c),
    });
  for (const row of [...p.rows].reverse()) {
    if (row.kind === "action" || !row.at) continue;
    const text = splitAttached(row.text).text.replace(/\s+/g, " ").trim();
    if (!text) continue;
    out.push({
      id: `row-${row.at}-${row.kind}`,
      group: "Chat",
      label: row.kind === "you" ? "You" : row.kind === "note" ? "Agent note" : "Agent",
      detail: `${row.when} · ${text}`,
      words: text,
      icon: <MessageCircle size={14} />,
      find: true,
      run: () => p.onMessage(row.at),
    });
  }
  return out;
}

/** *extraTabs* go at the end of the side column: what the page's host adds
 * (the Hub's Files, for an agent on the hub computer). */
export function AgentPage({
  extraTabs,
  noInstrument = false,
  folder,
}: {
  extraTabs?: ColumnTab[];
  /** An agent with no instrument: no level to set. */
  noInstrument?: boolean;
  /** The agent's own folder, when the page's host serves it. */
  folder?: AgentFolder;
} = {}) {
  const client = useQueryClient();
  const agent = useQuery({
    queryKey: ["app/agent"],
    queryFn: () => api<AgentState>("/app/agent"),
    refetchInterval: (query) => (working(query.state.data) ? WORKING_EVERY_MS : IDLE_EVERY_MS),
  });
  const isWorking = working(agent.data);
  // The chat's rows, a page at a time: Show earlier reads one more page back.
  const [pages, setPages] = useState(1);
  const recent = useQuery({
    queryKey: ["app/agent/recent", pages],
    queryFn: () => api<{ rows: RecentRow[]; more: boolean }>(`/app/agent/recent?rows=${pages * CHAT_PAGE}`),
    // Keep the rows shown while the longer read answers, so the chat doesn't empty.
    placeholderData: keepPreviousData,
  });
  // Under "app/agent", so news about the agent reads it again.
  const reported = useQuery({
    queryKey: ["app/agent", "session"],
    queryFn: () => api<{ session: ReportedSession | null }>("/app/agent/session"),
  });
  // plan.md: the side panel's steps and the plan dialog. Every edit is news.
  const plan = useQuery({
    queryKey: ["app/agent", "plan"],
    queryFn: () => api<AgentPlan>("/app/agent/plan"),
  });
  const [planOpen, setPlanOpen] = useState(false);
  // The review list: the agent's finished work, its checks and its waits.
  const review = useReview();
  // The side column's Microscope tab and safety row, while the microscope's routes are served.
  const caps = useQuery({ queryKey: ["capabilities"], queryFn: () => api<Capabilities>("/capabilities") });
  const instrument =
    !!caps.data?.routers.microscope && (caps.data.connected !== false || !!caps.data.instruments?.length);
  const fibsem = (caps.data?.instruments?.[0] ?? "fibsem") === "fibsem";
  const safety = useSafetyActions(instrument);
  const gatewayAsk = useGatewayAsk();
  const [shown, setShown] = useMicroscopeShown();
  // The chat or the microscope in the main area, the other in the side column;
  // the chat stays main where there is no microscope or no room for the column.
  const [mainChoice, setMainChoice] = useMainView();
  const wide = useWide();
  const main: MainView = instrument && wide ? mainChoice : "chat";
  const rowsNow = recent.data?.rows ?? [];
  const since = rowsNow.find((r) => r.at)?.at;
  const transcript = useQuery({
    queryKey: ["app/agent/transcript", since],
    queryFn: () =>
      api<{ entries: TranscriptLine[] }>(`/app/agent/transcript${since ? `?since=${encodeURIComponent(since)}` : ""}`),
    // A new oldest row starts a new read: keep the lines shown until it answers,
    // so the blocks don't vanish, fold and jump.
    placeholderData: keepPreviousData,
  });
  // Each read of the agent while it works reads its spend and transcript too.
  useEffect(() => {
    if (!isWorking) return;
    void client.invalidateQueries({ queryKey: ["app/agent", "session"], exact: true }, { cancelRefetch: false });
    void client.invalidateQueries({ queryKey: ["app/agent/transcript"] }, { cancelRefetch: false });
  }, [agent.dataUpdatedAt, isWorking, client]);
  // What it does shows in the app's events before its transcript is read again.
  useEffect(() => {
    if (!isWorking) return;
    return onEvents((events) => {
      const read = client.getQueryState(["app/agent/transcript", since])?.dataUpdatedAt ?? 0;
      const sent = events.some((e) => e.kind === "agent_transcript");
      if (sent || Date.now() - read > TRANSCRIPT_GAP_MS) {
        void client.invalidateQueries({ queryKey: ["app/agent/transcript"] }, { cancelRefetch: false });
      }
    });
  }, [isWorking, since, client]);
  const [show, setShow] = useState<Show>("all");
  const [calls, setCalls] = useState(readCalls);
  const [knowledge, setKnowledge] = useState(false);
  const list = useRef<HTMLDivElement>(null);
  // Kept at the newest row while the reader hasn't scrolled up from it.
  const pinned = useRef(true);
  // The operator's messages the agent hasn't read wait below the chat, under
  // whatever it does meanwhile; read, each sits where the agent read it.
  // Side questions (/btw) and their answers go to the side chat, not here.
  const all = (recent.data?.rows ?? []).filter((r) => !r.aside);
  const asides = (recent.data?.rows ?? []).filter((r) => r.aside);
  const rows = all.filter((r) => !(r.kind === "you" && r.message_id && !r.read));
  const unread = all.filter((r) => r.kind === "you" && r.message_id && !r.read);
  // The agent's message that waits for an answer, until the operator writes.
  const waits = waitingOn(all);
  const a = agent.data;
  // What fibsem-agent printed: shown from its first step, before any message.
  const lines = transcript.data?.entries ?? [];
  // A row that arrives while the reader is scrolled up shows the way down to it.
  const [newer, setNewer] = useState(false);
  const attach = useAttachments(folder?.uploadTo);
  // Files dragged over the chat: enter and leave fire for each child, so count them.
  const drags = useRef(0);
  const [dragging, setDragging] = useState(false);
  // The subagent run the Subagents tab shows, by its call's key (null: the
  // list); *focus* brings the tab to the front, then clears so opening a run
  // again does too.
  const [shownRun, setShownRun] = useState<string | null>(null);
  const [focus, setFocus] = useState<string | null>(null);
  useEffect(() => {
    if (focus) setFocus(null);
  }, [focus]);
  // The quick search (Cmd/Ctrl+K), and the review item it last opened.
  const [palette, setPalette] = useState(false);
  usePaletteKey(() => setPalette((on) => !on));
  const [reviewOpen, setReviewOpen] = useState<{ id: string } | null>(null);
  // Read once by the Review tab as it opens, then cleared, so going back to the tab doesn't reopen it.
  useEffect(() => {
    if (reviewOpen) setReviewOpen(null);
  }, [reviewOpen]);
  const lamellae = useQuery({
    queryKey: ["app/experiment"],
    queryFn: () => api<{ items: ItemSummary[] }>("/app/experiment"),
    enabled: palette && !!agent.data?.experiment,
  });
  const newest = rows.length ? rows[rows.length - 1].at : "";
  const seen = useRef(newest);
  useEffect(() => {
    if (newest === seen.current) return;
    seen.current = newest;
    if (!pinned.current) setNewer(true);
  }, [newest]);
  const toNewest = () => {
    const el = list.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: scrollMotion() });
  };
  // Show earlier keeps the reader where they were: the rows it adds go above.
  const fromBottom = useRef<number | null>(null);
  const showEarlier = () => {
    const el = list.current;
    if (el) fromBottom.current = el.scrollHeight - el.scrollTop;
    pinned.current = false;
    setPages((n) => n + 1);
  };
  useLayoutEffect(() => {
    const el = list.current;
    if (!el) return;
    if (fromBottom.current != null && !recent.isPlaceholderData) {
      el.scrollTop = el.scrollHeight - fromBottom.current;
      fromBottom.current = null;
    } else if (pinned.current) el.scrollTop = el.scrollHeight;
  });
  // Pictures land after the rows are drawn, and a card or the composer growing
  // below shrinks the record: keep the newest in view.
  useEffect(() => {
    const el = list.current;
    if (!el) return;
    const keep = () => pinned.current && (el.scrollTop = el.scrollHeight);
    const watcher = new ResizeObserver(keep);
    watcher.observe(el);
    for (const child of el.children) watcher.observe(child);
    return () => watcher.disconnect();
  });

  const allRuns = useAllRuns(transcript.data?.entries ?? [], shownRun);
  // A failed read keeps the last answer on screen; the top line says why.
  if (!a) return agent.error ? <ErrorLine error={agent.error} className="p-5" /> : null;
  const request = a.request && ["pending", "applying"].includes(a.request.status) ? a.request : null;
  const label = SHOWS.find(([key]) => key === show)![1];
  // The newest step, unanswered, is the one the record shows running.
  const entries = transcript.data?.entries ?? [];
  const lastStep = [...entries].reverse().find((l) => l.kind === "step");
  const nowOnStep =
    (show === "all" || show === "transcript") &&
    isWorking &&
    !a.stopped &&
    lastStep != null &&
    !lastStep.ended &&
    !entries.some((l) => answers(l) && l.session_id === lastStep.session_id && l.step === lastStep.seq);
  const session = reported.data?.session;
  const heard = isWorking && !a.stopped;
  const idx = withAllRuns(indexLines(entries, heard, session?.session_id), allRuns.all, allRuns.run);
  const openRun = (call: TranscriptLine) => {
    setShownRun(stepKey(call.session_id, call.seq));
    setFocus("subagents");
  };
  // The subagents running: the one the lead waits on, and how many in the background.
  const runsLine = (
    <RunsLine
      running={idx.calls.filter((c) => !idx.answered.has(stepKey(c.session_id, c.seq)) && idx.running(c))}
      name={(c) => agentName(c.subagent ?? "")}
      onOpen={openRun}
      onList={() => {
        setShownRun(null);
        setFocus("subagents");
      }}
    />
  );
  const panel = hasPanel(session) ? (
    <SidePanel
      session={session}
      plan={plan.data}
      budgetLow={a.budget_low}
      onOpenPlan={() => setPlanOpen(true)}
      runs={idx.calls}
      onOpenRun={openRun}
    />
  ) : null;
  const switchMain = (view: MainView) => {
    setMainChoice(view);
    // What leaves the main area comes to the front of the column.
    setFocus(main);
  };
  const switcher = instrument && wide ? <MainSwitch view={main} onChange={switchMain} /> : null;
  const tabs: ColumnTab[] = [
    {
      id: "session",
      label: "Session",
      icon: <ListChecks size={14} />,
      render: () =>
        panel ?? (
          <p className="m-0 text-[13px] text-muted-foreground">
            The agent's goal, plan and budget show here once it reports them.
          </p>
        ),
    },
  ];
  if (review.data?.items.length)
    tabs.push({
      id: "review",
      label: "Review",
      icon: <ClipboardCheck size={14} />,
      badge: review.data.counts.waiting ? (
        <span className="block size-1.5 rounded-full bg-[var(--fibsem-warn-color)]" aria-label="waiting on you" />
      ) : undefined,
      render: () => <ReviewTab open={reviewOpen} />,
    });
  if (main !== "chat")
    tabs.unshift({
      id: "chat",
      label: "Chat",
      icon: <MessageSquare size={14} />,
      // Shown on the tab and the folded rail, as the chat may be behind another tab.
      badge:
        request || gatewayAsk ? (
          <span className="block size-1.5 rounded-full bg-[var(--fibsem-warn-color)]" aria-label="waiting on you" />
        ) : undefined,
      fill: true,
      render: () => chat,
    });
  if (main !== "microscope" && instrument)
    tabs.push({
      id: "microscope",
      label: "Microscope",
      icon: <Microscope size={14} />,
      menu: <MicroscopeCustomise fibsem={fibsem} shown={shown} onChange={setShown} />,
      render: () => (
        <MicroscopeTab
          fibsem={fibsem}
          shown={shown}
          live={<LiveLine agent={a} heard={isWorking && !a.stopped} hide={false} />}
          onOpenPage={() => openPage("/ui/microscope")}
        />
      ),
    });
  tabs.push({
    id: "side",
    label: "Side chat",
    icon: <MessageCircle size={14} />,
    badge: asking(asides) ? (
      <span className="block size-1.5 rounded-full bg-primary" aria-label="waiting for an answer" />
    ) : undefined,
    render: () => <SideChat rows={asides} agent={a} />,
  });
  tabs.push(...(extraTabs ?? []));
  if (idx.calls.length) {
    const call = idx.calls.find((c) => stepKey(c.session_id, c.seq) === shownRun);
    const answer = call && idx.answered.get(shownRun!);
    tabs.push({
      id: "subagents",
      label: "Subagents",
      icon: <Bot size={14} />,
      badge: idx.calls.some((c) => !idx.answered.has(stepKey(c.session_id, c.seq)) && idx.running(c)) ? (
        <span className="block size-1.5 rounded-full bg-primary" aria-label="one is running" />
      ) : undefined,
      render: () =>
        call ? (
          <div className="flex flex-col gap-3">
            <RunCard
              tab
              back={{ count: idx.calls.length, onBack: () => setShownRun(null) }}
              call={call}
              answer={answer}
              live={!answer && idx.running(call)}
              parent={
                call.run != null
                  ? idx.calls.find((p) => stepKey(p.session_id, p.seq) === stepKey(call.session_id, call.run))
                  : undefined
              }
              onOpen={openRun}
              answered={idx.answered}
              pictures={idx.pictures}
              runs={idx.runs}
              running={idx.running}
              now={a.now}
              calls={calls}
            />
          </div>
        ) : (
          <SubagentList
            calls={idx.calls}
            answered={idx.answered}
            running={idx.running}
            lines={idx.runs}
            onOpen={openRun}
          />
        ),
    });
  }
  // A message found in the quick search: shown (Actions alone hides messages), scrolled to and lit briefly.
  const jumpTo = (at: string) => {
    if (main !== "chat") setFocus("chat");
    if (show === "actions") setShow("all");
    pinned.current = false;
    setTimeout(() => {
      const el = list.current?.querySelector<HTMLElement>(`[data-row="${CSS.escape(at)}"]`);
      if (!el) return;
      el.scrollIntoView({ block: "center", behavior: scrollMotion() });
      el.classList.add("ring-2", "ring-primary");
      setTimeout(() => el.classList.remove("ring-2", "ring-primary"), FOUND_MS);
    }, 50);
  };
  const found = paletteEntries({
    tabs,
    rows: all,
    review: review.data?.items ?? [],
    steps: plan.data?.steps ?? [],
    lamellae: lamellae.data?.items ?? [],
    runs: idx.calls,
    show,
    calls,
    onTab: setFocus,
    onPlan: () => setPlanOpen(true),
    onKnowledge: () => setKnowledge(true),
    onShow: setShow,
    onCalls: () => {
      keepCalls(!calls);
      setCalls(!calls);
    },
    onReview: (id) => {
      setReviewOpen({ id });
      setFocus("review");
    },
    onRun: openRun,
    onMessage: jumpTo,
  });
  const chat = (
    <div
      className="mx-auto flex h-full w-full max-w-[880px] min-w-0 flex-col px-4 md:px-5"
      onDragEnter={(e) => {
        if (!carriesFiles(e)) return;
        drags.current += 1;
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (carriesFiles(e) && --drags.current <= 0) setDragging(false);
      }}
      onDragOver={(e) => carriesFiles(e) && e.preventDefault()}
      onDrop={(e) => {
        if (!carriesFiles(e)) return;
        e.preventDefault();
        drags.current = 0;
        setDragging(false);
        if (a.experiment || folder) attach.add(e.dataTransfer.files);
      }}
    >
      <div className="flex items-center justify-end gap-3 pt-2.5">
        <button
          className="mr-auto flex cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[12px] text-muted-foreground hover:bg-accent hover:text-foreground"
          onClick={() => setPalette(true)}
          aria-keyshortcuts="Meta+K Control+K"
        >
          <Search size={14} />
          Search
          <kbd className="rounded border border-border px-1 text-[11px]">{PALETTE_KEY}</kbd>
        </button>
        <Palette open={palette} onOpenChange={setPalette} entries={found} />
        <button
          className="flex cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[12px] text-muted-foreground hover:bg-accent hover:text-foreground"
          onClick={() => setKnowledge(true)}
        >
          <BookOpen size={14} />
          Knowledge
        </button>
        <KnowledgeDialog open={knowledge} onOpenChange={setKnowledge} />
        <Popup
          label="Show"
          align="right"
          className="top-[calc(100%+4px)] bottom-auto w-44"
          trigger={(open, toggle) => (
            <button
              className="flex cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[12px] text-muted-foreground hover:bg-accent hover:text-foreground"
              aria-haspopup="menu"
              aria-expanded={open}
              onClick={toggle}
            >
              <ListFilter size={14} />
              {label}
            </button>
          )}
        >
          {(close) => (
            <div role="menu" className="flex flex-col">
              {SHOWS.map(([key, word]) => (
                <button
                  key={key}
                  role="menuitemradio"
                  aria-checked={key === show}
                  className={cn(
                    "cursor-pointer rounded border-0 bg-transparent px-2 py-1.5 text-left text-[13px] text-foreground hover:bg-accent",
                    key === show && "bg-accent",
                  )}
                  onClick={() => {
                    setShow(key);
                    close();
                  }}
                >
                  {word}
                </button>
              ))}
              <div className="my-1 border-t border-border" />
              <button
                role="menuitemcheckbox"
                aria-checked={calls}
                className="flex cursor-pointer items-center justify-between rounded border-0 bg-transparent px-2 py-1.5 text-left text-[13px] text-foreground hover:bg-accent"
                onClick={() => {
                  keepCalls(!calls);
                  setCalls(!calls);
                  close();
                }}
              >
                Show tool calls
                {calls && <Check size={14} />}
              </button>
            </div>
          )}
        </Popup>
        {panel && (
          <div className="lg:hidden">
            <Popup
              label="Goal and to do"
              align="right"
              className="top-[calc(100%+4px)] bottom-auto w-[min(18rem,calc(100vw-2rem))] p-3"
              trigger={(open, toggle) => (
                <button
                  className="flex cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[12px] text-muted-foreground hover:bg-accent hover:text-foreground"
                  aria-expanded={open}
                  onClick={toggle}
                >
                  <ListChecks size={14} />
                  Goal and to do
                </button>
              )}
            >
              {() => panel}
            </Popup>
          </div>
        )}
        {main === "chat" && switcher}
      </div>
      <div className="relative flex min-h-0 flex-1 flex-col">
        <section
          aria-label="Record"
          ref={list}
          className="min-h-0 flex-1 overflow-y-auto py-1"
          onScroll={(e) => {
            const el = e.currentTarget;
            pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
            if (pinned.current) setNewer(false);
          }}
        >
          <div>
            {a.session && <div className="py-1.5 pl-2.5 text-[13px] text-muted-foreground">{a.session}</div>}
            {recent.data?.more && (
              <div className="flex justify-center py-1.5">
                <button
                  type="button"
                  className="rounded-md border px-2.5 py-1 text-[13px] text-muted-foreground hover:bg-muted disabled:opacity-60"
                  disabled={recent.isPlaceholderData}
                  onClick={showEarlier}
                >
                  {recent.isPlaceholderData ? "Reading…" : "Show earlier"}
                </button>
              </div>
            )}
            {all.length || lines.length ? (
              <Record
                rows={rows}
                lines={lines}
                show={show}
                heard={heard}
                live={reported.data?.session?.session_id}
                now={a.now}
                calls={calls}
                onOpen={openRun}
              />
            ) : isWorking && !agent.data?.stopped ? (
              <div className="flex items-center justify-center gap-1.5 py-8 text-[13px] text-muted-foreground">
                <Loader size={13} className="shrink-0 animate-spin" aria-hidden />
                The agent is starting: it connects, then reads its skills and playbook. Its steps show here as it takes
                them.
              </div>
            ) : (
              <div className="py-8 text-center text-[13px] text-muted-foreground">
                No messages yet. What you write here waits for the agent: it reads it on its next turn, or when one
                connects.
              </div>
            )}
          </div>
        </section>
        {dragging && (
          <div className="pointer-events-none absolute inset-0 z-20 flex flex-col items-center justify-center gap-1.5 rounded-lg border-2 border-dashed border-primary bg-primary/5 text-center">
            {a.experiment || folder ? (
              <>
                <div className="text-[15px]">Drop to attach</div>
                <div className="text-[13px] text-muted-foreground">
                  {folder
                    ? "Saved in the agent's own folder, under uploads/, where it reads them"
                    : "Saved in the experiment folder, under notes/, where the agent reads them"}
                </div>
              </>
            ) : (
              <div className="text-[15px]">Open an experiment to attach files</div>
            )}
          </div>
        )}
        {newer && (
          <button
            className="absolute bottom-3 left-1/2 flex -translate-x-1/2 cursor-pointer items-center gap-1.5 rounded-md border border-input bg-popover px-3 py-1.5 text-[12px] text-foreground shadow-[0_4px_14px_rgba(0,0,0,0.4)] hover:bg-accent"
            onClick={toNewest}
          >
            <ArrowDown size={14} />
            Newer messages
          </button>
        )}
      </div>
      {unread.length > 0 && (
        <section
          aria-label="Not read yet"
          className="max-h-[30vh] overflow-y-auto border-t border-dashed border-border pt-1"
        >
          {unread.map((row) => (
            <Message key={row.message_id} row={row} unread={unreadWhy(a)} />
          ))}
        </section>
      )}
      <div className="flex flex-col gap-2.5 border-t border-border pt-3 pb-4">
        {/* Kept while a session runs, so the composer doesn't move as commands start and end.
            Live while something runs; else the running step says it in the record, and
            here only when no step shows it. */}
        <LiveLine agent={a} heard={isWorking && !a.stopped} hide={nowOnStep} />
        {runsLine}
        {a.waiting &&
          (a.waiting.agent_reviewing ? (
            <div className="text-[13px]">
              <b>Agent is reviewing:</b> {a.waiting.proposal}
            </div>
          ) : (
            <div className="text-[13px]">
              <b>Waiting on a decision:</b> {a.waiting.proposal}{" "}
              <span className="text-muted-foreground">· {a.waiting.who}</span>
            </div>
          ))}
        {gatewayAsk && <ConnectCard key={gatewayAsk.id} ask={gatewayAsk} />}
        {request && <RequestCard key={request.request_id} request={request} agent={a} />}
        <Announce rows={recent.data?.rows.filter((r) => !r.aside)} request={request} />
        {waits && (
          <div
            role="status"
            className="flex items-start gap-2 rounded-md border border-[var(--fibsem-warn-color)] bg-[color-mix(in_srgb,var(--fibsem-warn-color)_10%,transparent)] px-3 py-2 text-[13px]"
          >
            <span className="mt-[7px] block size-2 shrink-0 rounded-full bg-[var(--fibsem-warn-color)]" aria-hidden />
            <span className="min-w-0">
              <b className="font-semibold">Waiting on you</b>
              <span className="text-muted-foreground"> · the agent has stopped until you answer</span>
              <span className="line-clamp-2 break-words text-foreground">{plain(waits.text)}</span>
            </span>
          </div>
        )}
        <div
          className={cn(
            "rounded-md",
            dragging && (a.experiment || folder) && "outline-2 outline-offset-2 outline-primary outline-dashed",
          )}
        >
          <Composer
            agent={a}
            attach={attach}
            level={!noInstrument}
            folder={folder}
            onSent={() => (pinned.current = true)}
          />
        </div>
      </div>
    </div>
  );
  // The question the agent waits on, as the Session main view shows it.
  const sessionAsk = request ? (
    <RequestCard key={request.request_id} request={request} agent={a} />
  ) : waits ? (
    <div className="flex flex-col gap-2">
      <span className="line-clamp-4 text-[15px] break-words text-foreground">{plain(waits.text)}</span>
      <button
        className="cursor-pointer self-start border-0 bg-transparent p-0 text-[13px] text-link underline-offset-2 hover:underline"
        onClick={() => setFocus("chat")}
      >
        Reply in the chat
      </button>
    </div>
  ) : null;
  return (
    <div className="flex h-full">
      {main === "session" ? (
        <SessionMain
          agent={a}
          session={session}
          plan={plan.data}
          asking={sessionAsk}
          runs={runsLine}
          switcher={switcher}
          onOpenPlan={() => setPlanOpen(true)}
        />
      ) : main === "microscope" ? (
        <MicroscopeMain
          fibsem={fibsem}
          shown={shown}
          live={<LiveLine agent={a} heard={isWorking && !a.stopped} hide={false} />}
          menu={<MicroscopeCustomise fibsem={fibsem} shown={shown} onChange={setShown} />}
          switcher={switcher}
          onOpenPage={() => openPage("/ui/microscope")}
        />
      ) : (
        chat
      )}
      <SideColumn
        tabs={tabs}
        focus={focus}
        footer={<SafetyRow actions={safety} />}
        rail={<SafetyRow actions={safety} compact />}
      />
      <PlanDialog plan={plan.data} open={planOpen} onOpenChange={setPlanOpen} />
    </div>
  );
}
