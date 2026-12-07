import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, ListFilter, Pin, Search } from "lucide-react";
import { Fragment, type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardTitle, Facts } from "@/components/ui/card";
import { Popup } from "@/components/ui/popup";
import { api, ReachedProvider } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import { dollars, FIELD, ResumeForm, type Session } from "@/pages/gateway/AgentCard";
import { stopped } from "@/pages/gateway/History";
import { Choice } from "@/pages/Events";
import { type Given, givenWords } from "@/pages/hub/Given";
import { agentPagePath, sessionPagePath } from "@/pages/hub/paths";
import { type Instrument, NO_INSTRUMENT } from "@/pages/hub/Sidebar";

/** A session in the Hub's list: the gateway's own row, with the instrument
 * it ran for and the computer it ran on. */
interface HubSession extends Session {
  /** null for a session with no instrument. */
  instrument: string | null;
  runs_on: "hub" | "pc";
  /** What a session on the hub computer was given beyond its folder. */
  settings?: Given | null;
  /** The name a person gave it on this Hub, and whether they pinned it. */
  title?: string | null;
  pinned?: boolean;
  /** Each run of a session on the hub computer, oldest first. */
  runs?: Run[];
}

interface Run {
  started: string;
  ended: string | null;
  reason: string | null;
  spent_usd: number | null;
}

/** A session's runs, one line each: its times, how it ended, what it spent. */
function Runs({ runs }: { runs: Run[] }) {
  return (
    <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] gap-x-3 gap-y-0.5">
      {runs.map((run, at) => (
        <Fragment key={run.started}>
          <span className="whitespace-nowrap text-muted-foreground tabular-nums">
            {fmt.when(run.started)}
            {run.ended ? ` to ${fmt.clock(run.ended)}` : ""}
          </span>
          <span className="min-w-0 break-words">
            {at ? "Resumed" : "Started"}
            {run.ended ? ` · ${run.reason || "ended"}` : " · running"}
          </span>
          <span className="text-right tabular-nums">
            {run.spent_usd != null ? `$${run.spent_usd.toFixed(2)}` : ""}
          </span>
        </Fragment>
      ))}
    </div>
  );
}

/** What a session with no instrument is listed under. */
const listedUnder = (s: { instrument: string | null }) => s.instrument ?? NO_INSTRUMENT;

interface SessionsAnswer {
  sessions: HubSession[];
  unread: { instrument: string; why: string }[];
  more: boolean;
}

const SESSIONS_PAGE = 50;
// The playbook and the person a row leaves unsaid: the ones every row has.
const PLAIN = "plain";
const OPERATOR = "operator";

const lastPart = (folder: string) => folder.split(/[\\/]/).filter(Boolean).pop() ?? folder;

/** What it was given, in a few short words; the whole of it is on hover. */
function givenShort(s: HubSession): string {
  const given = s.settings;
  return [
    s.runs_on === "pc" && "microscope computer",
    given?.code && (given.network ? "code, network" : "code"),
    given?.folder && `${given.write ? "writes" : "reads"} ${lastPart(given.folder)}`,
  ]
    .filter(Boolean)
    .join(" · ");
}

type Shown = "ok" | "warn" | "off";

/** A session's status as a word, its colour, and why when there is more to say. */
function status(s: HubSession): { word: string; shown: Shown; why: string | null } {
  const why = s.status_reason ?? s.ended ?? null;
  switch (s.status) {
    case "running":
      return { word: "Running", shown: "ok", why: null };
    case "waiting":
      return { word: "Waiting", shown: "warn", why: "waiting for its app" };
    case "crashed":
      return { word: "Crashed", shown: "warn", why: why ?? "stopped without saying why" };
    case "left":
      return { word: "Left open", shown: "warn", why: why ?? "left unfinished when its program closed" };
    default:
      return s.ended != null || s.status === "ended"
        ? { word: "Ended", shown: "off", why }
        : { word: "Running", shown: "ok", why: null };
  }
}

const BADGE: Record<Shown, string> = {
  ok: "bg-[color-mix(in_srgb,var(--fibsem-ok-color)_18%,transparent)] text-[var(--fibsem-ok-color)]",
  warn: "bg-[color-mix(in_srgb,var(--fibsem-semantic-warning-color)_18%,transparent)] text-[var(--fibsem-semantic-warning-color)]",
  off: "bg-accent text-muted-foreground",
};

const ROW =
  "grid grid-cols-1 items-center gap-0.5 border-t border-border py-2 text-[13px] sm:grid-cols-[68px_minmax(0,1fr)_120px_150px_76px_56px] sm:gap-3";

const dayOf = (iso: string | null) => fmt.day(iso);

function SessionRow({ session, canResume }: { session: HubSession; canResume: boolean }) {
  const [open, setOpen] = useState(false);
  const [resuming, setResuming] = useState(false);
  const said = status(session);
  const goal = (session.goal ?? "").split("\n")[0];
  const name = session.title || goal;
  const onHub = session.runs_on === "hub";
  const page =
    onHub && session.session_id && session.instrument === null
      ? sessionPagePath(session.session_id)
      : said.shown !== "off" && session.instrument
        ? agentPagePath(session.instrument)
        : null;
  const given = givenWords(session.settings);
  const rows: [string, ReactNode][] = [["Goal", session.goal ?? "None given"]];
  if (session.playbook) rows.push(["Playbook", session.playbook]);
  if (given.length) rows.push(["Given", given.join(" · ")]);
  rows.push(["Ran on", onHub ? "this hub computer" : "the microscope computer"]);
  if (session.who) rows.push(["Started by", session.who]);
  if (said.why) rows.push([said.shown === "off" ? "Ended" : "Status", said.why]);
  if (session.runs?.length) rows.push(["Runs", <Runs runs={session.runs} />]);
  if (session.last_active) rows.push(["Last active", fmt.when(session.last_active)]);
  // The agent program's last line of output: worth reading only when it didn't end as asked.
  if (session.output && said.shown === "warn")
    rows.push(["Last output", <span className="font-mono text-xs">{session.output}</span>]);
  if (session.cannot_resume) rows.push(["Can't resume", session.cannot_resume]);
  if (session.session_id)
    rows.push(["Session", <span className="font-mono text-xs">{session.session_id}</span>]);
  const Chevron = open ? ChevronDown : ChevronRight;
  return (
    <>
      <div className={ROW}>
        <span className="whitespace-nowrap text-muted-foreground tabular-nums">{fmt.clock(session.started)}</span>
        <button
          onClick={() => setOpen(!open)}
          aria-expanded={open}
          title={session.goal ?? undefined}
          className="flex min-w-0 cursor-pointer items-center gap-1 border-0 bg-transparent p-0 text-left text-[13px] text-foreground"
        >
          <Chevron size={14} className="shrink-0 text-muted-foreground" />
          <span className="min-w-0 truncate">
            {name || <span className="text-muted-foreground">No goal given</span>}
            {session.playbook && session.playbook !== PLAIN && (
              <span className="text-muted-foreground"> · {session.playbook}</span>
            )}
            {session.who && session.who !== OPERATOR && (
              <span className="text-muted-foreground"> · by {session.who}</span>
            )}
          </span>
          {session.pinned && <Pin size={11} className="shrink-0 text-muted-foreground" aria-label="Pinned" />}
        </button>
        <span className="truncate text-muted-foreground">{listedUnder(session)}</span>
        <span className="truncate text-muted-foreground" title={given.join("\n") || undefined}>
          {givenShort(session)}
        </span>
        <span>
          <span
            title={said.why ?? undefined}
            className={cn("inline-block rounded-full px-2 py-px text-xs", BADGE[said.shown])}
          >
            {said.word}
          </span>
        </span>
        <span className="text-right tabular-nums">
          {session.spent_usd != null ? `$${session.spent_usd.toFixed(2)}` : ""}
        </span>
      </div>
      {open && (
        <div className="mb-2 flex flex-col gap-2.5 rounded bg-background/40 px-3 py-2.5 sm:ml-[80px]">
          <Facts className="[&_dd]:text-left" rows={rows} />
          {!resuming && (page || canResume) && (
            <div className="flex justify-end gap-2">
              {page && (
                <Button onClick={() => location.assign(page)}>Open</Button>
              )}
              {canResume && <Button onClick={() => setResuming(true)}>Resume…</Button>}
            </div>
          )}
          {canResume && resuming && (
            <ResumeForm
              session={session}
              ready={null}
              onDone={() => setResuming(false)}
              path={onHub ? "/resume" : undefined}
              noLevel={session.instrument === null}
            />
          )}
        </div>
      )}
    </>
  );
}

const HEAD = "px-2 py-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase";
const flip = (list: string[], value: string) =>
  list.includes(value) ? list.filter((v) => v !== value) : [...list, value];
// What the filter can leave out by status; an instrument is left out by its name.
const RUNNING = "status:running";
const ENDED = "status:ended";

/** Every agent session the Hub knows of, on this hub computer and on each
 * instrument's computer, newest first by day, with what they spent. Resume is asked
 * where the session ran. */
export function HubSessions({ instruments }: { instruments: Instrument[] }) {
  const [pages, setPages] = useState(1);
  // What the filter leaves out: a status, or an instrument's name.
  const [off, setOff] = useState<string[]>([]);
  const [find, setFind] = useState("");
  const sessions = useQuery({
    queryKey: ["hub/sessions", pages],
    queryFn: () => api<SessionsAnswer>(`/hub/sessions?limit=${SESSIONS_PAGE * pages}`),
    refetchInterval: 5000,
    placeholderData: keepPreviousData,
  });
  const data = sessions.data;
  const all = data?.sessions ?? [];
  const names = [...new Set([...all.map(listedUnder), ...instruments.map((i) => i.name)])];
  const words = find.trim().toLowerCase();
  const shown = all.filter(
    (s) =>
      !off.includes(`in:${listedUnder(s)}`) &&
      !off.includes(status(s).shown === "off" ? ENDED : RUNNING) &&
      (!words ||
        [s.title, s.goal, s.session_id, s.playbook].some((text) => text?.toLowerCase().includes(words))),
  );
  // An instrument that has an agent now takes no other until that one ends.
  const busy = (name: string) => !!instruments.find((i) => i.name === name)?.agent;
  const spent: Record<string, number> = {};
  for (const s of shown)
    if (s.spent_usd != null) spent[listedUnder(s)] = (spent[listedUnder(s)] ?? 0) + s.spent_usd;
  const total = Object.values(spent).reduce((sum, usd) => sum + usd, 0);
  const days: [string, HubSession[]][] = [];
  for (const s of shown) {
    const day = dayOf(s.started);
    if (days.length && days[days.length - 1][0] === day) days[days.length - 1][1].push(s);
    else days.push([day, [s]]);
  }
  const filtered = off.length > 0 || !!words;
  const count = (test: (s: HubSession) => boolean) => all.filter(test).length;
  return (
    <>
      <div className="flex items-center gap-3">
        <h1 className="m-0 flex-1 text-[17px] font-semibold">Sessions</h1>
        <label className="relative flex items-center">
          <Search size={13} className="pointer-events-none absolute left-2 text-muted-foreground" />
          <input
            value={find}
            onChange={(event) => setFind(event.target.value)}
            placeholder="Search"
            aria-label="Search sessions"
            className={cn(FIELD, "w-52 pl-7")}
          />
        </label>
        <Popup
          label="Session filter"
          side="below"
          align="right"
          className="w-64"
          trigger={(open, toggle) => (
            <Button variant="ghost" onClick={toggle} aria-expanded={open}>
              <ListFilter size={14} />
              {off.length ? `${off.length} hidden` : "Everything"}
            </Button>
          )}
        >
          {() => (
            <div className="flex flex-col divide-y divide-border">
              <div className="flex flex-col py-1">
                <div className={HEAD}>Status</div>
                {(
                  [
                    [RUNNING, "Running"],
                    [ENDED, "Ended"],
                  ] as const
                ).map(([key, label]) => (
                  <Choice
                    key={key}
                    on={!off.includes(key)}
                    label={label}
                    count={count((s) => (status(s).shown === "off") === (key === ENDED))}
                    toggle={() => setOff(flip(off, key))}
                  />
                ))}
              </div>
              <div className="flex flex-col py-1">
                <div className={HEAD}>Instrument</div>
                {names.map((name) => (
                  <Choice
                    key={name}
                    on={!off.includes(`in:${name}`)}
                    label={name}
                    count={count((s) => listedUnder(s) === name)}
                    toggle={() => setOff(flip(off, `in:${name}`))}
                  />
                ))}
              </div>
            </div>
          )}
        </Popup>
      </div>
      {sessions.error && (
        <p className="m-0 text-[13px] text-destructive">{(sessions.error as Error).message}</p>
      )}
      {!!data?.unread.length && (
        <p
          className="m-0 text-[13px] text-muted-foreground"
          title={data.unread.map((u) => `${u.instrument}: ${u.why}`).join("\n")}
        >
          Sessions run on {data.unread.map((u) => `${u.instrument}'s`).join(" and ")} computer are not listed: Not
          Available.
        </p>
      )}
      {data && (
        <Card className="flex flex-col gap-2">
          <div className="flex items-center gap-2">
            <CardTitle>Spent</CardTitle>
            {filtered && <span className="text-xs text-muted-foreground">by what is shown</span>}
            <span className="flex-1" />
            <span className="text-[15px] font-semibold tabular-nums">{dollars(Math.round(total * 100) / 100)}</span>
          </div>
          {Object.keys(spent).length > 1 && (
            <Facts
              rows={Object.entries(spent)
                .sort()
                .map(([name, usd]) => [name, `$${usd.toFixed(2)}`])}
            />
          )}
        </Card>
      )}
      <Card className="flex flex-col">
        {data && shown.length === 0 && (
          <p className="m-0 text-[13px] text-muted-foreground">{filtered ? "None match." : "No sessions yet."}</p>
        )}
        {days.map(([day, rows]) => (
          <div key={day} className="flex flex-col">
            <div className="pt-2 pb-1 text-xs font-semibold text-muted-foreground">{day}</div>
            {rows.map((s) => (
              <ReachedProvider
                key={`${s.instrument}-${s.runs_on}-${s.session_id}`}
                value={{
                  // A session that ran on this hub computer is the Hub's own to resume.
                  prefix:
                    s.runs_on === "hub" || s.instrument === null
                      ? "/hub/agents"
                      : `/hub/instruments/${encodeURIComponent(s.instrument)}`,
                  pc: s.runs_on === "hub" ? "this hub computer" : "the microscope computer",
                }}
              >
                <SessionRow
                  session={s}
                  canResume={
                    stopped(s) &&
                    !!s.session_id &&
                    !s.cannot_resume &&
                    (s.instrument === null || !busy(s.instrument))
                  }
                />
              </ReachedProvider>
            ))}
          </div>
        ))}
        {data?.more && (
          <Button variant="ghost" className="mt-2 self-start" onClick={() => setPages((n) => n + 1)}>
            Show older
          </Button>
        )}
      </Card>
    </>
  );
}
