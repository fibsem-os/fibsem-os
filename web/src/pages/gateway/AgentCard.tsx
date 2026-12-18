import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardTitle, Facts, PartRow } from "@/components/ui/card";
import { Prose } from "@/lib/markdown";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { ApiError, api as direct, type Reached, ReachedProvider, useApi, useReached } from "@/lib/api";
import { cn } from "@/lib/utils";
import { KnowledgeDialog } from "@/pages/agent/Knowledge";
import * as fmt from "@/lib/format";
import { Reading } from "@/components/ui/status";

export interface Session {
  session_id: string | null;
  started: string | null;
  playbook: string | null;
  playbook_hash: string | null;
  goal: string | null;
  spent_usd: number | null;
  ended: string | null;
  resumed?: boolean;
  // Why the session can't be resumed here; null when it can.
  cannot_resume?: string | null;
  // What the agent last printed, when it ended before its log said why.
  output?: string | null;
  // Started by the gateway, not by hand.
  gateway?: boolean;
  // Who started it, when the gateway was told.
  who?: string | null;
  // The level last set while it ran (Stop agent as Watch), else its start level.
  last_level?: string | null;
  // The budget it last ran with, else its start budget.
  last_budget_usd?: number | null;
  // From the shared sessions list: running, waiting (for its app), ended,
  // left (its gateway was closed) or crashed; and why, once known.
  status?: "running" | "waiting" | "ended" | "left" | "crashed";
  status_reason?: string | null;
  // When it last wrote its record, its events or its output.
  last_active?: string | null;
  // The experiment it worked on; on_this_pc false when it isn't here.
  experiment?: { path: string; name: string | null; id: string | null; on_this_pc?: boolean } | null;
}

export interface Running extends Session {
  state: "running" | "waiting";
  level?: string;
  who?: string;
  via?: string;
  budget_usd?: number | null;
  restarts: { at: number; kind: "app" | "crash" }[];
  // The Hub running it on its own computer, for an agent the gateway didn't start.
  hub?: string;
}

// An agent the gateway didn't start, connected to the app.
interface Connected {
  name: string;
  last_heard_s: number | null;
  // What to check when the app hasn't heard from it in a while.
  quiet: string | null;
}

export interface AgentState {
  running: Running | null;
  connected: Connected | null;
  sessions: Session[];
  api_key: boolean;
  microscope: string;
  // Who holds the instrument's one agent slot, as the gateway wrote it down.
  slot?: Slot;
  // Whether the gateway's Agent Server runs: the agent works with no app.
  agent_host?: boolean;
  // An Agent Server an earlier gateway left running, kept while an agent is
  // in use: it refuses this gateway's calls (the playbook list among them).
  agent_host_leftover?: { pid: number; started: number | null } | null;
}

/** The Agent Server an earlier gateway left running: what it breaks, and
 * Restart. Kept only while an agent is in use, so Restart asks first. */
function LeftoverHost({ state }: { state: AgentState | undefined }) {
  const api = useApi();
  const client = useQueryClient();
  const [asking, setAsking] = useState(false);
  const restart = useMutation({
    mutationFn: () => api<AgentState>("/gateway/agent/server/restart", { method: "POST" }),
    onSuccess: (next) => {
      setAsking(false);
      client.setQueryData(["gateway/agent"], next);
    },
  });
  const left = state?.agent_host_leftover;
  if (!left) return null;
  const since = left.started ? fmt.when(left.started) : null;
  return (
    <div className="flex flex-col gap-1.5 text-[13px]">
      <p className="m-0 text-[var(--fibsem-semantic-warning-color)]">
        The Agent Server is left over from an earlier gateway{since ? ` (started ${since})` : ""} and refuses this
        gateway's calls, so Playbooks and Connectors can't open. It is kept while an agent is in use.
      </p>
      {asking ? (
        <div className="flex flex-wrap items-center gap-2">
          <span>Restart it now? An agent working with no app loses its connection until the new one starts.</span>
          <Button variant="primary" disabled={restart.isPending} onClick={() => restart.mutate()}>
            {restart.isPending ? "Restarting…" : "Restart"}
          </Button>
          <Button onClick={() => setAsking(false)}>Cancel</Button>
        </div>
      ) : (
        <Button className="self-start" onClick={() => setAsking(true)}>
          Restart Agent Server
        </Button>
      )}
      {restart.error && <p className="m-0 text-destructive">{(restart.error as Error).message}</p>}
    </div>
  );
}

export interface Slot {
  holder?: string;
  came_in?: "start" | "resume" | "allow" | "hub";
  since?: string;
  level?: string | null;
  state?: "running" | "waiting" | "ended";
  why?: string;
}

const CAME_IN = {
  start: "started here",
  resume: "resumed here",
  allow: "allowed",
  hub: "run from the hub",
};

/** Who holds this instrument's agent slot, while someone does. */
function Holder({ slot }: { slot?: Slot }) {
  if (!slot?.holder || slot.state === "ended") return null;
  const since = slot.since ? ` since ${fmt.clock(slot.since)}` : "";
  const how = slot.came_in ? `, ${CAME_IN[slot.came_in]}` : "";
  const level = slot.level ? `, at ${slot.level}` : "";
  return (
    <p className="m-0 text-[13px] text-muted-foreground">
      Holds this instrument: {slot.holder}
      {how}
      {since}
      {level}
    </p>
  );
}

export interface Playbook {
  name: string;
  hash?: string;
  error?: string;
  // "none" for a playbook with no instrument, which no instrument's agent runs.
  instrument?: string | null;
}

export interface Configuration {
  playbook: {
    name: string;
    path: string;
    hash: string;
    extends: string[];
    reminders: { when: string; label: string; say: string }[];
    rules: string[];
  };
  level: string | null;
  description: string | null;
  model: string | null;
  effort: string | null;
  max_budget_usd: number | null;
  max_turns: number | null;
  mode: "none" | "files" | "code";
  folder: string | null;
  skills: string[];
  system_prompt: string;
}

export const FIELD = "rounded border border-input bg-background px-2 py-1.5 text-[13px] text-foreground";
export const LEVELS = ["watch", "assist", "drive"];

export const title = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const dollars = (value: number) => (Number.isInteger(value) ? `$${value}` : `$${value.toFixed(2)}`);

export function Field({ label, wide, children }: { label: ReactNode; wide?: boolean; children: ReactNode }) {
  return (
    <label className={cn("flex flex-col gap-1 text-xs text-muted-foreground", wide && "sm:col-span-3")}>
      {label}
      {children}
    </label>
  );
}

/** Where an agent runs, on a line of its own above how it is set up, one
 * column wide. */
function OwnLine({ children }: { children: ReactNode }) {
  return <div className="grid grid-cols-1 gap-2.5 sm:col-span-3 sm:grid-cols-3">{children}</div>;
}

export function ConfigurationFacts({ name }: { name: string }) {
  const api = useApi();
  const config = useQuery({
    queryKey: ["gateway/agent/playbooks", name],
    queryFn: () => api<Configuration>(`/gateway/agent/playbooks/${encodeURIComponent(name)}`),
    staleTime: 30_000,
  });
  if (config.error) return <p className="m-0 text-[13px] text-destructive">{(config.error as Error).message}</p>;
  const c = config.data;
  if (!c) return <p className="m-0 text-[13px] text-muted-foreground">Reading the playbook…</p>;
  const rows: [string, ReactNode][] = [];
  const p = c.playbook;
  rows.push(["File", <span className="font-mono text-xs">{`${p.path} · ${p.hash}`}</span>]);
  if (p.extends.length) rows.push(["Builds on", p.extends.join(", ")]);
  rows.push(["Model", [c.model ?? "the default model", c.effort && `effort ${c.effort}`].filter(Boolean).join(", ")]);
  rows.push([
    "Budget and turns",
    [c.max_budget_usd != null && dollars(c.max_budget_usd), c.max_turns != null && `${c.max_turns} turns`]
      .filter(Boolean)
      .join(", ") || "–",
  ]);
  rows.push([
    "Files and code",
    c.mode === "none"
      ? "Off"
      : `${c.mode === "code" ? "Writes and runs code" : "Reads and writes files"} in ${c.folder}`,
  ]);
  rows.push(["Skills", c.skills.join(", ") || "–"]);
  rows.push([
    "Reminders",
    p.reminders.length === 0 ? (
      "None"
    ) : (
      <span className="flex flex-col gap-1">
        {p.reminders.map((hook, i) => (
          <span key={i}>
            <span className="text-muted-foreground">{hook.label}:</span> {hook.say}
          </span>
        ))}
      </span>
    ),
  ]);
  return <Facts className="border-t border-border pt-2.5 [&_dd]:text-left" rows={rows} />;
}

const LINK = "w-fit cursor-pointer border-0 bg-transparent p-0 text-xs text-link hover:underline";

/** The playbook's description, and the rules the agent follows every turn
 * folded to their count so the goal need not repeat them. Edit opens the
 * playbooks where the page's own server holds them. */
function Rules({ rules, about, children }: { rules: string[]; about?: string | null; children: ReactNode }) {
  const { prefix } = useReached();
  const client = useQueryClient();
  const [open, setOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  return (
    <div className="flex flex-col gap-1 text-[13px]">
      <span className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
        {about && <span className="text-muted-foreground">{about}</span>}
        {!!rules.length && (
          <button onClick={() => setOpen(!open)} className={LINK}>
            {open ? "Hide rules" : `${rules.length} rules`}
          </button>
        )}
        {children}
      </span>
      {open && (
        <ul className="m-0 flex list-disc flex-col gap-0.5 pl-5 text-muted-foreground">
          {rules.map((rule, i) => (
            <li key={i}>{rule}</li>
          ))}
        </ul>
      )}
      {open && !prefix && (
        <button onClick={() => setEditing(true)} className={LINK}>
          Edit the playbook
        </button>
      )}
      {!prefix && (
        <KnowledgeDialog
          open={editing}
          onOpenChange={(o) => {
            setEditing(o);
            // Read the rules again after an edit.
            if (!o) client.invalidateQueries({ queryKey: ["gateway/agent/playbooks"] });
          }}
          start="playbooks"
        />
      )}
    </div>
  );
}

/** What the gateway's Settings fill in for the agent; unset falls back to the
 * playbook's own. */
export interface AgentDefaults {
  playbook: string | null;
  level: string | null;
  budget_usd: number | null;
}

/** Why an agent can't start or resume yet; null when it can. */
export function notReady(state: AgentState | undefined, appRunning: boolean, appStarting?: boolean): string | null {
  if (!state?.agent_host) {
    if (appStarting) return "Waiting for the app to start…";
    if (!appRunning) return "Start the app first: the agent acts through it.";
  }
  if (!state?.api_key) return "No API key on this computer.";
  return null;
}

function Start({
  state,
  appRunning,
  appStarting,
  defaults,
  onStarted,
}: {
  state: AgentState;
  appRunning: boolean;
  appStarting?: boolean;
  defaults?: AgentDefaults;
  onStarted?: () => void;
}) {
  const api = useApi();
  const { pc, places, more, settings } = useReached();
  const [place, setPlace] = useState(places?.[0]?.key ?? "");
  const chosenPlace = places?.find((p) => p.key === place);
  const elsewhere = chosenPlace?.start;
  const client = useQueryClient();
  const playbooks = useQuery({
    queryKey: ["gateway/agent/playbooks"],
    queryFn: () => api<Playbook[]>("/gateway/agent/playbooks"),
    staleTime: 30_000,
  });
  const usable = (playbooks.data ?? []).filter((p) => !p.error && p.instrument !== "none");
  const [playbook, setPlaybook] = useState("");
  // Picked here, or else the default, the playbook's level, or Watch.
  const [picked, setPicked] = useState<string | null>(null);
  // Typed here, or else the default, or the playbook's own budget.
  const [budget, setBudget] = useState<string | null>(null);
  const [goal, setGoal] = useState("");
  const [shown, setShown] = useState(false);
  const chosen =
    playbook ||
    usable.find((p) => p.name === defaults?.playbook)?.name ||
    usable.find((p) => p.name === "fibsem-agent")?.name ||
    usable[0]?.name ||
    "";
  const config = useQuery({
    queryKey: ["gateway/agent/playbooks", chosen],
    queryFn: () => api<Configuration>(`/gateway/agent/playbooks/${encodeURIComponent(chosen)}`),
    enabled: !!chosen,
    staleTime: 30_000,
  });
  const fromPlaybook = config.data?.level ?? null;
  const level = picked ?? defaults?.level ?? fromPlaybook ?? "watch";
  const playbookBudget = config.data?.max_budget_usd ?? null;
  const savedBudget = defaults?.budget_usd != null ? String(defaults.budget_usd) : null;
  const shownBudget = budget ?? savedBudget ?? (playbookBudget != null ? String(playbookBudget) : "");
  const sentBudget = budget?.trim() || savedBudget;
  const start = useMutation({
    mutationFn: (replace: boolean) => {
      const init = {
        method: "POST",
        body: JSON.stringify({
          playbook: chosen,
          goal: goal.trim(),
          level,
          ...(sentBudget ? { budget_usd: sentBudget } : {}),
          ...(elsewhere && settings ? { settings } : {}),
          replace,
          ...(elsewhere ? chosenPlace?.sent : {}),
        }),
      };
      // Started somewhere else (on the hub computer): the gateway's own state
      // is read again, since the answer isn't one.
      return elsewhere
        ? direct<unknown>(elsewhere, init).then(() => null)
        : api<AgentState>("/gateway/agent/start", init);
    },
    onSuccess: (answer) => {
      if (answer) client.setQueryData(["gateway/agent"], answer);
      else client.invalidateQueries({ queryKey: ["gateway/agent"] });
      onStarted?.();
    },
  });
  const paired = start.error instanceof ApiError && start.error.errorType === "agent_paired";

  return (
    <>
      {state.connected && <ConnectedAgent connected={state.connected} />}
      {!state.api_key && !elsewhere && (
        <p className="m-0 text-[13px] text-[var(--fibsem-semantic-warning-color)]">
          No API key on {pc}, so the agent can't start. Run fibsem-cli key set ANTHROPIC_API_KEY on {pc}.
        </p>
      )}
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        {places && places.length > 1 && (
          <OwnLine>
            <Field label="Run on">
              <select value={place} onChange={(event) => setPlace(event.target.value)} className={FIELD}>
                {places.map((p) => (
                  <option key={p.key} value={p.key}>
                    {p.label}
                  </option>
                ))}
              </select>
            </Field>
          </OwnLine>
        )}
        <Field label="Playbook">
          <select
            value={chosen}
            onChange={(event) => {
              setPlaybook(event.target.value);
              setPicked(null);
              setBudget(null);
            }}
            className={FIELD}
          >
            {usable.map((p) => (
              <option key={p.name} value={p.name}>
                {p.name}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Level">
          <select value={level} onChange={(event) => setPicked(event.target.value)} className={FIELD}>
            {LEVELS.map((l) => (
              <option key={l} value={l}>
                {title(l)}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Budget ($)">
          <input
            value={shownBudget}
            onChange={(event) => setBudget(event.target.value)}
            // Left empty, it goes back to the playbook's budget.
            onBlur={() => !budget?.trim() && setBudget(null)}
            inputMode="decimal"
            placeholder="No limit"
            className={FIELD}
          />
        </Field>
        <Field label="Goal" wide>
          <textarea
            value={goal}
            onChange={(event) => setGoal(event.target.value)}
            placeholder="What is new this session; the playbook's rules below hold unless you say otherwise"
            rows={5}
            className={cn(FIELD, "min-h-24 resize-y leading-snug")}
          />
        </Field>
      </div>
      {elsewhere && more}
      {playbooks.error && <p className="m-0 text-[13px] text-destructive">{(playbooks.error as Error).message}</p>}
      {chosen && (
        <div className="flex flex-col gap-2.5">
          <Rules rules={config.data?.playbook.rules ?? []} about={config.data?.description}>
            <button onClick={() => setShown(!shown)} className={LINK}>
              {shown ? "Hide configuration" : "Show configuration"}
            </button>
          </Rules>
          {shown && <ConfigurationFacts name={chosen} />}
        </div>
      )}
      {paired ? (
        <>
          <p className="m-0 text-[13px] text-[var(--fibsem-semantic-warning-color)]">
            {(start.error as Error).message}
          </p>
          <div className="flex flex-wrap items-center justify-end gap-2.5">
            <Button onClick={() => start.reset()}>Cancel</Button>
            <Button variant="primary" disabled={start.isPending} onClick={() => start.mutate(true)}>
              Disconnect and start
            </Button>
          </div>
        </>
      ) : (
        <>
          {start.error && <p className="m-0 text-[13px] text-destructive">{(start.error as Error).message}</p>}
          <div className="flex flex-wrap items-center justify-end gap-2.5">
            {(appStarting || !appRunning) && state.agent_host ? (
              <span className="text-xs text-muted-foreground">
                With no app, the agent can talk, plan and review; it reaches the microscope once the app runs.
              </span>
            ) : appStarting || !appRunning ? (
              <span className="text-xs text-muted-foreground">
                The agent waits for the app, and starts once it answers.
              </span>
            ) : elsewhere ? (
              <span className="text-xs text-muted-foreground">Uses ANTHROPIC_API_KEY on this hub computer.</span>
            ) : !state.api_key ? null : (
              <span className="text-xs text-muted-foreground">Uses ANTHROPIC_API_KEY on {pc}.</span>
            )}
            <Button
              variant="primary"
              disabled={start.isPending || (!state.api_key && !elsewhere) || !chosen}
              onClick={() => start.mutate(false)}
            >
              {start.isPending ? (
                <span className="flex items-center gap-1.5">
                  <Loader size={13} className="animate-spin" />
                  Starting…
                </span>
              ) : (
                "Start the agent"
              )}
            </Button>
          </div>
        </>
      )}
    </>
  );
}

/** The running agent in one row (its goal, what it runs with, Open and End),
 * with the app's Agent page for the rest:
 * what it is doing, and its questions, live there. */
function Run({
  running,
  noApp,
  open,
  ask,
}: {
  running: Running;
  noApp?: boolean;
  open?: string;
  /** Opens with End's confirmation showing. */
  ask?: boolean;
}) {
  const api = useApi();
  const { prefix } = useReached();
  const client = useQueryClient();
  // The app's own Agent page, signed in as the operator; absent while it is away.
  const page = useQuery({
    queryKey: ["gateway/app/agent-page"],
    queryFn: () => api<{ url: string }>("/gateway/app/agent-page"),
    // Only where the page is the gateway's own: through the hub there is none.
    enabled: running.state === "running" && !prefix,
    retry: false,
  });
  const [confirm, setConfirm] = useState(!!ask);
  const end = useMutation({
    mutationFn: () => api<AgentState>("/gateway/agent/end", { method: "POST", body: "{}" }),
    onSuccess: (answer) => {
      setConfirm(false);
      client.setQueryData(["gateway/agent"], answer);
      client.invalidateQueries({ queryKey: ["gateway"] });
    },
  });
  const spent = running.spent_usd != null ? dollars(running.spent_usd) : "$0";
  const about = [
    running.hub && `from ${running.hub}`,
    running.playbook ?? "no playbook",
    running.level && title(running.level),
    running.budget_usd != null ? `${spent} of ${dollars(running.budget_usd)}` : spent,
    `${running.resumed ? "resumed" : "since"} ${fmt.clock(running.started)}`,
  ].filter(Boolean);
  const lastRestart = running.restarts[running.restarts.length - 1];
  return (
    <>
      <div className="flex flex-wrap items-start gap-x-3 gap-y-2 text-[13px]">
        <span
          aria-hidden
          className={cn(
            "mt-1.5 size-2 shrink-0 rounded-full",
            running.state === "waiting" ? "bg-[var(--fibsem-semantic-warning-color)]" : "bg-[var(--fibsem-ok-color)]",
          )}
        />
        <div className="min-w-0 flex-1">
          {running.goal ? (
            <Prose text={running.goal} fold className="text-foreground" />
          ) : (
            <p className="m-0 text-foreground">No goal given</p>
          )}
          <p className="m-0 mt-1 text-muted-foreground">{about.join(" · ")}</p>
        </div>
        <span className="flex gap-2.5">
          {open && <Button onClick={() => location.assign(open)}>Open</Button>}
          {page.data && (
            <Button onClick={() => window.open(page.data.url, "_blank", "noopener")}>Open the Agent page</Button>
          )}
          <Button variant="danger" disabled={end.isPending} onClick={() => setConfirm(true)}>
            {end.isPending ? "Ending…" : "End"}
          </Button>
        </span>
      </div>
      {running.state === "waiting" && (
        <p className="m-0 text-[13px] text-[var(--fibsem-semantic-warning-color)]">
          Waiting for the app: it carries on
          {running.level ? ` at ${title(running.level)}` : ""} once the app answers.
        </p>
      )}
      {running.state === "running" && noApp && (
        <p className="m-0 text-[13px] text-muted-foreground">
          No app running: the agent can talk, plan and review, and reaches the microscope once the app runs.
        </p>
      )}
      {lastRestart && (
        <p className="m-0 text-[13px] text-[var(--fibsem-semantic-warning-color)]">
          Restarted {running.restarts.length === 1 ? "once" : `${running.restarts.length} times`}, the last{" "}
          {lastRestart.kind === "app" ? "after an app restart" : "after a crash"} at {fmt.clock(lastRestart.at)}.
        </p>
      )}
      {end.error && <p className="m-0 text-[13px] text-destructive">{(end.error as Error).message}</p>}
      <Dialog
        open={confirm}
        onOpenChange={(open) => {
          setConfirm(open);
          if (!open) end.reset();
        }}
      >
        <DialogContent title="End the agent?" className="w-[min(460px,calc(100vw-32px))]">
          <div className="flex flex-col gap-2 px-4 py-3.5 text-[13px]">
            <p className="m-0">The agent stops now. The app keeps running, and the session stays in History.</p>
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
    </>
  );
}

/** An agent connected to the app from elsewhere, and when it was last heard. */
function ConnectedAgent({ connected }: { connected: Connected }) {
  const seconds = connected.last_heard_s;
  const heard =
    seconds == null
      ? ""
      : seconds < 60
        ? ` · last heard ${Math.round(seconds)} s ago`
        : ` · last heard ${Math.floor(seconds / 60)} min ago`;
  return (
    <div className="flex flex-col gap-1">
      <p className="m-0 text-[13px]">
        {connected.name} is connected{heard}
      </p>
      {connected.quiet && (
        <p className="m-0 text-[13px] text-[var(--fibsem-semantic-warning-color)]">{connected.quiet}</p>
      )}
    </div>
  );
}

/** The last session, and Resume when it can carry on. */
export function LastSession({
  session,
  ready,
  ask,
  path,
  where,
  onResume,
}: {
  session: Session;
  ready: string | null;
  /** Opens with its resume form showing. */
  ask?: boolean;
  /** Where it is resumed, when not at the gateway (`ResumeForm`). */
  path?: string;
  /** Where it ran, in a few words, when that is not this computer. */
  where?: string;
  /** Resume takes over the card that holds this line, in place of a form under it. */
  onResume?: () => void;
}) {
  const [open, setOpen] = useState(!!ask && !onResume);
  const canResume = !!session.session_id && !session.cannot_resume;
  return (
    <div className="flex flex-col gap-1 border-t border-border pt-2.5 text-[13px] text-muted-foreground">
      <span>
        Last session{where && ` ${where}`} {fmt.when(session.started)}: {session.playbook ?? "no playbook"},{" "}
        {session.ended}
        {session.spent_usd != null && `, ${dollars(session.spent_usd)}`}
        {canResume && !open && (
          <>
            {" · "}
            <button
              onClick={() => (onResume ? onResume() : setOpen(true))}
              className="cursor-pointer border-0 bg-transparent p-0 text-[13px] text-link hover:underline"
            >
              Resume
            </button>
          </>
        )}
      </span>
      {open && <ResumeForm session={session} ready={ready} onDone={() => setOpen(false)} path={path} />}
    </div>
  );
}

/** This computer's agent: start one with a playbook, or the one running and its End. */
export function AgentCard({
  appRunning,
  appStarting,
  defaults,
  rows,
  open,
  ask,
  lastFrom,
}: {
  appRunning: boolean;
  appStarting?: boolean;
  defaults?: AgentDefaults;
  /** A running agent as its Agent row alone, for a card that holds it. */
  rows?: boolean;
  /** Where Open goes: its Agent page, read through the Hub. */
  open?: string;
  /** What it opens asking: End's confirmation, or the resume form. */
  ask?: "end" | "resume";
  /** The last session to offer in place of this computer's own. */
  lastFrom?: LastFrom;
}) {
  const api = useApi();
  const reached = useReached();
  const agent = useQuery({
    queryKey: ["gateway/agent"],
    queryFn: () => api<AgentState>("/gateway/agent"),
    refetchInterval: 2000,
  });
  const state = agent.data;
  const last = state?.sessions.find((s) => s.ended != null);
  const waiting = state?.running?.state === "waiting";
  const [resuming, setResuming] = useState(ask === "resume");
  if (state?.running) {
    // Its row says who holds the instrument and since when.
    const row = (
      <div className="flex flex-col gap-2 py-2.5">
        <LeftoverHost state={state} />
        {agent.error && <p className="m-0 text-[13px] text-destructive">{(agent.error as Error).message}</p>}
        <Run running={state.running} noApp={!appRunning || appStarting} open={open} ask={ask === "end"} />
      </div>
    );
    if (rows) return <PartRow label="Agent">{row}</PartRow>;
    // While one runs, a card like the app's: its title, then one row.
    return (
      <Card className="flex flex-col gap-0 py-0">
        <div className="flex min-h-12 items-center border-b border-border py-2">
          <CardTitle>{waiting ? "Agent, waiting for the app" : "Agent"}</CardTitle>
        </div>
        {row}
      </Card>
    );
  }
  const from: LastFrom | undefined = lastFrom ?? (last ? { session: last } : undefined);
  const ready = state ? notReady(state, appRunning, appStarting) : null;
  const canResume = !!from?.session.session_id && !from.session.cannot_resume;
  if (state && from && canResume && resuming) {
    const form = (
      <ResumeForm
        session={from.session}
        ready={ready}
        onDone={() => setResuming(false)}
        path={from.path}
        runsOn={from.runsOn ?? title(reached.pc)}
      />
    );
    return (
      <Card className="flex flex-col gap-3">
        <div className="flex items-center gap-2">
          <span aria-hidden className={cn("size-2 rounded-full", "bg-[var(--fibsem-pending-color)]")} />
          <CardTitle>Resume the last session</CardTitle>
        </div>
        <Holder slot={state.slot} />
        {from.reached ? <ReachedProvider value={{ ...reached, ...from.reached }}>{form}</ReachedProvider> : form}
      </Card>
    );
  }
  return (
    <Card className="flex flex-col gap-3">
      <div className="flex items-center gap-2">
        <span aria-hidden className={cn("size-2 rounded-full", "bg-[var(--fibsem-pending-color)]")} />
        <CardTitle>No agent is running</CardTitle>
      </div>
      <Holder slot={state?.slot} />
      <LeftoverHost state={state} />
      {agent.error && <p className="m-0 text-[13px] text-destructive">{(agent.error as Error).message}</p>}
      {state && (
        <>
          <Start state={state} appRunning={appRunning} appStarting={appStarting} defaults={defaults} />
          {from && (
            <LastSession session={from.session} ready={ready} where={from.where} onResume={() => setResuming(true)} />
          )}
        </>
      )}
    </Card>
  );
}

/** A last session from somewhere other than this computer's gateway. */
export interface LastFrom {
  session: Session;
  /** Where it ran, in a few words (`LastSession`). */
  where?: string;
  /** What Run on shows while it is resumed. */
  runsOn?: string;
  /** Where it is resumed (`ResumeForm`), under `reached`'s prefix. */
  path?: string;
  reached?: Partial<Reached>;
}

/** The start form by itself, for a page that picks the instrument first
 * (the Hub's New agent): the same form the card shows, once the instrument's
 * gateway has said no agent holds it. */
export function StartForm({ appRunning, onStarted }: { appRunning: boolean; onStarted?: () => void }) {
  const api = useApi();
  const agent = useQuery({
    queryKey: ["gateway/agent"],
    queryFn: () => api<AgentState>("/gateway/agent"),
    refetchInterval: 2000,
  });
  if (agent.error) return <p className="m-0 text-[13px] text-destructive">{(agent.error as Error).message}</p>;
  if (!agent.data) return <Reading />;
  if (agent.data.running)
    return (
      <>
        <p className="m-0 text-[13px] text-[var(--fibsem-semantic-warning-color)]">
          This instrument already has an agent. End it first.
        </p>
        <Holder slot={agent.data.slot} />
      </>
    );
  return <Start state={agent.data} appRunning={appRunning} onStarted={onStarted} />;
}

/** Level and Budget for carrying an ended session on, then Resume. */
export function ResumeForm({
  session,
  ready,
  onDone,
  path = "/gateway/agent/resume",
  noLevel,
  runsOn,
}: {
  session: Session;
  ready: string | null;
  onDone: () => void;
  /** For a session with no instrument: no level is set for it. */
  noLevel?: boolean;
  /** Where the resume is asked: the gateway's own, or on the Hub's page the
   * Hub's route for a session that ran on the hub computer. */
  path?: string;
  /** Shown as the start form is, the parts that carry on read only: where
   * it runs, its playbook and its goal. */
  runsOn?: string;
}) {
  const api = useApi();
  const client = useQueryClient();
  const [level, setLevel] = useState(session.last_level ?? "watch");
  // Typed here, or else the session's last budget, or the playbook's own.
  const [budget, setBudget] = useState<string | null>(
    session.last_budget_usd != null ? String(session.last_budget_usd) : null,
  );
  const config = useQuery({
    queryKey: ["gateway/agent/playbooks", session.playbook],
    queryFn: () => api<Configuration>(`/gateway/agent/playbooks/${encodeURIComponent(session.playbook ?? "")}`),
    enabled: !!session.playbook && !noLevel,
    staleTime: 30_000,
  });
  const playbookBudget = config.data?.max_budget_usd ?? null;
  const shownBudget = budget ?? (playbookBudget != null ? String(playbookBudget) : "");
  const resume = useMutation({
    mutationFn: (replace: boolean) =>
      api<AgentState>(path, {
        method: "POST",
        body: JSON.stringify({
          session_id: session.session_id,
          ...(noLevel ? {} : { level }),
          ...(budget?.trim() ? { budget_usd: budget.trim() } : {}),
          replace,
        }),
      }),
    onSuccess: (answer) => {
      if (path === "/gateway/agent/resume") client.setQueryData(["gateway/agent"], answer);
      client.invalidateQueries({ queryKey: ["hub/sessions"] });
      client.invalidateQueries({ queryKey: ["hub/free-agents"] });
      onDone();
    },
  });
  const paired = resume.error instanceof ApiError && resume.error.errorType === "agent_paired";
  return (
    <div className="flex flex-col gap-2.5 pt-2 sm:col-span-3">
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        {runsOn && (
          <>
            <OwnLine>
              <Field label="Run on">
                <span className={cn(FIELD, "text-muted-foreground")}>{runsOn}</span>
              </Field>
            </OwnLine>
            <Field label="Playbook">
              <span className={cn(FIELD, "text-muted-foreground")}>{session.playbook ?? "None"}</span>
            </Field>
          </>
        )}
        {!noLevel && (
          <Field label="Level">
            <select value={level} onChange={(event) => setLevel(event.target.value)} className={FIELD}>
              {LEVELS.map((l) => (
                <option key={l} value={l}>
                  {title(l)}
                </option>
              ))}
            </select>
          </Field>
        )}
        <Field label="Budget ($)">
          <input
            value={shownBudget}
            onChange={(event) => setBudget(event.target.value)}
            // Left empty, it goes back to the playbook's budget.
            onBlur={() => !budget?.trim() && setBudget(null)}
            inputMode="decimal"
            placeholder={noLevel ? "The playbook's" : "No limit"}
            className={FIELD}
          />
        </Field>
      </div>
      {runsOn ? (
        <Field label="Goal" wide>
          <div className={cn(FIELD, "max-h-64 overflow-y-auto text-muted-foreground")}>
            {session.goal ? <Prose text={session.goal} /> : "None given"}
          </div>
        </Field>
      ) : (
        <p className="m-0 text-xs text-muted-foreground">Carries on with the same playbook, goal and folder it had.</p>
      )}
      {resume.error && (
        <p
          className={cn("m-0 text-[13px]", paired ? "text-[var(--fibsem-semantic-warning-color)]" : "text-destructive")}
        >
          {(resume.error as Error).message}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-end gap-2.5">
        {ready && <span className="text-xs text-muted-foreground">{ready}</span>}
        <Button onClick={onDone}>Cancel</Button>
        <Button variant="primary" disabled={resume.isPending || !!ready} onClick={() => resume.mutate(paired)}>
          {paired ? "Disconnect and resume" : resume.isPending ? "Resuming…" : "Resume"}
        </Button>
      </div>
    </div>
  );
}
