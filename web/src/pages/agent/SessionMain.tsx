import { useQuery } from "@tanstack/react-query";
import { Check, Circle } from "lucide-react";
import type { ReactNode } from "react";
import { api } from "@/lib/api";
import { clock, duration } from "@/lib/format";
import type { AgentPlan, AgentState, Connection, ReportedSession } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ProgressBar, useTicking, useWorkNow } from "./Now";
import { up } from "./PlaybookView";
import { TASK_TAG } from "./SidePanel";

type Tone = "running" | "waiting" | "stopped" | "ended" | "idle";

const DOT: Record<Tone, string> = {
  running: "bg-primary",
  waiting: "bg-[var(--fibsem-warn-color)]",
  stopped: "bg-destructive",
  ended: "bg-muted-foreground",
  idle: "bg-muted-foreground",
};

const WARN = "text-[var(--fibsem-warn-color)]";

function Dot({ ok }: { ok: boolean }) {
  return (
    <span
      className={cn(
        "inline-block size-[7px] shrink-0 rounded-full",
        ok ? "bg-[var(--fibsem-ok-color)]" : "bg-[var(--fibsem-warn-color)]",
      )}
      aria-hidden
    />
  );
}

/** The microscope, the agent's level and playbook, and its servers: one quiet
 * row under the plan. What is down also goes in *problems*, for the status line. */
function useSetup(agent: AgentState, session?: ReportedSession | null) {
  const connection = useQuery({
    queryKey: ["/microscope/connection"],
    queryFn: () => api<Connection>("/microscope/connection"),
    retry: false,
  });
  const c = connection.data;
  const name = c?.configuration?.name || c?.configuration?.model || c?.configuration?.instrument || "Microscope";
  const servers = session?.servers ?? [];
  const down = servers.filter((s) => !up(s));
  const problems = [
    c && !c.connected ? "microscope not connected" : null,
    ...down.map((s) => `${s.name} server down`),
  ].filter((p): p is string => !!p);
  const level = agent.level ? agent.level[0].toUpperCase() + agent.level.slice(1) : null;
  const row = (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-1 border-t border-border pt-3 text-[13px]">
      {c && (
        <span className="flex items-center gap-2" title={c.error ?? undefined}>
          <span className="text-muted-foreground">Microscope</span>
          <Dot ok={c.connected} />
          <span className={cn(!c.connected && WARN)}>{c.connected ? name : `${name} not connected`}</span>
        </span>
      )}
      {level && (
        <span className="flex items-center gap-2">
          <span className="text-muted-foreground">Agent</span>
          <span>
            {level}
            {session?.playbook?.name && <span className="text-muted-foreground"> · {session.playbook.name}</span>}
          </span>
        </span>
      )}
      {servers.length > 0 && (
        <span className="flex items-center gap-2" title={servers.map((s) => `${s.name}: ${s.status}`).join("\n")}>
          <span className="text-muted-foreground">Servers</span>
          <Dot ok={!down.length} />
          <span className={cn(down.length > 0 && WARN)}>
            {down.length
              ? `${servers.length - down.length} of ${servers.length} · ${down.map((s) => s.name).join(", ")} down`
              : `${servers.length} connected`}
          </span>
        </span>
      )}
    </div>
  );
  return { row: c || level || servers.length ? row : null, problems };
}

/** The soonest of the plan's deadlines still to come, else the last one passed. */
function deadline(session?: ReportedSession): string | null {
  const times = (session?.deadlines ?? []).map((d) => d.by).sort();
  const next = times.find((by) => Date.parse(by) > Date.now()) ?? times[times.length - 1];
  return next ? `by ${clock(next, true)}` : null;
}

/** The plan's boxes, one line each: done, the one it is on, or still to do,
 * with the record's count for a box that names a task. */
function PlanList({ plan, onOpen }: { plan: AgentPlan; onOpen: () => void }) {
  const current = plan.steps.find((s) => !s.done);
  return (
    <div className="flex flex-col">
      <button
        className="mb-1.5 flex cursor-pointer items-baseline border-0 bg-transparent p-0 text-left text-[12px] text-muted-foreground hover:text-foreground"
        onClick={onOpen}
        title="Open plan.md"
      >
        Plan
      </button>
      <ul className="m-0 flex list-none flex-col p-0">
        {plan.steps.map((step, i) => {
          const p = step.progress;
          const count = p && p.done + p.left > 0 ? `${p.done} of ${p.done + p.left}` : null;
          const on = step === current;
          return (
            <li key={i} className="flex items-baseline gap-3 py-2 text-[14px]">
              <span className="flex w-3.5 shrink-0 justify-center text-muted-foreground">
                {step.done ? (
                  <Check size={12} />
                ) : (
                  <Circle size={9} className={cn(on && "text-primary")} fill={on ? "currentColor" : "none"} />
                )}
              </span>
              <span
                className={cn("min-w-0 flex-1 break-words", step.done ? "text-muted-foreground" : on && "font-medium")}
              >
                {step.text.replace(TASK_TAG, "")}
              </span>
              {count && <span className="shrink-0 text-[12.5px] text-muted-foreground">{count}</span>}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

/** The Session main view: what runs now and the plan, nothing else. What runs
 * now is the question the agent waits on, else the run's task on its lamella
 * or a mill with its progress, else why the run stopped, else what the agent
 * says it does. *asking* is the page's own card for the question; *runs* its
 * line of the subagents that run. */
export function SessionMain({
  agent,
  session,
  plan,
  asking,
  runs,
  switcher,
  onOpenPlan,
}: {
  agent: AgentState;
  session?: ReportedSession | null;
  plan?: AgentPlan | null;
  asking: ReactNode;
  runs: ReactNode;
  switcher: ReactNode;
  onOpenPlan: () => void;
}) {
  const { workflow, progress, task, running } = useWorkNow();
  const setup = useSetup(agent, session);
  const ended = !!session?.ended;
  const now = useTicking(!ended && !!session?.started);
  const last = workflow?.last_run;
  const stopped = !running && !!last && last.ended !== "completed";
  const tone: Tone = asking
    ? "waiting"
    : running
      ? "running"
      : stopped
        ? "stopped"
        : ended
          ? "ended"
          : agent.session
            ? "running"
            : "idle";
  const started = session?.started ? Date.parse(session.started) : NaN;
  const status = [
    {
      running: "Running",
      waiting: "Waiting on you",
      stopped: "Run stopped",
      ended: "Session ended",
      idle: "No session",
    }[tone],
    tone === "stopped" && workflow?.failed?.at ? clock(workflow.failed.at, true) : null,
    !ended && !Number.isNaN(started) ? duration((now - started) / 1000) : null,
    ended ? null : deadline(session ?? undefined),
  ]
    .filter(Boolean)
    .join(" · ");
  const failed = workflow?.failed;
  const big =
    tone === "running"
      ? (task ?? progress?.label ?? agent.now ?? "Working")
      : tone === "stopped"
        ? failed
          ? `${failed.what}: ${failed.message}`
          : last?.why || "The run stopped"
        : tone === "ended"
          ? "The agent has finished"
          : tone === "idle"
            ? "No agent is running"
            : null;
  return (
    <div className="flex h-full min-w-0 flex-1 flex-col text-[13px] leading-[1.45]">
      <div className="flex min-h-[30px] items-center justify-end gap-2 px-4 pt-2.5 md:px-5">{switcher}</div>
      <div className="min-h-0 flex-1 overflow-auto">
        <div className="mx-auto flex min-h-full max-w-[720px] flex-col gap-10 px-6 pt-10 pb-6">
          <section className="flex flex-col gap-2" aria-live="polite">
            <div className="flex items-center gap-2 text-[12.5px] text-muted-foreground">
              <span className={cn("block size-2 shrink-0 rounded-full", DOT[tone])} aria-hidden />
              {status}
              {setup.problems.length > 0 && <span className={WARN}>· {setup.problems.join(" · ")}</span>}
            </div>
            {big && <div className="text-[22px] leading-tight font-semibold text-foreground">{big}</div>}
            {tone === "waiting" && asking}
            {tone === "running" && progress && (
              <div className="mt-1 flex flex-col gap-1.5">
                <ProgressBar fraction={progress.fraction} thick />
                <div className="flex gap-3 text-[12.5px] text-muted-foreground">
                  <span className="min-w-0 truncate">{progress.step}</span>
                  <span className="ml-auto shrink-0">{progress.numbers}</span>
                </div>
              </div>
            )}
            {tone === "stopped" && agent.now && <div className="text-muted-foreground">{agent.now}</div>}
            {!ended && runs && <div className="mt-2">{runs}</div>}
          </section>
          {plan?.steps.length ? <PlanList plan={plan} onOpen={onOpenPlan} /> : null}
          {/* At the foot of the page, however short the plan. */}
          {setup.row && <div className="mt-auto">{setup.row}</div>}
        </div>
      </div>
    </div>
  );
}
