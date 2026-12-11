import { useQuery } from "@tanstack/react-query";
import { Loader } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { AgentState, WorkflowStatus } from "@/lib/types";

// While something runs, its progress is read this often, as the top line reads it.
const RUNNING_EVERY_MS = 2000;

/** 75 s as "1:15", an hour and more as "1:02:05". */
export function elapsed(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const two = (n: number) => String(n).padStart(2, "0");
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

/** What runs on the microscope now: the run's task on its lamella, or a mill
 * of the agent's own, with its progress line and when it started; the
 * workflow's status read often while anything runs. */
export function useWorkNow() {
  const status = useQuery({
    queryKey: ["app/workflow/status"],
    queryFn: () => api<WorkflowStatus>("/app/workflow/status"),
    refetchInterval: (query) =>
      query.state.data?.workflow.running || query.state.data?.progress ? RUNNING_EVERY_MS : false,
  });
  const workflow = status.data?.workflow;
  const progress = status.data?.progress && !status.data.progress.outcome ? status.data.progress : null;
  const task = workflow?.running
    ? [workflow.current_task ?? "A task", workflow.current_item].filter(Boolean).join(" on ")
    : null;
  const running = !!(task || progress);
  // A task counts from when it started, as the status says; the agent's own
  // mill has no start time, so it counts from when this page first saw it.
  const key = task ?? progress?.label ?? null;
  const since = useRef<{ key: string | null; at: number }>({ key: null, at: 0 });
  if (since.current.key !== key) since.current = { key, at: Date.now() };
  const started = task && workflow?.task_started ? Date.parse(workflow.task_started) : NaN;
  const from = Number.isNaN(started) ? since.current.at : started;
  return { workflow, progress, task, running, from };
}

/** Now, by the second while *on*. */
export function useTicking(on: boolean): number {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!on) return;
    const tick = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(tick);
  }, [on]);
  return now;
}

/** The progress line's fraction as a bar; nothing without one. */
export function ProgressBar({ fraction, thick }: { fraction?: number | null; thick?: boolean }) {
  if (fraction == null) return null;
  return (
    <div className={thick ? "h-1.5 rounded-sm bg-accent" : "h-[2px] rounded-sm bg-accent"}>
      <div
        className="h-full rounded-sm bg-[var(--fibsem-primary-color)] transition-[width] duration-1000"
        style={{ width: `${Math.min(100, 100 * fraction)}%` }}
      />
    </div>
  );
}

/** Above the message box: what runs on the microscope, live. A run's task or
 * the agent's mill turns with a spinner, its bar fills and its time counts, and
 * while the agent is heard it says the agent watches. Nothing running, the
 * agent's now line, as before. */
export function LiveLine({ agent, heard, hide }: { agent: AgentState; heard: boolean; hide: boolean }) {
  const { progress, task, running, from } = useWorkNow();
  const now = useTicking(running);
  const text = [task ?? progress?.label ?? (progress ? null : agent.now), progress?.step, progress?.numbers]
    .filter(Boolean)
    .join(" · ");
  if (!running)
    return (agent.session || agent.now) && !hide ? (
      <div className="min-h-5 text-[13px] text-muted-foreground">{agent.now}</div>
    ) : null;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex min-h-5 items-center gap-1.5 text-[13px] text-muted-foreground">
        <Loader size={13} className="shrink-0 animate-spin" aria-hidden />
        {/* Only the words are live: the clock beside them would be read out every second. */}
        <span className="min-w-0 truncate" title={text} aria-live="polite">
          {text}
        </span>
        <span className="ml-auto shrink-0 tabular-nums" title="How long it has run">
          {elapsed((now - from) / 1000)}
        </span>
        {heard && (
          <span className="shrink-0" title="The agent waits on the microscope's events and wakes on the next one">
            · Agent watching
          </span>
        )}
      </div>
      <ProgressBar fraction={progress?.fraction} />
    </div>
  );
}
