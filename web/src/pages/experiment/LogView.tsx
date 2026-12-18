import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Tabs } from "@/components/ui/tabs";
import { ErrorLine, Reading } from "@/components/ui/status";
import { api } from "@/lib/api";
import type { LogRead, LogRecord } from "@/lib/types";
import { cn } from "@/lib/utils";

/** The experiment's own log, as served to it. A rolled-over or copied file is
 * read as text. */
export const isSessionLog = (path: string) => path === "logfile.jsonl";

const PAGE = 500;
type Level = "all" | "problems";
const LEVELS = [
  ["all", "All"],
  ["problems", "Warnings and errors"],
] as const;

const keyOf = (r: LogRecord) => `${r.time}\u0000${r.text ?? ""}`;

/** A record's text is `logger — func:line — message`, then any traceback. */
function partsOf(r: LogRecord) {
  const [first = "", ...rest] = (r.text ?? "").split("\n");
  const fields = first.split(" — ");
  const message = fields.length > 2 ? fields.slice(2).join(" — ") : first;
  return {
    logger: fields.length > 2 ? fields[0] : "",
    where: fields.length > 2 ? fields[1] : "",
    message,
    trace: rest,
  };
}

function query(level: Level, until?: string | null) {
  const params = new URLSearchParams({ lines: String(PAGE) });
  if (level === "problems") params.set("level", "WARNING");
  if (until) params.set("until", until);
  return api<LogRead>(`/app/log?${params}`);
}

/** The session's log as lines: time and message, warnings and errors in colour,
 * a traceback folded under its line, and who caused a line when it is clicked. */
export function LogView() {
  const [level, setLevel] = useState<Level>("all");
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <Tabs items={LEVELS} value={level} onChange={setLevel} label="Log lines" />
      <Lines key={level} level={level} />
    </div>
  );
}

function Lines({ level }: { level: Level }) {
  const latest = useQuery({ queryKey: ["app/log", level], queryFn: () => query(level) });
  // Pages read on request, oldest first, before the latest.
  const [older, setOlder] = useState<LogRead[]>([]);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState<unknown>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [open, setOpen] = useState<Set<string>>(new Set());

  if (latest.isLoading) return <Reading />;
  if (latest.error) return <ErrorLine error={latest.error} />;
  const pages = [...older, ...(latest.data ? [latest.data] : [])];
  const seen = new Set<string>();
  const records = pages
    .flatMap((p) => p.records)
    .filter((r) => {
      const key = keyOf(r);
      if (seen.has(key)) return false; // the first record of a page may repeat
      seen.add(key);
      return true;
    });
  const until = pages[0]?.older_until;

  const earlier = async () => {
    setLoading(true);
    setFailed(null);
    try {
      const page = await query(level, until);
      setOlder((o) => [page, ...o]);
    } catch (e) {
      setFailed(e);
    } finally {
      setLoading(false);
    }
  };
  const toggle = (key: string) =>
    setOpen((o) => {
      const next = new Set(o);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });

  return (
    <div className="max-h-[60vh] overflow-auto rounded bg-background py-1.5 font-mono text-[12px]">
      {until && (
        <button
          type="button"
          className="cursor-pointer border-0 bg-transparent px-3 py-1 font-sans text-[12px] text-link"
          disabled={loading}
          onClick={earlier}
        >
          {loading ? "Reading…" : "Earlier lines"}
        </button>
      )}
      {failed != null && <ErrorLine error={failed} className="px-3" />}
      {!records.length && (
        <div className="px-3 py-1 font-sans text-muted-foreground">
          {level === "all" ? "Nothing logged yet." : "No warnings or errors."}
        </div>
      )}
      {records.map((r) => {
        const key = keyOf(r);
        const { logger, where, message, trace } = partsOf(r);
        const who = [
          r.agent && `agent ${r.agent}`,
          r.actor && !r.agent && r.actor,
          r.call_id && `call ${r.call_id}`,
          r.item && `item ${r.item}`,
          r.task && `task ${r.task}`,
          logger && `${logger} ${where}`,
        ].filter(Boolean);
        return (
          <div
            key={key}
            className={cn("grid grid-cols-[92px_minmax(0,1fr)] gap-x-2.5 px-3 py-px", picked === key && "bg-accent")}
          >
            <span className="text-muted-foreground" title={r.time}>
              {r.time.slice(11, 23)}
            </span>
            <button
              type="button"
              className={cn(
                "cursor-pointer border-0 bg-transparent p-0 text-left font-mono break-words",
                r.level === "WARNING" && "text-[var(--fibsem-warn-color)]",
                (r.level === "ERROR" || r.level === "CRITICAL") && "text-destructive",
              )}
              onClick={() => setPicked(picked === key ? null : key)}
            >
              {message}
            </button>
            {trace.length > 0 && (
              <div className="col-start-2">
                <button
                  type="button"
                  className="cursor-pointer border-0 bg-transparent p-0 font-mono text-muted-foreground"
                  onClick={() => toggle(key)}
                >
                  {open.has(key) ? "▾" : "▸"} Traceback ({trace.length} lines)
                </button>
                {open.has(key) && (
                  <pre className="m-0 overflow-x-auto py-0.5 text-muted-foreground">{trace.join("\n")}</pre>
                )}
              </div>
            )}
            {picked === key && who.length > 0 && (
              <div className="col-start-2 py-0.5 text-[11.5px] text-muted-foreground">{who.join(" · ")}</div>
            )}
          </div>
        );
      })}
    </div>
  );
}
