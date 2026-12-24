import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { DeviceServerState } from "@/pages/Gateway";
import { title } from "@/pages/gateway/DeviceServerRow";
import { keyOf, needsPair } from "@/pages/gateway/RemotePair";

/** How long a device computer may take to answer once started. */
const WAIT_S = 60;

const named = (s: DeviceServerState) => title(s).what;

/** Why a down Device Server can't be started from here, or null if it can. */
function cantStart(s: DeviceServerState): string | null {
  if (needsPair(s)) return "it isn't paired: pair it, or start it at the device computer";
  if (!s.tunnel || !s.starts) return "start its Device Server at the device computer";
  return null;
}

interface Run {
  body: unknown;
  keys: string[];
  failed: Record<string, string>;
  since: number;
}

/** Start with the app: the device computers the configuration names that
 * aren't running are started first, each shown as it comes up, and the app
 * starts once they all answer. If one doesn't, the operator picks Start
 * anyway or Cancel. */
export function useStartDevices(servers: DeviceServerState[], start: (body: unknown) => void) {
  const client = useQueryClient();
  const [also, setAlso] = useState(true);
  const [run, setRun] = useState<Run | null>(null);
  const [now, setNow] = useState(() => Date.now() / 1000);
  const starts = useRef(start);
  starts.current = start;
  const down = servers.filter((s) => s.kind === "remote" && s.status !== "running");
  const waiting = run
    ? run.keys.filter((k) => !run.failed[k] && servers.find((s) => keyOf(s) === k)?.status !== "running")
    : [];
  const late = run !== null && now - run.since > WAIT_S;
  const failed = run
    ? {
        ...run.failed,
        ...Object.fromEntries((late ? waiting : []).map((k) => [k, `it didn't answer within ${WAIT_S} s`])),
      }
    : {};
  const stuck = run !== null && Object.keys(failed).length > 0 && (late || waiting.length === 0);

  // While they start: read the rows often, and start the app once all answer.
  useEffect(() => {
    if (!run || stuck) return;
    if (waiting.length === 0) {
      setRun(null);
      starts.current(run.body);
      return;
    }
    const timer = setInterval(() => {
      setNow(Date.now() / 1000);
      client.invalidateQueries({ queryKey: ["gateway"] });
    }, 2000);
    return () => clearInterval(timer);
  }, [run, stuck, waiting.length, client]);

  const go = async (body: unknown) => {
    if (!also || down.length === 0) return start(body);
    const keys = down.map(keyOf);
    const refused: Record<string, string> = {};
    await Promise.all(
      down.map(async (s) => {
        const why = cantStart(s);
        if (why) return void (refused[keyOf(s)] = why);
        try {
          await api(`/gateway/device-servers/${encodeURIComponent(keyOf(s))}/start`, { method: "POST" });
        } catch (error) {
          refused[keyOf(s)] = (error as Error).message;
        }
      }),
    );
    setNow(Date.now() / 1000);
    setRun({ body, keys, failed: refused, since: Date.now() / 1000 });
    client.invalidateQueries({ queryKey: ["gateway"] });
  };

  const words = (app: string) =>
    also && down.length > 0
      ? `Start ${app} + ${down.length === 1 ? "1 device computer" : `${down.length} device computers`}`
      : "Start the app";

  const choice =
    down.length > 0 ? (
      <label className="flex items-center gap-2 text-[13px]">
        <input type="checkbox" checked={also} disabled={run !== null} onChange={(e) => setAlso(e.target.checked)} />
        Also start device computers
      </label>
    ) : null;

  const steps = run && (
    <div className="flex flex-col gap-1.5 text-[13px]">
      {run.keys.map((key) => {
        const s = servers.find((x) => keyOf(x) === key);
        const up = s?.status === "running";
        const why = failed[key];
        return (
          <div key={key} className="flex items-start gap-2.5">
            <span
              aria-hidden
              className={cn(
                "mt-1.5 inline-block size-2 shrink-0 rounded-full",
                up
                  ? "bg-[var(--fibsem-ok-color)]"
                  : why
                    ? "bg-destructive"
                    : "bg-[var(--fibsem-semantic-warning-color)]",
              )}
            />
            <span>
              {s ? `${title(s).what} ${title(s).where}` : key}
              <span className="text-muted-foreground"> · {up ? "started" : why ? "didn't start" : "starting…"}</span>
            </span>
          </div>
        );
      })}
      {stuck && (
        <div className="mt-1 flex flex-col gap-2 rounded-md border border-[var(--fibsem-semantic-warning-color)] p-2.5">
          {Object.entries(failed).map(([key, why]) => {
            const s = servers.find((x) => keyOf(x) === key);
            return (
              <span key={key}>
                <b>{s ? named(s) : key} didn't start</b>: {why}.
              </span>
            );
          })}
          <div className="flex gap-2">
            <Button
              onClick={() => {
                setRun(null);
                start(run.body);
              }}
            >
              Start anyway
            </Button>
            <Button variant="ghost" onClick={() => setRun(null)}>
              Cancel
            </Button>
          </div>
        </div>
      )}
    </div>
  );

  return { go, words, choice, steps, busy: run !== null };
}
