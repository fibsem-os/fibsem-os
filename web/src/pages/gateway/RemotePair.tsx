import { useMutation } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import {
  type DeviceServerState,
  type GatewayState,
  useErrorClearsWhen,
} from "@/pages/Gateway";

/** How long an ask waits at the device computer (`peers.ASK_LAPSE_S`). */
const ASK_LAPSE_S = 600;

const keyOf = (s: DeviceServerState) => (s.url ?? "").replace(/^https?:\/\//, "");

/** Whether the row needs pairing: no token kept, or the one kept refused. */
const needsPair = (s: DeviceServerState) => !s.paired || s.status === "not_paired";

function usePairAct(s: DeviceServerState, changed: () => void) {
  const key = encodeURIComponent(keyOf(s));
  const act = useMutation({
    mutationFn: ({ what, code }: { what: string; code?: string }) =>
      api<GatewayState>(`/gateway/device-servers/${key}/${what}`, {
        method: "POST",
        body: code ? JSON.stringify({ code }) : undefined,
      }),
    onSuccess: changed,
  });
  useErrorClearsWhen(act, `${s.paired}|${s.status}|${s.pairing}`);
  return act;
}

/** Minutes an ask has left, counted down while it waits. */
function useLeft(askedAt: number | null | undefined): number | null {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!askedAt) return;
    const timer = setInterval(() => setNow(Date.now() / 1000), 15_000);
    return () => clearInterval(timer);
  }, [askedAt]);
  if (!askedAt) return null;
  return Math.max(1, Math.ceil((askedAt + ASK_LAPSE_S - now) / 60));
}

/** Pair, Cancel, or Start and Stop, on a Device Server on another computer.
 * Pair asks the Device Server itself, through its tunnel or on the lab
 * network; Start and Stop go through its computer's gateway, so only an
 * entry with a tunnel, paired by Allow, has them. */
export function RemoteActions({
  s,
  changed,
}: {
  s: DeviceServerState;
  changed: () => void;
}) {
  const act = usePairAct(s, changed);
  const error = act.error && (
    <span className="text-xs text-destructive">{(act.error as Error).message}</span>
  );
  if (needsPair(s))
    return (
      <span className="flex flex-col items-end gap-1">
        {s.pairing === "asking" ? (
          <Button disabled={act.isPending} onClick={() => act.mutate({ what: "pair/cancel" })}>
            Cancel
          </Button>
        ) : (
          <Button
            variant="primary"
            disabled={act.isPending}
            onClick={() => act.mutate({ what: "pair" })}
          >
            Pair
          </Button>
        )}
        {error}
      </span>
    );
  if (!s.tunnel || !s.starts) return null;
  const up = s.status === "running";
  return (
    <span className="flex flex-col items-end gap-1">
      <Button
        variant={up ? "danger" : "default"}
        disabled={act.isPending}
        onClick={() => act.mutate({ what: up ? "stop" : "start" })}
      >
        {up ? "Stop" : "Start"}
      </Button>
      {error}
    </span>
  );
}

/** Under the row: how pairing stands, the code fallback, and what to do
 * about a Device Server that doesn't answer and can't be started from here. */
export function PairingLine({
  s,
  changed,
}: {
  s: DeviceServerState;
  changed: () => void;
}) {
  const [code, setCode] = useState<string | null>(null);
  const act = usePairAct(s, changed);
  const left = useLeft(s.pairing === "asking" ? s.asked_at : null);
  const line = "m-0 py-1 text-[13px] text-muted-foreground";
  const cantStart =
    !needsPair(s) && !(s.tunnel && s.starts) && s.status === "not_answering";
  return (
    <>
      {s.pairing === "asking" && (
        <p className={line}>
          Asking… Allow it at the device computer, under Waiting for you.
          {left !== null && ` Lapses in ${left} min.`}
        </p>
      )}
      {s.pairing && s.pairing !== "asking" && <p className={line}>{s.pairing}</p>}
      {cantStart && (
        <p className={line}>Start its Device Server at the device computer.</p>
      )}
      {needsPair(s) && s.pairing !== "asking" && code === null && (
        <button
          className="cursor-pointer self-start border-0 bg-transparent p-0 py-1 text-[12px] text-link"
          onClick={() => setCode("")}
        >
          Pair with a code instead
        </button>
      )}
      {code !== null && (
        <div className="flex flex-col gap-1.5 py-1.5 text-[13px]">
          <span className="text-muted-foreground">
            Run the Device Server with --pair at the device computer, and type
            the code it shows.
          </span>
          <span className="flex flex-wrap items-center gap-2">
            <label htmlFor={`code-${keyOf(s)}`}>Code</label>
            <input
              id={`code-${keyOf(s)}`}
              autoFocus
              value={code}
              onChange={(e) => setCode(e.target.value)}
              className="w-24 rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground"
            />
            <Button
              variant="primary"
              disabled={!code.trim() || act.isPending}
              onClick={() =>
                act.mutate(
                  { what: "pair", code: code.trim() },
                  { onSuccess: () => setCode(null) },
                )
              }
            >
              Pair
            </Button>
            <Button onClick={() => setCode(null)}>Cancel</Button>
          </span>
          {act.error && (
            <span className="text-xs text-destructive">
              {(act.error as Error).message}
            </span>
          )}
        </div>
      )}
    </>
  );
}
