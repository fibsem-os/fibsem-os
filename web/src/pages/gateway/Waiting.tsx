import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import type { ConnectAsk } from "@/lib/types";
import { ConnectCard } from "@/pages/agent/Cards";
import { lineKind, lineWords, type Switch } from "@/pages/gateway/History";
import { RoleChooser, type RoleState } from "@/pages/gateway/Roles";

interface PeerAsk {
  ask: string;
  name: string;
  origin: string;
  asked_at: number;
}

/** Other computers' gateways asking to pair with this computer's Device Server. */
function usePeerAsks(): PeerAsk[] {
  const asks = useQuery({
    queryKey: ["gateway/peers/asks"],
    queryFn: () => api<PeerAsk[]>("/gateway/peers/asks"),
    refetchInterval: 2000,
    retry: false,
  });
  return asks.data ?? [];
}

/** How many things wait for someone at this computer: the role question,
 * pairing asks and an agent asking to connect. */
export function useWaitingCount(
  role: RoleState | null | undefined,
  agentAsk: ConnectAsk | null,
): number {
  const peers = usePeerAsks();
  return (role?.role === null ? 1 : 0) + peers.length + (agentAsk ? 1 : 0);
}

/** On the device computer: another computer's gateway asking to pair with this computer's
 * Device Server, with Allow and Deny. */
function PeerAskCard({ ask }: { ask: PeerAsk }) {
  const client = useQueryClient();
  const answer = useMutation({
    mutationFn: ({ ask, allow }: { ask: string; allow: boolean }) =>
      api(`/gateway/peers/asks/${ask}/${allow ? "allow" : "deny"}`, {
        method: "POST",
      }),
    onSuccess: () =>
      client.invalidateQueries({ queryKey: ["gateway/peers/asks"] }),
  });
  return (
    <Card className="flex flex-col gap-2">
      <CardTitle>
        {ask.name} asks to pair with this computer's Device Server
      </CardTitle>
      <p className="m-0 text-[13px]">
        From {ask.origin}. Allowing lets that computer use the devices this computer serves,
        and start and stop its Device Server. It is listed in Pairing, where
        Unpair ends both.
      </p>
      {answer.error && (
        <p className="m-0 text-[13px] text-destructive">
          {(answer.error as Error).message}
        </p>
      )}
      <div className="flex justify-end gap-2.5">
        <Button
          disabled={answer.isPending}
          onClick={() => answer.mutate({ ask: ask.ask, allow: false })}
        >
          Deny
        </Button>
        <Button
          variant="primary"
          disabled={answer.isPending}
          onClick={() => answer.mutate({ ask: ask.ask, allow: true })}
        >
          Allow
        </Button>
      </div>
    </Card>
  );
}

/** A count beside a heading or a tab: how many things wait. */
export function Count({ n }: { n: number }) {
  if (!n) return null;
  return (
    <span className="min-w-[18px] rounded-full bg-[var(--fibsem-semantic-warning-color)] px-1.5 text-center text-[11px] leading-[18px] font-semibold text-background tabular-nums">
      {n}
    </span>
  );
}

/** Everything that waits for someone at this computer, in one list: the
 * role question, pairing asks and an agent asking to connect. */
export function Waiting({
  role,
  agentAsk,
}: {
  role: RoleState | null | undefined;
  agentAsk: ConnectAsk | null;
}) {
  const peers = usePeerAsks();
  const n = useWaitingCount(role, agentAsk);
  return (
    <section aria-label="Waiting for you" className="flex flex-col gap-2">
      <h2 className="m-0 flex items-center gap-2 text-[13px] font-semibold">
        Waiting for you <Count n={n} />
      </h2>
      {n === 0 && (
        <p className="m-0 rounded-md border border-dashed border-border px-3 py-2.5 text-[13px] text-muted-foreground">
          Nothing is waiting for you.
        </p>
      )}
      {role?.role === null && <RoleChooser state={role} />}
      {peers.map((ask) => (
        <PeerAskCard key={ask.ask} ask={ask} />
      ))}
      {agentAsk && <ConnectCard key={agentAsk.id} ask={agentAsk} />}
    </section>
  );
}

const RECENT = 6;

/** The newest lines of the history: starts and stops, what was allowed or
 * changed, and what the gateway noticed itself. */
export function RecentEvents({
  apps,
  showAll,
}: {
  apps: { key: string; name: string }[];
  showAll: () => void;
}) {
  const history = useQuery({
    queryKey: ["gateway/history", "recent"],
    queryFn: () =>
      api<{ switches: Switch[] }>(`/gateway/history?limit=${RECENT}`),
    refetchInterval: 5000,
  });
  const lines = history.data?.switches ?? [];
  return (
    <section aria-label="Recent events" className="flex flex-col gap-2">
      <h2 className="m-0 flex items-center justify-between text-[13px] font-semibold">
        Recent events
        <button
          className="cursor-pointer border-0 bg-transparent p-0 text-[12px] font-normal text-link"
          onClick={showAll}
        >
          All history
        </button>
      </h2>
      <Card className="flex flex-col gap-0 py-1">
        {history.error && (
          <p className="m-0 py-2 text-[13px] text-destructive">
            {(history.error as Error).message}
          </p>
        )}
        {!history.error && lines.length === 0 && (
          <p className="m-0 py-2 text-[13px] text-muted-foreground">
            Nothing yet.
          </p>
        )}
        {lines.map((s, i) => (
          <div
            key={`${s.at}-${i}`}
            className={cn(
              "grid grid-cols-[52px_minmax(0,1fr)] gap-2 py-2 text-[13px]",
              i > 0 && "border-t border-border",
            )}
          >
            <span
              className="text-muted-foreground tabular-nums"
              title={fmt.when(s.at)}
            >
              {fmt.day(s.at) === "Today"
                ? fmt.clock(s.at, true)
                : fmt.day(s.at)}
            </span>
            <span
              className={cn(
                "min-w-0 break-words",
                lineKind(s) === "agent" &&
                  "text-[var(--fibsem-agent-mark-color)]",
                s.result.startsWith("refused") &&
                  "text-[var(--fibsem-semantic-warning-color)]",
              )}
            >
              {lineWords(
                s,
                apps.find((a) => a.key === s.app)?.name ?? s.app ?? "the app",
              )}
            </span>
          </div>
        ))}
      </Card>
    </section>
  );
}
