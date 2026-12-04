import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { api } from "@/lib/api";
import * as fmt from "@/lib/format";
import type { GatewayState } from "@/pages/Gateway";

/** Seen within this long counts as connected now: a hub or a microscope
 * computer calls every few seconds. */
const CONNECTED_S = 30;

interface Paired {
  id: string;
  name: string;
  role: string;
  grants: string[];
  paired_at: number;
  seen_at?: number | null;
}

type Tone = "ok" | "wait" | "down" | "idle";
const STROKE: Record<Tone, string> = {
  ok: "var(--fibsem-ok-color)",
  wait: "var(--fibsem-semantic-warning-color)",
  down: "var(--destructive)",
  idle: "var(--muted-foreground)",
};

interface Node {
  key: string;
  name: string;
  line: string;
  link: string;
  tone: Tone;
}

const ROLE_WORDS: Record<string, string> = {
  operator: "Browser, operator",
  agent: "Agent",
  hub: "Lab hub",
  gateway: "Microscope computer's gateway",
};

const GRANT_WORDS: Record<string, string> = {
  switch_modes: "start and stop apps",
  start_device_server: "start and stop the Device Server",
};

const now = () => Date.now() / 1000;
const connected = (p: Paired) => !!p.seen_at && now() - p.seen_at < CONNECTED_S;
const lastSeen = (p: Paired) =>
  connected(p)
    ? "connected now"
    : p.seen_at
      ? `last seen ${fmt.clock(p.seen_at, true)}`
      : "not seen since the gateway started";

/** Every computer and program this one reaches or is reached by, as nodes
 * around it. */
function nodes(
  state: GatewayState,
  microscope: string | null,
  agentOn: boolean,
  paired: Paired[],
): Node[] {
  const found: Node[] = [];
  if (microscope !== null)
    found.push({
      key: "microscope",
      name: "Microscope",
      line: microscope || "not connected",
      link: "app",
      tone: microscope ? "ok" : "idle",
    });
  for (const s of state.device_servers ?? []) {
    if (s.kind !== "remote") continue;
    const asking = s.pairing === "asking";
    found.push({
      key: s.url ?? s.name,
      name: s.tunnel ?? s.name,
      line: (s.serves ?? []).join(", ") || "Device Server",
      link: `${s.tunnel ? "SSH tunnel" : "direct"} · ${asking ? "asking" : s.paired ? "paired" : "not paired"}`,
      tone: asking
        ? "wait"
        : s.status === "running"
          ? "ok"
          : s.status === "not_checked"
            ? "idle"
            : "down",
    });
  }
  if (agentOn)
    found.push({ key: "agent", name: "Agent", line: "running", link: "this computer", tone: "ok" });
  for (const p of paired) {
    if (p.role === "operator") continue;
    found.push({
      key: p.id,
      name: p.name,
      line: ROLE_WORDS[p.role] ?? p.role,
      link: connected(p) ? "connected" : "paired",
      tone: connected(p) ? "ok" : "idle",
    });
  }
  return found;
}

const W = 640;
const H = 420;

function Diagram({ around, centre }: { around: Node[]; centre: string }) {
  const cx = W / 2;
  const cy = H / 2;
  const r = 165;
  const placed = around.map((n, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / Math.max(around.length, 1);
    return { n, x: cx + r * Math.cos(a) * 1.25, y: cy + r * Math.sin(a) };
  });
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-auto w-full"
      role="img"
      aria-label="What this computer is connected to"
    >
      {placed.map(({ n, x, y }) => (
        <g key={`l-${n.key}`}>
          <line
            x1={cx}
            y1={cy}
            x2={x}
            y2={y}
            stroke={STROKE[n.tone]}
            strokeWidth={2}
            strokeDasharray={n.tone === "ok" ? undefined : "6 5"}
          />
          <text
            x={(cx + x) / 2}
            y={(cy + y) / 2 - 4}
            textAnchor="middle"
            className="fill-muted-foreground stroke-card text-[10px]"
            strokeWidth={4}
            paintOrder="stroke"
          >
            {n.link}
          </text>
        </g>
      ))}
      <rect
        x={cx - 90}
        y={cy - 26}
        width={180}
        height={52}
        rx={8}
        className="fill-accent stroke-primary"
        strokeWidth={2}
      />
      <text x={cx} y={cy - 3} textAnchor="middle" className="fill-foreground text-[13px] font-semibold">
        This computer
      </text>
      <text x={cx} y={cy + 14} textAnchor="middle" className="fill-muted-foreground text-[11px]">
        {centre}
      </text>
      {placed.map(({ n, x, y }) => (
        <g key={`n-${n.key}`}>
          <rect
            x={x - 75}
            y={y - 22}
            width={150}
            height={44}
            rx={7}
            className="fill-card stroke-border"
          />
          <circle cx={x - 62} cy={y - 7} r={4} fill={STROKE[n.tone]} />
          <text x={x - 53} y={y - 3} className="fill-foreground text-[12px] font-medium">
            {n.name.length > 20 ? `${n.name.slice(0, 19)}…` : n.name}
          </text>
          <text x={x - 66} y={y + 13} className="fill-muted-foreground text-[10px]">
            {n.line.length > 26 ? `${n.line.slice(0, 25)}…` : n.line}
          </text>
        </g>
      ))}
      {around.length === 0 && (
        <text x={cx} y={cy + 60} textAnchor="middle" className="fill-muted-foreground text-[12px]">
          Nothing else is connected.
        </text>
      )}
    </svg>
  );
}

/** One computer: its name, then each fact on its own line. */
function Row({
  name,
  lines,
  unpair,
}: {
  name: string;
  lines: (string | false)[];
  unpair?: () => void;
}) {
  return (
    <li className="flex items-start justify-between gap-2 border-b border-border py-2 text-[13px] last:border-b-0">
      <span className="min-w-0">
        <span className="font-medium">{name}</span>
        {lines.filter(Boolean).map((l) => (
          <span key={l as string} className="block text-xs text-muted-foreground">
            {l}
          </span>
        ))}
      </span>
      {unpair && (
        <button
          className="shrink-0 cursor-pointer border-0 bg-transparent p-0 text-xs text-link"
          onClick={unpair}
        >
          Unpair
        </button>
      )}
    </li>
  );
}

/** "Connections": what this computer is connected to and how, who may reach
 * it, and what it is paired with. */
export function ConnectionsButton({
  state,
  microscope,
  agentOn,
}: {
  state: GatewayState;
  /** The microscope's name when connected, "" when not; null without an app. */
  microscope: string | null;
  agentOn: boolean;
}) {
  const [open, setOpen] = useState(false);
  const client = useQueryClient();
  const pairing = useQuery({
    queryKey: ["pairing", "connections"],
    queryFn: () => api<{ computers: Paired[] }>("/pairing"),
    enabled: open,
    refetchInterval: open ? 5000 : false,
    retry: false,
  });
  const servesHere = !!state.role?.parts?.devices;
  const here = useQuery({
    queryKey: ["gateway/device-server/paired"],
    queryFn: () => api<Paired[]>("/gateway/device-server/paired"),
    enabled: open && servesHere,
    refetchInterval: open ? 5000 : false,
    retry: false,
  });
  const unpair = useMutation({
    mutationFn: (id: string) =>
      api(`/pairing/computers/${encodeURIComponent(id)}`, { method: "DELETE" }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["pairing"] }),
  });
  const paired = pairing.data?.computers ?? [];
  const remote = (state.device_servers ?? []).filter((s) => s.kind === "remote");
  const role = state.role?.role;
  const centre =
    role === "device"
      ? "Device computer"
      : role === "hub"
        ? "Lab hub"
        : role === "microscope"
          ? "Microscope computer"
          : location.host;
  return (
    <>
      <Button onClick={() => setOpen(true)}>Connections</Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent title="Connections" className="w-[min(1100px,calc(100vw-32px))]">
          <div className="flex min-h-0 flex-col overflow-auto md:flex-row">
            <div className="min-w-0 flex-1 p-4">
              <p className="m-0 pb-2 text-[13px] text-muted-foreground">
                What is connected, how, and who has access. A solid line is up; a
                dashed one is waiting, down, or paired but not connected now.
              </p>
              <Diagram
                around={nodes(state, microscope, agentOn, paired)}
                centre={centre}
              />
            </div>
            <aside className="flex w-full shrink-0 flex-col gap-4 border-t border-border p-4 md:w-[340px] md:border-t-0 md:border-l">
              <section>
                <h3 className="m-0 pb-1 text-[13px] font-semibold">
                  Who can reach this computer
                </h3>
                {pairing.error && (
                  <p className="m-0 text-xs text-destructive">
                    {(pairing.error as Error).message}
                  </p>
                )}
                <ul className="m-0 list-none p-0">
                  {paired.map((p) => (
                    <Row
                      key={p.id}
                      name={p.name}
                      lines={[
                        ROLE_WORDS[p.role] ?? p.role,
                        p.grants.length > 0 &&
                          `May ${p.grants.map((g) => GRANT_WORDS[g] ?? g).join(", ")}`,
                        `Paired ${fmt.day(p.paired_at)} · ${lastSeen(p)}`,
                      ]}
                      unpair={() => unpair.mutate(p.id)}
                    />
                  ))}
                  {(here.data ?? []).map((p) => (
                    <Row
                      key={`d-${p.id}`}
                      name={p.name}
                      lines={[
                        "Uses this computer's devices",
                        `Paired ${fmt.day(p.paired_at)} · ${lastSeen(p)}`,
                      ]}
                    />
                  ))}
                  {paired.length === 0 && !(here.data ?? []).length && (
                    <li className="py-2 text-[13px] text-muted-foreground">
                      Only someone at this computer.
                    </li>
                  )}
                </ul>
              </section>
              {remote.length > 0 && (
                <section>
                  <h3 className="m-0 pb-1 text-[13px] font-semibold">
                    What this computer is paired with
                  </h3>
                  <ul className="m-0 list-none p-0">
                    {remote.map((s) => (
                      <Row
                        key={s.url ?? s.name}
                        name={s.tunnel ?? s.name}
                        lines={[
                          `Device Server (${(s.serves ?? []).join(", ")})`,
                          s.pairing === "asking"
                            ? "Asking, Allow waiting there"
                            : !s.paired
                              ? "Not paired"
                              : s.starts
                                ? "Paired, can start and stop it"
                                : "Paired with a code, can't start it from here",
                        ]}
                      />
                    ))}
                  </ul>
                </section>
              )}
              {unpair.error && (
                <p className="m-0 text-xs text-destructive">
                  {(unpair.error as Error).message}
                </p>
              )}
            </aside>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
