import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { Ellipsis } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Popup } from "@/components/ui/popup";
import { api } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import {
  type DeviceServerState,
  type GatewayState,
  useErrorClearsWhen,
} from "@/pages/Gateway";
import { CodeForm, needsPair, RemoteActions, useLeft } from "@/pages/gateway/RemotePair";

/** A row's one state: green up, amber waiting, red down, grey not set up. */
export type Tone = "ok" | "wait" | "down" | "off";

const DOT: Record<Tone, string> = {
  ok: "bg-[var(--fibsem-ok-color)]",
  wait: "bg-[var(--fibsem-semantic-warning-color)]",
  down: "bg-destructive",
  off: "bg-[var(--fibsem-pending-color)]",
};

function ToneDot({ tone }: { tone: Tone }) {
  return (
    <span aria-hidden className={cn("mt-1.5 inline-block size-2 shrink-0 rounded-full", DOT[tone])} />
  );
}

/** How it is reached: through its SSH tunnel, or directly. */
function route(s: DeviceServerState): string {
  if (!s.tunnel) return "Direct link";
  if (s.tunnel_state === "open")
    return `SSH tunnel to ${s.tunnel}, open${since(s.tunnel_since)}`;
  if (s.tunnel_state === "by_hand") return `SSH tunnel to ${s.tunnel}, opened by hand`;
  return `SSH tunnel to ${s.tunnel}, not open`;
}

/** " since 3:51 PM", or nothing when it isn't known. */
function since(t: number | null | undefined): string {
  return t ? ` since ${fmt.clock(t)}` : "";
}

/** The row's one status line, and the colour of its dot: how it is connected,
 * and since when. A device that is not well takes the line. */
export function rowStatus(
  s: DeviceServerState,
  left: number | null,
): { tone: Tone; words: string } {
  const unwell = s.devices.filter((d) => !d.ok);
  const sick = unwell.map((d) => `${d.name}: ${d.detail ?? "not ready"}`).join(" · ");
  if (s.kind === "here") {
    if (s.status === "running")
      return sick ? { tone: "down", words: sick } : { tone: "ok", words: `Running${since(s.since)}` };
    if (s.status === "starting") return { tone: "wait", words: "Starting…" };
    if (s.status === "stopped")
      return {
        tone: s.exit_code ? "down" : "off",
        words: s.exit_code ? `Stopped (exit ${s.exit_code})` : "Stopped",
      };
    return { tone: "down", words: s.detail ?? s.status };
  }
  if (s.pairing === "asking")
    return {
      tone: "wait",
      words: `Asking… Allow it at the device computer.${left !== null ? ` Lapses in ${left} min.` : ""}`,
    };
  if (s.tunnel && s.tunnel_state === "down")
    return { tone: "down", words: `SSH tunnel down${since(s.since)}, trying again` };
  if (s.status === "not_answering")
    return {
      tone: "down",
      words:
        s.tunnel && s.starts && !needsPair(s)
          ? `Not answering${since(s.since)}`
          : `Not answering${since(s.since)}. Start its Device Server at the device computer.`,
    };
  if (needsPair(s))
    return { tone: "off", words: `Not paired${s.pairing ? ` · ${s.pairing}` : ""}` };
  if (s.status === "running")
    return sick ? { tone: "down", words: sick } : { tone: "ok", words: `Connected${since(s.since)}` };
  if (s.status === "stopped") return { tone: "off", words: `Stopped${since(s.since)}` };
  if (s.status === "starting") return { tone: "wait", words: "Starting…" };
  if (s.status === "version_mismatch")
    return {
      tone: "down",
      words: `Another version${s.health?.version ? ` (${s.health.version})` : ""}: update fibsemOS on one side`,
    };
  if (s.status === "not_checked") return { tone: "off", words: "Not checked yet" };
  return { tone: "down", words: s.status };
}

/** What the row is called: the devices it serves, and the computer they are on
 * (its name once its Device Server has said it, else where it is reached). */
export function title(s: DeviceServerState): { what: string; where: string } {
  const names = s.devices.length ? s.devices.map((d) => d.name) : (s.serves ?? []);
  const what = names.join(", ") || s.name;
  if (s.kind === "here") return { what, where: "on this computer" };
  const computer = s.health?.computer;
  if (computer) return { what, where: `on ${computer}` };
  if (s.tunnel) return { what, where: `on ${s.tunnel}` };
  return { what, where: `at ${(s.url ?? s.name).replace(/^https?:\/\//, "")}` };
}

/** What a click on the row shows, one fact a row: how it is reached, what
 * answers there, its devices, and why it is down. */
function detailRows(s: DeviceServerState): [string, string][] {
  const rows: [string, string][] = [];
  if (s.kind === "remote") {
    rows.push(["Route", route(s)]);
    rows.push(["Address", (s.url ?? s.name).replace(/^https?:\/\//, "")]);
  }
  if (s.kind === "here" && s.python) rows.push(["Python", s.python]);
  if (s.health?.version)
    rows.push(["Version", `${s.health.program ?? "Device Server"} ${s.health.version}`]);
  for (const d of s.devices) rows.push([d.name, d.ok ? "OK" : (d.detail ?? "not ready")]);
  if (s.detail && s.status !== "running" && s.pairing !== "asking") rows.push(["Problem", s.detail]);
  return rows;
}

/** One Device Server: its devices and the computer they are on, one status
 * line, one action; a click on the row shows its details, and the rest (pair
 * with a code, remove) is behind the menu. */
export function DeviceServerRow({
  s,
  changed,
}: {
  s: DeviceServerState;
  changed: () => void;
}) {
  const act = useMutation({
    mutationFn: (what: "start" | "stop") =>
      api<DeviceServerState>(`/gateway/device-server/${what}`, { method: "POST" }),
    onSuccess: changed,
  });
  useErrorClearsWhen(act, s.status);
  const [coding, setCoding] = useState(false);
  const [open, setOpen] = useState(false);
  const [removing, setRemoving] = useState<string | null>(null);
  const left = useLeft(s.pairing === "asking" ? s.asked_at : null);
  const here = s.kind === "here";
  const up = s.status !== "stopped";
  const { tone, words } = rowStatus(s, left);
  const { what, where } = title(s);
  const canCode = !here && needsPair(s) && s.pairing !== "asking";
  const details = detailRows(s);
  const log = s.status !== "running" ? (s.log_tail ?? []) : [];
  return (
    <div className="flex flex-col border-t border-border py-2 sm:ml-[108px]">
      <div className="flex items-start gap-2.5 text-[13px]">
        <ToneDot tone={tone} />
        <button
          type="button"
          className="min-w-0 flex-1 cursor-pointer border-0 bg-transparent p-0 text-left text-inherit"
          aria-expanded={open}
          title={open ? "Hide details" : "Show details"}
          onClick={() => setOpen(!open)}
        >
          <div className="break-words">
            <span className="font-medium">{what}</span>{" "}
            <span className="text-muted-foreground">{where}</span>
          </div>
          <div className="text-muted-foreground">{words}</div>
        </button>
        {!here && (
          <Popup
            label={`More for ${what}`}
            align="right"
            side="below"
            trigger={(open, toggle) => (
              <Button
                variant="ghost"
                aria-label={`More for ${what}`}
                aria-expanded={open}
                onClick={toggle}
              >
                <Ellipsis className="size-4" aria-hidden />
              </Button>
            )}
          >
            {(close) => (
              <div className="flex min-w-[180px] flex-col py-1 text-[13px]">
                {canCode && (
                  <MenuItem
                    onClick={() => {
                      close();
                      setCoding(true);
                    }}
                  >
                    Pair with a code instead
                  </MenuItem>
                )}
                {(s.serves ?? []).map((device) => (
                  <MenuItem
                    key={device}
                    danger
                    onClick={() => {
                      close();
                      setRemoving(device);
                    }}
                  >
                    {(s.serves ?? []).length > 1 ? `Remove ${device}` : "Remove"}
                  </MenuItem>
                ))}
              </div>
            )}
          </Popup>
        )}
        <div className="flex w-20 justify-end">
          {here ? (
            <Button
              className="w-20 justify-center"
              variant={up ? "danger" : "default"}
              disabled={act.isPending}
              onClick={() => act.mutate(up ? "stop" : "start")}
            >
              {up ? "Stop" : "Start"}
            </Button>
          ) : (
            <RemoteActions s={s} changed={changed} />
          )}
        </div>
      </div>
      {coding && canCode && (
        <div className="pl-[18px]">
          <CodeForm s={s} changed={changed} done={() => setCoding(false)} />
        </div>
      )}
      {open && (
        <div className="mt-1.5 ml-[18px] flex flex-col gap-1.5 text-[12px]">
          <dl className="m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1">
            {details.map(([label, value]) => (
              <div key={label} className="contents">
                <dt className="text-muted-foreground">{label}</dt>
                <dd className="m-0 break-words">{value}</dd>
              </div>
            ))}
          </dl>
          {log.length > 0 && (
            <pre
              className="m-0 max-h-48 overflow-auto rounded bg-muted p-2 text-xs whitespace-pre-wrap text-muted-foreground"
              title={s.log ?? ""}
            >
              {log.join("\n")}
            </pre>
          )}
        </div>
      )}
      {act.error && (
        <p className="m-0 pl-[18px] text-[13px] text-destructive">{(act.error as Error).message}</p>
      )}
      <RemoveDialog
        device={removing}
        close={() => setRemoving(null)}
        changed={changed}
      />
    </div>
  );
}

function MenuItem({
  children,
  onClick,
  danger,
}: {
  children: string;
  onClick: () => void;
  danger?: boolean;
}) {
  return (
    <button
      className={cn(
        "cursor-pointer border-0 bg-transparent px-3 py-1.5 text-left hover:bg-accent",
        danger ? "text-destructive" : "text-foreground",
      )}
      onClick={onClick}
    >
      {children}
    </button>
  );
}

/** Remove one device's Device Server from the configuration, after a yes. */
function RemoveDialog({
  device,
  close,
  changed,
}: {
  device: string | null;
  close: () => void;
  changed: () => void;
}) {
  const remove = useMutation({
    mutationFn: (name: string) =>
      api<GatewayState>(`/gateway/device-servers/${encodeURIComponent(name)}`, {
        method: "DELETE",
      }),
    onSuccess: () => {
      close();
      changed();
    },
  });
  return (
    <Dialog open={device !== null} onOpenChange={(open) => !open && close()}>
      <DialogContent
        title={`Remove ${device}'s Device Server?`}
        className="w-[min(460px,calc(100vw-32px))]"
      >
        <div className="flex flex-col gap-2 px-4 py-3.5 text-[13px]">
          <p className="m-0">
            The configuration stops pointing {device} at this Device Server, from
            the app's next connect. Nothing changes on the device's computer.
          </p>
          {remove.error && (
            <p className="m-0 text-destructive">{(remove.error as Error).message}</p>
          )}
          <div className="flex justify-end gap-2.5 pt-2">
            <Button onClick={close}>Cancel</Button>
            <Button
              variant="danger"
              disabled={remove.isPending || device === null}
              onClick={() => device && remove.mutate(device)}
            >
              Remove
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
