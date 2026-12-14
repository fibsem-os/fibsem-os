import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";
import { Button } from "@/components/ui/button";
import { Facts } from "@/components/ui/card";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { api, download, forgetToken } from "@/lib/api";
import { useAgentReleased } from "@/lib/experiment";
import * as fmt from "@/lib/format";
import { setNoticePrefs, systemNotices, useNoticePrefs } from "@/lib/notify";
import type { Capabilities, NotificationSettings, Pairing, PairingRole } from "@/lib/types";
import { cn } from "@/lib/utils";

const SECTIONS = {
  connections: "Connections",
  notifications: "Notifications",
  report: "Report an issue",
  about: "About",
} as const;
type Section = keyof typeof SECTIONS;

function thisComputer(): string | null {
  try {
    return localStorage.getItem("fibsem-paired-id");
  } catch {
    return null;
  }
}

const ROLE_NAMES: Record<PairingRole, string> = { operator: "Operator", agent: "Agent", hub: "Hub" };
// A hub may start and stop apps on a gateway only with this grant.
const SWITCH_MODES = "switch_modes";
// A browser paired at the hub computer with agent-hub pair --admin.
const ADMIN = "admin";

function GrantToggle({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <label className="flex cursor-pointer items-center gap-1.5 text-[13px]">
      <input
        type="checkbox"
        className="accent-primary"
        checked={on}
        onChange={(event) => onChange(event.target.checked)}
      />
      May start and stop apps
    </label>
  );
}

/** The paired computers and pairing a new one, at the gateway: the one place this
 * computer pairs browsers and other computers (operators), agents and hubs. */
export function Connections({ roles = ["operator", "agent", "hub"] }: { roles?: PairingRole[] }) {
  const client = useQueryClient();
  const pairing = useQuery({
    queryKey: ["pairing"],
    queryFn: () => api<Pairing>("/pairing"),
    // The code's time left counts down while it is open.
    refetchInterval: (query) => (query.state.data?.open ? 1000 : false),
  });
  const act = useMutation({
    mutationFn: ({ method, path, body }: { method: string; path: string; body?: unknown }) =>
      api<Pairing>(path, { method, body: body === undefined ? undefined : JSON.stringify(body) }),
    onSuccess: (answer, { method, path }) => {
      // Unpairing this browser ends its session now, not at its next refused call.
      if (method === "DELETE" && path.endsWith(`/${encodeURIComponent(thisComputer() ?? "")}`)) forgetToken("unpaired");
      else client.setQueryData(["pairing"], answer);
    },
  });
  const [unpairing, setUnpairing] = useState<string | null>(null);
  const me = thisComputer();
  const data = pairing.data;
  // One agent per microscope: pairing another replaces it.
  const pairedAgent = data?.computers.find((c) => c.role === "agent");
  const left = data ? Math.max(0, Math.round(data.expires_in_s)) : 0;

  if (pairing.error) return <p className="m-0 text-[13px] text-muted-foreground">{(pairing.error as Error).message}</p>;
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-3">
        <h3 className="m-0 text-[13px] font-semibold text-muted-foreground">Paired computers</h3>
        <div className="flex-1" />
        {!data?.open && (
          <Button onClick={() => act.mutate({ method: "POST", path: "/pairing", body: { role: roles[0] } })}>
            Pair a computer…
          </Button>
        )}
      </div>
      {data?.open && (
        <div className="flex flex-wrap items-center gap-4 rounded-md border border-border p-3.5">
          <div className="flex flex-col gap-1.5">
            <span className="text-xs text-muted-foreground">Pair as</span>
            <span className="flex gap-1">
              {roles.map((role) => (
                <Button
                  key={role}
                  variant={data.role === role ? "default" : "ghost"}
                  onClick={() => act.mutate({ method: "POST", path: "/pairing", body: { role } })}
                >
                  {ROLE_NAMES[role]}
                </Button>
              ))}
            </span>
            {data.role === "hub" && (
              <GrantToggle
                on={data.grants.includes(SWITCH_MODES)}
                onChange={(on) =>
                  act.mutate({
                    method: "POST",
                    path: "/pairing",
                    body: { role: "hub", grants: on ? [SWITCH_MODES] : [] },
                  })
                }
              />
            )}
          </div>
          <div className="flex flex-col gap-0.5">
            <span className="text-[32px] font-semibold tracking-[0.2em] tabular-nums">{data.code}</span>
            <span
              className="text-xs text-muted-foreground"
              title={
                data.role === "hub"
                  ? "A paired Hub reads this computer's agent, and may message it, stop it and raise its level as far as Remote control from a Hub allows in Settings: up to Drive unless that is set lower."
                  : undefined
              }
            >
              {data.role === "agent"
                ? `Run fibsem-mcp pair ${data.code} on the agent's computer${pairedAgent ? `. It replaces ${pairedAgent.name}` : ""}`
                : data.role === "hub"
                  ? "Enter it in the hub's Add instrument"
                  : "Enter it in the other computer's browser"}{" "}
              · {Math.floor(left / 60)}:{String(left % 60).padStart(2, "0")} left
            </span>
          </div>
          <div className="flex-1" />
          <Button variant="ghost" onClick={() => act.mutate({ method: "DELETE", path: "/pairing" })}>
            Close pairing
          </Button>
        </div>
      )}
      {data && roles.includes("agent") && (
        <label className="flex items-center gap-2 text-[13px]">
          <input
            type="checkbox"
            className="accent-primary"
            checked={data.always_allow_local}
            onChange={(e) =>
              act.mutate({ method: "PUT", path: "/pairing/always_allow_local", body: { on: e.target.checked } })
            }
          />
          Always allow agents logged in to the microscope computer
          <span className="text-muted-foreground">· over SSH too; they act only at the level you set</span>
        </label>
      )}
      <div className="flex flex-col">
        {data?.computers.length === 0 && (
          <p className="m-0 border-t border-border py-2.5 text-[13px] text-muted-foreground">None yet.</p>
        )}
        {data?.computers.map((computer) => (
          <div
            key={computer.id}
            className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-center gap-3 border-t border-border py-2.5"
          >
            <span className="flex min-w-0 flex-col gap-0.5">
              <span className="font-semibold">
                {computer.name}
                {computer.id === me && <span className="font-normal text-muted-foreground"> · this browser</span>}
              </span>
              <span className="text-xs text-muted-foreground">Paired {fmt.when(computer.paired_at)}</span>
              {computer.role === "hub" && (
                <GrantToggle
                  on={computer.grants.includes(SWITCH_MODES)}
                  onChange={(on) =>
                    act.mutate({
                      method: "PATCH",
                      path: `/pairing/computers/${encodeURIComponent(computer.id)}`,
                      body: { grants: on ? [SWITCH_MODES] : [] },
                    })
                  }
                />
              )}
            </span>
            <span className="text-[13px]">
              {computer.grants.includes(ADMIN) ? (
                <span title="May change the agents' setup, keys and connectors at an address, as this computer's own page does">
                  {ROLE_NAMES[computer.role]} · <span className="font-semibold">Admin</span>
                </span>
              ) : (
                ROLE_NAMES[computer.role]
              )}
            </span>
            {unpairing === computer.id ? (
              <span className="flex gap-1">
                <Button
                  variant="danger"
                  onClick={() =>
                    act.mutate({ method: "DELETE", path: `/pairing/computers/${encodeURIComponent(computer.id)}` })
                  }
                >
                  Unpair
                </Button>
                <Button variant="ghost" onClick={() => setUnpairing(null)}>
                  Cancel
                </Button>
              </span>
            ) : (
              <Button variant="danger" onClick={() => setUnpairing(computer.id)}>
                Unpair…
              </Button>
            )}
          </div>
        ))}
      </div>
      {act.error && <p className="m-0 text-[13px] text-destructive">{(act.error as Error).message}</p>}
    </div>
  );
}

type Slack = NotificationSettings["settings"];

export const FIELD = "rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground";

/** A text setting, saved when the field is left. */
export function SlackText({
  value,
  save,
  ...rest
}: { value: string; save: (v: string) => void } & Record<string, unknown>) {
  return (
    <input
      key={value}
      defaultValue={value}
      className={cn(FIELD, "w-64")}
      onBlur={(e) => e.target.value.trim() !== value && save(e.target.value.trim())}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
      {...rest}
    />
  );
}

/** This instrument's Slack messages, sent by the host for everyone: the operator's to set. */
function SlackCard() {
  const client = useQueryClient();
  const slack = useQuery({
    queryKey: ["app/notifications"],
    queryFn: () => api<NotificationSettings>("/app/notifications"),
    retry: false,
  });
  const put = useMutation({
    mutationFn: (change: Partial<Slack>) =>
      api<NotificationSettings>("/app/notifications", { method: "PUT", body: JSON.stringify(change) }),
    onSuccess: (answer) => client.setQueryData(["app/notifications"], answer),
  });
  const test = useMutation({
    mutationFn: () => api<{ channel_id: string }>("/app/notifications/test", { method: "POST" }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["app/notifications"] }),
  });
  const agent = useAgentReleased();
  // Not the operator (an agent), or a host without the routes.
  if (!slack.data) return null;
  const { settings: s, token_set, token_from, events } = slack.data;
  // The agent's events only where this install has the agent.
  const shown = events.filter(({ name }) => agent || !name.startsWith("agent_"));
  const set = (change: Partial<Slack>) => {
    test.reset();
    put.mutate(change);
  };
  const check = (key: keyof Slack, label: ReactNode) => (
    <label className="flex items-center gap-2">
      <input
        type="checkbox"
        className="accent-primary"
        checked={Boolean(s[key])}
        onChange={(e) => set({ [key]: e.target.checked })}
      />
      {label}
    </label>
  );
  return (
    <div className="flex flex-col gap-3 text-[13px]">
      <h3 className="m-0 border-t border-border pt-4 text-[13px] font-semibold text-muted-foreground">
        This instrument: Slack <span className="font-normal">· for everyone, sent by the host</span>
      </h3>
      {check("enabled", "Send notifications to Slack")}
      <div className="grid grid-cols-[110px_minmax(0,1fr)] items-center gap-x-3 gap-y-2">
        <span className="text-muted-foreground">Bot token</span>
        <span>
          {token_set ? "Set" : "Not set"}
          <span className="text-muted-foreground">
            {" "}
            · {token_set ? "from" : "set"} {token_from} on this computer{token_set ? "" : ", then start the host again"}
          </span>
        </span>
        <span className="text-muted-foreground">Channel</span>
        <span className="flex items-center gap-2">
          <SlackText
            value={s.channel}
            save={(channel: string) => set({ channel })}
            placeholder="#microscope-alerts"
            aria-label="Channel"
          />
          <span className="text-muted-foreground">add the bot to it first</span>
        </span>
        <span className="text-muted-foreground">Open links at</span>
        <span className="flex items-center gap-2">
          <SlackText
            value={s.link}
            save={(link: string) => set({ link })}
            placeholder={`${location.origin}/ui`}
            aria-label="Open links at"
          />
          <span className="text-muted-foreground">your end of the SSH tunnel</span>
        </span>
      </div>
      {agent && (
        <>
          <span className="text-xs font-semibold text-muted-foreground">The agent may notify</span>
          {check("agent", "When it needs you and you aren't here, and when it has finished")}
        </>
      )}
      <span className="text-xs font-semibold text-muted-foreground">Tell me when</span>
      {shown.map(({ name, label }) => (
        <label key={name} className="flex items-center gap-2">
          <input
            type="checkbox"
            className="accent-primary"
            checked={s.events.includes(name)}
            onChange={(e) =>
              set({
                events: e.target.checked ? [...s.events, name] : s.events.filter((n) => n !== name),
              })
            }
          />
          {label}
          {name === "run_waiting" && (
            <>
              <span className="text-muted-foreground">for</span>
              <input
                key={s.wait_minutes}
                type="number"
                min={0}
                aria-label="Minutes"
                defaultValue={s.wait_minutes}
                className={cn(FIELD, "w-16 tabular-nums")}
                onBlur={(e) => {
                  const minutes = Number(e.target.value);
                  if (e.target.value !== "" && minutes >= 0 && minutes !== s.wait_minutes)
                    set({ wait_minutes: minutes });
                }}
              />
              <span className="text-muted-foreground">min</span>
            </>
          )}
        </label>
      ))}
      {check(
        "images",
        <span>
          Include images <span className="text-muted-foreground">· they leave this network</span>
        </span>,
      )}
      <span className="flex items-center gap-3">
        <Button disabled={!token_set || !s.channel || test.isPending} onClick={() => test.mutate()}>
          Send test
        </Button>
        {test.isSuccess && <span className="text-muted-foreground">Sent to {s.channel}</span>}
        {(test.error || put.error) && (
          <span className="text-destructive">{((test.error || put.error) as Error).message}</span>
        )}
      </span>
    </div>
  );
}

/** How this browser tells the operator, beyond its toasts, that the agent needs an answer. */
function Notifications() {
  const prefs = useNoticePrefs();
  const can = systemNotices();
  const [permission, setPermission] = useState(() => (can ? Notification.permission : "denied"));
  const agent = useAgentReleased();
  const state = !can
    ? "Not available here: system notifications need localhost or the SSH tunnel."
    : permission === "granted"
      ? "Allowed in this browser. A system notification, while this tab is in the background."
      : permission === "denied"
        ? "Blocked in this browser: allow notifications for this site in its settings."
        : "The browser asks for permission when you turn it on.";
  // This browser's part is only about the agent.
  if (!agent)
    return (
      <div className="flex flex-col gap-3 text-[13px]">
        <SlackCard />
      </div>
    );
  return (
    <div className="flex flex-col gap-3 text-[13px]">
      <h3 className="m-0 text-[13px] font-semibold text-muted-foreground">
        This browser <span className="font-normal">· only you, here</span>
      </h3>
      <label className="flex items-start gap-2">
        <input
          type="checkbox"
          className="mt-0.5 accent-primary"
          checked={prefs.toasts}
          onChange={(e) => setNoticePrefs({ toasts: e.target.checked })}
        />
        <span className="flex flex-col gap-0.5">
          Show toasts when the agent needs an answer
          <span className="text-muted-foreground">
            On every page but the Agent page. The tab title counts them either way.
          </span>
        </span>
      </label>
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          className="accent-primary"
          checked={prefs.errors}
          onChange={(e) => setNoticePrefs({ errors: e.target.checked })}
        />
        Also for an action of the agent's that failed
      </label>
      <label className="flex items-start gap-2">
        <input
          type="checkbox"
          className="mt-0.5 accent-primary"
          disabled={!can}
          checked={can && prefs.system && permission === "granted"}
          onChange={async (e) => {
            const on = e.target.checked;
            const allowed = on && permission !== "granted" ? await Notification.requestPermission() : permission;
            setPermission(allowed);
            setNoticePrefs({ system: on && allowed === "granted" });
          }}
        />
        <span className="flex flex-col gap-0.5">
          Tell me outside the browser when the agent needs an answer
          <span className="text-muted-foreground">{state}</span>
        </span>
      </label>
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          className="accent-primary"
          checked={prefs.sound}
          onChange={(e) => setNoticePrefs({ sound: e.target.checked })}
        />
        Play a sound when the agent asks
      </label>
      <SlackCard />
    </div>
  );
}

/** A bug report bundle from the host, saved by this browser. Nothing is sent. */
function Report() {
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [screenshots, setScreenshots] = useState(false);
  const [agentLog, setAgentLog] = useState(false);
  const agent = useAgentReleased();
  const bundle = useMutation({
    mutationFn: () =>
      download("/app/report", { title, description, screenshots, agent_log: agentLog }, "bug-report-fibsem.zip"),
  });
  return (
    <div className="flex max-w-md flex-col gap-3 text-[13px]">
      <p className="m-0 text-muted-foreground">
        Downloads a zip of the log, events, settings and error records from the instrument computer, with folder
        locations, names and addresses removed. Email it to contact@fibsemos.org. Nothing is sent from here.
      </p>
      <input
        aria-label="Summary"
        className={FIELD}
        placeholder="Short summary"
        value={title}
        onChange={(e) => setTitle(e.target.value)}
      />
      <textarea
        aria-label="What happened"
        className={cn(FIELD, "h-24 resize-y py-1.5")}
        placeholder="What happened?"
        value={description}
        onChange={(e) => setDescription(e.target.value)}
      />
      <label className="flex items-center gap-2">
        <input type="checkbox" checked={screenshots} onChange={(e) => setScreenshots(e.target.checked)} />
        Include screenshots (.png)
      </label>
      {agent && (
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={agentLog} onChange={(e) => setAgentLog(e.target.checked)} />
          Include the latest agent session log
        </label>
      )}
      <div className="flex items-center gap-3">
        <Button disabled={bundle.isPending || !(title.trim() || description.trim())} onClick={() => bundle.mutate()}>
          {bundle.isPending ? "Creating…" : "Download bundle"}
        </Button>
        {bundle.isError && <span className="text-destructive">{(bundle.error as Error).message}</span>}
      </div>
    </div>
  );
}

function About() {
  const caps = useQuery({ queryKey: ["capabilities"], queryFn: () => api<Capabilities>("/capabilities") });
  return (
    <Facts
      className="max-w-md [&_dd]:text-left"
      rows={[
        ["Host", location.host],
        ["App", caps.data?.app_name ?? "–"],
        ["fibsemOS", caps.data?.fibsem?.version ?? "–"],
        ["API", caps.data?.api_version ?? "–"],
      ]}
    />
  );
}

/** The gear: settings that are not a page. */
export function Settings({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const [section, setSection] = useState<Section>("connections");
  const agent = useAgentReleased();
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Settings">
        <div className="flex min-h-[420px] flex-col overflow-auto sm:flex-row">
          <nav
            aria-label="Settings sections"
            className="flex shrink-0 gap-0.5 border-b border-border p-2.5 sm:w-[170px] sm:flex-col sm:border-r sm:border-b-0"
          >
            {(Object.keys(SECTIONS) as Section[]).map((key) => (
              <button
                key={key}
                onClick={() => setSection(key)}
                className={cn(
                  "cursor-pointer rounded border-0 bg-transparent px-2.5 py-2 text-left text-[13px] text-muted-foreground hover:bg-accent",
                  section === key && "bg-accent text-foreground",
                )}
              >
                {SECTIONS[key]}
              </button>
            ))}
          </nav>
          <div className="min-w-0 flex-1 px-5 py-4">
            {section === "connections" ? (
              <Connections roles={agent ? ["operator", "agent", "hub"] : ["operator", "hub"]} />
            ) : section === "notifications" ? (
              <Notifications />
            ) : section === "report" ? (
              <Report />
            ) : (
              <About />
            )}
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
