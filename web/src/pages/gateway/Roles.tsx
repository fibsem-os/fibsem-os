import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { FIELD } from "@/pages/gateway/AgentCard";
import { ErrorLine } from "@/components/ui/status";

export type Role = "microscope" | "device" | "hub";
export type Part = "app" | "agent" | "devices" | "device_computers";

/** What this computer is for and the parts it runs
 * (`fibsem.gateway.roles.state`). */
export interface RoleState {
  /** None until someone at this computer picks one. */
  role: Role | null;
  suggested: Role;
  parts: Record<Part, boolean>;
}

const ROLES: [Role, string, string][] = [
  ["microscope", "Microscope computer", "Runs the app, the agent and device computers, e.g. the Support PC"],
  ["device", "Device computer", "Serves its devices to a microscope computer, e.g. the METEOR computer"],
  ["hub", "Lab hub", "Opens the Hub, for many instruments"],
];

const PARTS: [Part, string, string][] = [
  ["app", "App", "Start and stop the apps, and connect the microscope"],
  ["agent", "Agent", "Run an agent on this computer, from its page or a hub"],
  [
    "device_computers",
    "Device computers",
    "Watch, pair with and start the device computers this microscope uses",
  ],
  [
    "devices",
    "Devices",
    "Serve this computer's own devices (device-server.yaml) to a microscope computer",
  ],
];

/** Whether this page is the operator's at this computer: only they change
 * the role and the parts. */
function useAtThisComputer(): boolean {
  const shown = useQuery({
    queryKey: ["gateway/this-pc"],
    queryFn: () => api<{ at_this_pc: boolean }>("/gateway/this-pc"),
  });
  return !!shown.data?.at_this_pc;
}

function useSave<T>(path: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: T) =>
      api<RoleState>(path, { method: "PUT", body: JSON.stringify(body) }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["gateway"] }),
  });
}

const ELSEWHERE = "Only someone at this computer can change this.";

/** "What is this computer for?", until someone at this computer answers.
 * The suggested role is picked first; nothing changes until Use this. */
export function RoleChooser({ state }: { state: RoleState }) {
  const here = useAtThisComputer();
  const [picked, setPicked] = useState<Role>(state.suggested);
  const save = useSave<{ role: Role }>("/gateway/role");
  return (
    <Card className="flex flex-col gap-2.5 border-[var(--fibsem-semantic-warning-color)]">
      <div>
        <CardTitle>What is this computer for?</CardTitle>
        <p className="m-0 text-[13px] text-muted-foreground">
          Until you pick, it runs as it does today. You can change it later in
          Settings.
        </p>
      </div>
      <div className="flex flex-col gap-1.5" role="radiogroup">
        {ROLES.map(([role, name, words]) => (
          <label
            key={role}
            className={cn(
              "flex cursor-pointer items-start gap-2.5 rounded-md border px-2.5 py-2 text-[13px]",
              picked === role ? "border-primary bg-accent" : "border-border",
            )}
          >
            <input
              type="radio"
              name="role"
              className="mt-0.5"
              checked={picked === role}
              disabled={!here}
              onChange={() => setPicked(role)}
            />
            <span>
              <span className="font-medium">{name}</span>
              <span className="block text-xs text-muted-foreground">{words}</span>
            </span>
          </label>
        ))}
      </div>
      {save.error && (
        <p className="m-0 text-[13px] text-destructive">
          {(save.error as Error).message}
        </p>
      )}
      <div className="flex items-center gap-2.5">
        <Button
          variant="primary"
          disabled={!here || save.isPending}
          onClick={() => save.mutate({ role: picked })}
        >
          Use this
        </Button>
        {!here && <span className="text-xs text-muted-foreground">{ELSEWHERE}</span>}
      </div>
    </Card>
  );
}

/** A lab hub's gateway runs none of its parts: the Hub is its own program. */
export function HubCard() {
  const open = useMutation({
    mutationFn: () => api("/gateway/hub/open", { method: "POST" }),
  });
  return (
    <Card className="flex flex-col gap-2">
      <CardTitle>This computer is a lab hub</CardTitle>
      <p className="m-0 text-[13px] text-muted-foreground">
        The Hub shows every instrument it is paired with.
      </p>
      {open.error && (
        <p className="m-0 text-[13px] text-destructive">
          {(open.error as Error).message}
        </p>
      )}
      <div>
        <Button
          variant="primary"
          disabled={open.isPending}
          onClick={() => open.mutate()}
        >
          Open the Hub
        </Button>
      </div>
    </Card>
  );
}

function Switch({
  on,
  label,
  disabled,
  set,
}: {
  on: boolean;
  label: string;
  disabled: boolean;
  set: (on: boolean) => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      disabled={disabled}
      onClick={() => set(!on)}
      className={cn(
        "relative h-5 w-9 shrink-0 cursor-pointer rounded-full border-0 p-0 disabled:cursor-default disabled:opacity-60",
        on ? "bg-primary" : "bg-muted-foreground/40",
      )}
    >
      <span
        className={cn(
          "absolute top-0.5 size-4 rounded-full bg-background transition-[left]",
          on ? "left-[18px]" : "left-0.5",
        )}
      />
    </button>
  );
}

/** Settings → This computer: the role, and a switch for each part. */
export function PartsCard({ state }: { state: RoleState }) {
  const here = useAtThisComputer();
  const role = useSave<{ role: Role }>("/gateway/role");
  const parts = useSave<Partial<Record<Part, boolean>>>("/gateway/parts");
  const busy = !here || role.isPending || parts.isPending;
  const error = (role.error ?? parts.error) as Error | null;
  return (
    <Card className="flex flex-col gap-0 py-1">
      <div className="flex items-center gap-3 py-2">
        <div className="min-w-0 flex-1">
          <CardTitle>Role</CardTitle>
          <p className="m-0 text-[13px] text-muted-foreground">
            A starting point. The switches below are what counts.
          </p>
        </div>
        <select
          value={state.role ?? ""}
          disabled={busy}
          onChange={(event) => role.mutate({ role: event.target.value as Role })}
          aria-label="What this computer is for"
          className={cn(FIELD, "w-auto")}
        >
          {state.role === null && <option value="">Not chosen</option>}
          {ROLES.map(([key, name]) => (
            <option key={key} value={key}>
              {name}
            </option>
          ))}
        </select>
      </div>
      {PARTS.map(([part, name, words]) => (
        <div
          key={part}
          className="flex items-center gap-3 border-t border-border py-2.5 text-[13px]"
        >
          <div className="min-w-0 flex-1">
            <div className="font-medium">{name}</div>
            <div className="text-muted-foreground">{words}</div>
          </div>
          <Switch
            on={state.parts[part]}
            label={name}
            disabled={busy}
            set={(on) => parts.mutate({ [part]: on })}
          />
        </div>
      ))}
      <p className="m-0 border-t border-border py-2 text-xs text-muted-foreground">
        A part that is off isn't started and its section is hidden.{" "}
        {here ? "Only someone at this computer can change these." : ELSEWHERE}
      </p>
      {error && <ErrorLine error={error} className="pb-2" />}
    </Card>
  );
}
