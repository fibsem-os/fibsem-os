import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { sessionPagePath } from "@/pages/hub/paths";
import { FIELD } from "@/shell/Settings";

/** One persistent agent (fibsem.hub.persistent): one agent over many sessions. */
interface Lasting {
  name: string;
  goal: string;
  events: boolean;
  session_id: string | null;
  state: "running" | "asleep" | null;
}

const KEY = ["hub/persistent"];

/** The Hub's persistent agents: each one's state, Wake, its notes, and a
 * form to make one (at this computer, or from an admin browser). */
export function HubPersistent() {
  const client = useQueryClient();
  const list = useQuery({
    queryKey: KEY,
    queryFn: () => api<{ agents: Lasting[] }>("/hub/persistent"),
    refetchInterval: 5000,
  });
  const done = () => client.invalidateQueries({ queryKey: KEY });
  const wake = useMutation({
    mutationFn: (name: string) =>
      api(`/hub/persistent/${encodeURIComponent(name)}/wake`, { method: "POST", body: "{}" }),
    onSuccess: done,
  });
  const remove = useMutation({
    mutationFn: (name: string) => api(`/hub/persistent/${encodeURIComponent(name)}`, { method: "DELETE" }),
    onSuccess: done,
  });
  const [open, setOpen] = useState<string | null>(null);
  const failed = (wake.error || remove.error) as Error | null;
  const agents = list.data?.agents ?? [];
  return (
    <>
      <h1 className="m-0 text-[17px] font-semibold">Persistent agents</h1>
      <p className="m-0 text-[13px] text-muted-foreground">
        One agent over many sessions. It sleeps until it is woken, and carries its notes to each fresh session.
      </p>
      {agents.map((a) => (
        <Card key={a.name} className="flex flex-col gap-2 text-[13px]">
          <div className="flex items-center gap-3">
            <span className="font-semibold">{a.name}</span>
            <span className="text-muted-foreground">
              {a.state === "running" ? "Running" : a.state === "asleep" ? "Asleep" : "Not woken yet"}
              {a.events ? " · hears the Hub's events" : ""}
            </span>
            <span className="ml-auto flex gap-1">
              {a.session_id && (
                <Button variant="ghost" onClick={() => (location.href = sessionPagePath(a.session_id!))}>
                  Open
                </Button>
              )}
              <Button disabled={wake.isPending} onClick={() => wake.mutate(a.name)}>
                Wake
              </Button>
              {a.session_id && (
                <Button variant="ghost" onClick={() => setOpen(open === a.name ? null : a.name)}>
                  Notes
                </Button>
              )}
              <Button variant="danger" disabled={remove.isPending} onClick={() => remove.mutate(a.name)}>
                Remove
              </Button>
            </span>
          </div>
          <span className="line-clamp-2 text-muted-foreground">{a.goal}</span>
          {open === a.name && <Notes name={a.name} />}
        </Card>
      ))}
      {failed && <span className="text-[13px] text-destructive">{failed.message}</span>}
      <Make made={done} />
    </>
  );
}

/** A persistent agent's notes, as its current session has them. */
function Notes({ name }: { name: string }) {
  const path = `/hub/persistent/${encodeURIComponent(name)}/notes`;
  const notes = useQuery({ queryKey: [path], queryFn: () => api<{ notes: string }>(path) });
  const save = useMutation({
    mutationFn: (text: string) => api(path, { method: "PUT", body: JSON.stringify({ notes: text }) }),
  });
  if (!notes.data) return null;
  return (
    <div className="flex flex-col gap-2">
      <textarea
        aria-label="Notes"
        rows={8}
        defaultValue={notes.data.notes}
        className={cn(FIELD, "font-mono text-xs")}
        onBlur={(e) => e.target.value !== notes.data.notes && save.mutate(e.target.value)}
      />
      {save.isSuccess && <span className="text-muted-foreground">Saved</span>}
      {save.error && <span className="text-destructive">{(save.error as Error).message}</span>}
    </div>
  );
}

/** The form for a new persistent agent. */
function Make({ made }: { made: () => void }) {
  const [name, setName] = useState("");
  const [goal, setGoal] = useState("");
  const [events, setEvents] = useState(false);
  const make = useMutation({
    mutationFn: () => api("/hub/persistent", { method: "POST", body: JSON.stringify({ name, goal, events }) }),
    onSuccess: () => {
      setName("");
      setGoal("");
      setEvents(false);
      made();
    },
  });
  return (
    <Card className="flex flex-col gap-2 text-[13px]">
      <input
        aria-label="Name"
        placeholder="Name"
        className={FIELD}
        value={name}
        onChange={(e) => setName(e.target.value)}
      />
      <textarea
        aria-label="Standing goal"
        placeholder="Standing goal"
        rows={3}
        className={FIELD}
        value={goal}
        onChange={(e) => setGoal(e.target.value)}
      />
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          className="accent-primary"
          checked={events}
          onChange={(e) => setEvents(e.target.checked)}
        />
        Wake it on the Hub's events
      </label>
      <span className="flex items-center gap-3">
        <Button
          variant="primary"
          disabled={!name.trim() || !goal.trim() || make.isPending}
          onClick={() => make.mutate()}
        >
          New persistent agent
        </Button>
        {make.error && <span className="text-destructive">{(make.error as Error).message}</span>}
      </span>
    </Card>
  );
}
