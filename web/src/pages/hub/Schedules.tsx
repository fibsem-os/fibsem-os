import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { MoreHorizontal, Plus } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { MENU_ITEM, MenuAt } from "@/components/ui/menu";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Field, FIELD } from "@/pages/gateway/AgentCard";
import { type Given, GivenFields } from "@/pages/hub/Given";
import { sessionPagePath } from "@/pages/hub/paths";
import { Dot } from "@/pages/hub/Sidebar";

/** When a schedule runs (`fibsem.hub.schedules`): once, or repeating. */
type When =
  | { once: string }
  | { every: "hour"; n: number; minute: number }
  | { every: "day"; n: number; at: string }
  | { every: "week"; days: string[]; at: string }
  | { every: "month"; day: number; at: string };

interface LastRun {
  at: string;
  result: "started" | "skipped" | "failed";
  why?: string;
  session_id?: string;
  running?: boolean;
}

interface Schedule {
  id: string;
  name: string;
  goal: string;
  budget_usd: number;
  when: When;
  settings: Given;
  on: boolean;
  words: string;
  next: string | null;
  last: LastRun | null;
}

const KEY = ["hub/schedules"];
const DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];
const EVERY = ["hour", "day", "week", "month"] as const;

/** A time on the hub computer's clock ("2026-12-23T10:00"), shown as it is
 * there: "Wed 23 Dec 10:00". The browser's own zone is not applied. */
function hubTime(text: string): string {
  const [day, time] = text.split("T");
  const [y, m, d] = day.split("-").map(Number);
  const date = new Date(Date.UTC(y, m - 1, d));
  const weekday = date.toLocaleDateString(undefined, { weekday: "short", timeZone: "UTC" });
  const month = date.toLocaleDateString(undefined, { month: "short", timeZone: "UTC" });
  return `${weekday} ${d} ${month} ${time}`;
}

function lastWords(last: LastRun | null): { text: string; colour: "ok" | "off" | "bad" | null } {
  if (!last) return { text: "Not run yet", colour: null };
  if (last.result === "started")
    return { text: last.running ? "Running" : "Ended", colour: last.running ? "ok" : "off" };
  if (last.result === "skipped") return { text: `Skipped · ${last.why ?? ""}`, colour: "off" };
  return { text: `Could not start · ${last.why ?? ""}`, colour: "bad" };
}

/** The Hub's schedules: agents with no instrument it starts by itself. */
export function HubSchedules() {
  const client = useQueryClient();
  const found = useQuery({
    queryKey: KEY,
    queryFn: () => api<{ schedules: Schedule[]; at_this_pc: boolean }>("/hub/schedules"),
    refetchInterval: 5000,
  });
  const [editing, setEditing] = useState<Schedule | "new" | null>(null);
  const [menu, setMenu] = useState<{ x: number; y: number; row: Schedule } | null>(null);
  const done = () => client.invalidateQueries({ queryKey: KEY });
  const act = useMutation({
    mutationFn: ({ row, what }: { row: Schedule; what: "run" | "delete" | "toggle" }) =>
      what === "run"
        ? api(`/hub/schedules/${row.id}/run`, { method: "POST" })
        : what === "delete"
          ? api(`/hub/schedules/${row.id}`, { method: "DELETE" })
          : api(`/hub/schedules/${row.id}`, { method: "PUT", body: JSON.stringify({ on: !row.on }) }),
    onSuccess: done,
  });
  const rows = found.data?.schedules ?? [];
  const here = found.data?.at_this_pc ?? false;
  return (
    <>
      <div className="flex items-center justify-between">
        <h1 className="m-0 text-[17px] font-semibold">Schedules</h1>
        {here && (
          <Button variant="primary" onClick={() => setEditing("new")}>
            <Plus size={14} />
            New schedule
          </Button>
        )}
      </div>
      {rows.length === 0 ? (
        <p className="m-0 text-[13px] text-muted-foreground">
          No schedules yet. A schedule starts an agent with no instrument by itself, once or repeating.
        </p>
      ) : (
        <Card className="p-0">
          <div className="grid grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)_minmax(0,1fr)_minmax(0,1.4fr)_auto_auto] items-center text-[13px]">
            {["Schedule", "When", "Next run", "Last run", "", ""].map((head, at) => (
              <span key={at} className="px-2 pt-3 pb-2 text-xs text-muted-foreground first:pl-4">
                {head}
              </span>
            ))}
            {rows.map((row) => {
              const last = lastWords(row.last);
              return (
                <div key={row.id} className="contents">
                  <span className="truncate border-t border-border px-2 py-2.5 pl-4 font-medium" title={row.goal}>
                    {row.name}
                  </span>
                  <span className="border-t border-border px-2 py-2.5">{row.words}</span>
                  <span className={cn("border-t border-border px-2 py-2.5", !row.on && "text-muted-foreground")}>
                    {!row.on ? "Paused" : row.next ? hubTime(row.next) : "Done"}
                  </span>
                  <span
                    className="flex min-w-0 items-center gap-2 border-t border-border px-2 py-2.5"
                    title={row.last?.why}
                  >
                    {last.colour && <Dot colour={last.colour} />}
                    {row.last?.session_id ? (
                      <a className="truncate text-foreground" href={sessionPagePath(row.last.session_id)}>
                        {last.text}
                      </a>
                    ) : (
                      <span className={cn("truncate", last.colour === "bad" && "text-destructive")}>{last.text}</span>
                    )}
                  </span>
                  <span className="border-t border-border px-2 py-2.5">
                    <input
                      type="checkbox"
                      aria-label={`${row.name} on`}
                      className="m-0 accent-[var(--primary)]"
                      checked={row.on}
                      disabled={!here || act.isPending}
                      onChange={() => act.mutate({ row, what: "toggle" })}
                    />
                  </span>
                  <span className="border-t border-border py-1.5 pr-3 pl-1">
                    {here && (
                      <Button
                        variant="ghost"
                        className="px-1.5 py-0.5"
                        aria-label={`More for ${row.name}`}
                        onClick={(event) => setMenu({ x: event.clientX, y: event.clientY, row })}
                      >
                        <MoreHorizontal size={14} />
                      </Button>
                    )}
                  </span>
                </div>
              );
            })}
          </div>
        </Card>
      )}
      {act.error && <p className="m-0 text-[13px] text-destructive">{(act.error as Error).message}</p>}
      <p className="m-0 text-xs text-muted-foreground">
        Times are the hub computer's clock. A run due while the Hub was off, or while the last run still goes, is
        skipped.
        {!here && " Schedules are made and changed at the hub computer, or from an admin browser."}
      </p>
      {menu && (
        <MenuAt at={menu} onClose={() => setMenu(null)}>
          {(
            [
              ["Edit…", () => setEditing(menu.row)],
              ["Run now", () => act.mutate({ row: menu.row, what: "run" })],
              ["Delete", () => act.mutate({ row: menu.row, what: "delete" })],
            ] as const
          ).map(([label, go]) => (
            <button
              key={label}
              role="menuitem"
              className={MENU_ITEM}
              onClick={() => {
                setMenu(null);
                go();
              }}
            >
              {label}
            </button>
          ))}
        </MenuAt>
      )}
      {editing && (
        <ScheduleForm row={editing === "new" ? null : editing} onClose={() => setEditing(null)} onSaved={done} />
      )}
    </>
  );
}

const DEFAULT_WHEN: When = { every: "week", days: ["mon"], at: "07:00" };

/** The When row: Once (a date and time) or Repeat (every hour, day, week or
 * month, with only the fields that one needs). */
function WhenFields({ value, onChange }: { value: When; onChange: (value: When) => void }) {
  const once = "once" in value;
  const repeat = (every: (typeof EVERY)[number]): When =>
    every === "hour"
      ? { every, n: 1, minute: 0 }
      : every === "day"
        ? { every, n: 1, at: "07:00" }
        : every === "week"
          ? { every, days: ["mon"], at: "07:00" }
          : { every, day: 1, at: "07:00" };
  const at = "at" in value ? value.at : "07:00";
  const timeField = (
    <input
      type="time"
      value={at}
      onChange={(event) => onChange({ ...value, at: event.target.value } as When)}
      className={FIELD}
    />
  );
  return (
    <div className="flex flex-col gap-2">
      <div className="inline-flex w-fit overflow-hidden rounded border border-input text-[13px]">
        {(["Once", "Repeat"] as const).map((label) => {
          const picked = (label === "Once") === once;
          return (
            <button
              key={label}
              type="button"
              className={cn(
                "border-0 px-3 py-1",
                picked ? "bg-accent text-foreground" : "bg-transparent text-muted-foreground",
              )}
              onClick={() =>
                !picked &&
                onChange(label === "Once" ? { once: `${new Date().toISOString().slice(0, 10)}T07:00` } : DEFAULT_WHEN)
              }
            >
              {label}
            </button>
          );
        })}
      </div>
      {once ? (
        <input
          type="datetime-local"
          value={value.once}
          onChange={(event) => onChange({ once: event.target.value })}
          className={cn(FIELD, "w-fit")}
        />
      ) : (
        <div className="flex flex-wrap items-center gap-2 text-[13px] text-muted-foreground">
          Every
          {(value.every === "hour" || value.every === "day") && (
            <input
              type="number"
              min={1}
              value={value.n}
              onChange={(event) => onChange({ ...value, n: Number(event.target.value) })}
              className={cn(FIELD, "w-14")}
            />
          )}
          <select
            value={value.every}
            onChange={(event) => onChange(repeat(event.target.value as (typeof EVERY)[number]))}
            className={FIELD}
          >
            {EVERY.map((every) => (
              <option key={every} value={every}>
                {every}
              </option>
            ))}
          </select>
          {value.every === "hour" && (
            <>
              at minute
              <input
                type="number"
                min={0}
                max={59}
                value={value.minute}
                onChange={(event) => onChange({ ...value, minute: Number(event.target.value) })}
                className={cn(FIELD, "w-14")}
              />
            </>
          )}
          {value.every === "week" && (
            <>
              on
              {DAYS.map((day) => {
                const on = value.days.includes(day);
                return (
                  <button
                    key={day}
                    type="button"
                    aria-pressed={on}
                    className={cn(
                      "w-9 rounded border border-input py-1 text-xs",
                      on ? "bg-accent text-foreground" : "bg-transparent text-muted-foreground",
                    )}
                    onClick={() =>
                      onChange({ ...value, days: on ? value.days.filter((d) => d !== day) : [...value.days, day] })
                    }
                  >
                    {day.charAt(0).toUpperCase() + day.slice(1, 2)}
                  </button>
                );
              })}
            </>
          )}
          {value.every === "month" && (
            <>
              on day
              <input
                type="number"
                min={1}
                max={31}
                value={value.day}
                onChange={(event) => onChange({ ...value, day: Number(event.target.value) })}
                className={cn(FIELD, "w-14")}
              />
            </>
          )}
          {value.every !== "hour" && <>at {timeField}</>}
        </div>
      )}
    </div>
  );
}

/** The next three runs of *when*, as the Hub reads it; or why it doesn't read. */
function NextRuns({ when }: { when: When }) {
  const [shown, setShown] = useState<string>("");
  useEffect(() => {
    const timer = setTimeout(() => {
      api<{ next: string[] }>("/hub/schedules/preview", { method: "POST", body: JSON.stringify({ when }) })
        .then((answer) =>
          setShown(answer.next.length ? `Next: ${answer.next.map(hubTime).join(", ")}` : "It never runs."),
        )
        .catch((error: Error) => setShown(error.message));
    }, 250);
    return () => clearTimeout(timer);
  }, [when]);
  return <span className="text-xs text-muted-foreground">{shown}</span>;
}

/** New schedule, or Edit: the New agent form's fields for an agent with no
 * instrument, plus When. */
function ScheduleForm({ row, onClose, onSaved }: { row: Schedule | null; onClose: () => void; onSaved: () => void }) {
  const [name, setName] = useState(row?.name ?? "");
  const [goal, setGoal] = useState(row?.goal ?? "");
  const [budget, setBudget] = useState(row ? String(row.budget_usd) : "");
  const [when, setWhen] = useState<When>(row?.when ?? DEFAULT_WHEN);
  const [given, setGiven] = useState<Given>(row?.settings ?? {});
  const save = useMutation({
    mutationFn: () =>
      api(row ? `/hub/schedules/${row.id}` : "/hub/schedules", {
        method: row ? "PUT" : "POST",
        body: JSON.stringify({
          name: name.trim(),
          goal: goal.trim(),
          budget_usd: budget.trim(),
          when,
          settings: given,
        }),
      }),
    onSuccess: () => {
      onSaved();
      onClose();
    },
  });
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent title={row ? "Edit schedule" : "New schedule"} className="w-[min(640px,calc(100vw-32px))]">
        <div className="flex flex-col gap-3 px-4 py-3.5">
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            <Field label="Name" wide>
              <input value={name} onChange={(event) => setName(event.target.value)} className={FIELD} />
            </Field>
            <Field label="Goal" wide>
              <textarea
                value={goal}
                onChange={(event) => setGoal(event.target.value)}
                placeholder="What the agent should do each run"
                rows={4}
                className={cn(FIELD, "min-h-20 resize-y leading-snug")}
              />
            </Field>
          </div>
          <div className="flex flex-col gap-1 text-xs text-muted-foreground">
            When
            <WhenFields value={when} onChange={setWhen} />
            <NextRuns when={when} />
          </div>
          <Field label="Budget per run ($)">
            <input
              value={budget}
              onChange={(event) => setBudget(event.target.value)}
              inputMode="decimal"
              className={cn(FIELD, "w-28")}
            />
          </Field>
          <GivenFields value={given} onChange={setGiven} />
          {save.error && <p className="m-0 text-[13px] text-destructive">{(save.error as Error).message}</p>}
          <div className="flex justify-end gap-2.5">
            <Button onClick={onClose}>Cancel</Button>
            <Button variant="primary" disabled={save.isPending} onClick={() => save.mutate()}>
              {save.isPending ? "Saving…" : "Save"}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
