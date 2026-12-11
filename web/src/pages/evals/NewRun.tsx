import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { clock } from "@/lib/format";
import { ACCENT_COLOR } from "@/lib/tokens";
import { Choice } from "@/pages/Events";
import { useSets } from "./cases/Sets";
import { Bar, SELECT, call, enc } from "./ui";

// New run: a pinned case set run under some models and ablations, started
// from the page. The server runs the same `evals matrix` command a person
// would type, into a new folder in the listed `runs` folder; the agent finds
// its key as it does from a terminal. The dialog says the runs and the most
// they can spend before Start, and the Runs tab shows the run as it fills.

interface Ask {
  set: string;
  models: string[];
  ablations: string[];
  repeats: number;
  budget_usd: number;
  label: string;
}

interface Plan {
  cases: number;
  runs: number;
  most_usd: number;
  out: string;
  refused: string | null;
}

export interface Launched {
  name: string;
  state: string;
  finished: number;
  runs: number;
  most_usd: number;
  started: string;
  said: string;
}

const LAUNCH_KEY = ["evals-launch"];

export function useLaunches() {
  return useQuery({
    queryKey: LAUNCH_KEY,
    queryFn: () =>
      call<{ running: Launched[]; models: string[] }>("/evals/launch"),
    refetchInterval: 5000,
  });
}

const flip = (list: string[], value: string) =>
  list.includes(value) ? list.filter((v) => v !== value) : [...list, value];

const money = (usd: number) => `$${usd.toFixed(usd < 10 ? 2 : 0)}`;

/** A labelled block of the dialog. */
function Field({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-[12px] text-muted-foreground">{label}</span>
      {children}
    </div>
  );
}

const INPUT =
  "w-full rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground placeholder:text-muted-foreground";

export function NewRun({ open, close }: { open: boolean; close: () => void }) {
  const client = useQueryClient();
  const sets = useSets();
  const launches = useLaunches();
  const ablations = useQuery({
    queryKey: ["evals-ablations"],
    enabled: open,
    queryFn: () =>
      call<{ ablations: { name: string; description: string }[] }>(
        "/evals/ablations",
      ),
  });
  const [ask, setAsk] = useState<Ask>({
    set: "",
    models: ["opus"],
    ablations: [],
    repeats: 0,
    budget_usd: 0,
    label: "",
  });
  const [confirming, setConfirming] = useState(false);
  const change = (part: Partial<Ask>) => {
    setConfirming(false);
    setAsk((a) => ({ ...a, ...part }));
  };
  const firstSet = sets.data?.sets[0]?.name ?? "";
  useEffect(() => {
    if (!ask.set && firstSet) change({ set: firstSet });
  }, [ask.set, firstSet]);
  const plan = useQuery({
    queryKey: ["evals-launch-plan", ask],
    enabled: open && !!ask.set,
    retry: false,
    queryFn: () => call<Plan>("/evals/launch/plan", ask),
  });
  const start = useMutation({
    mutationFn: () => call<Plan>("/evals/launch/start", ask),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: LAUNCH_KEY });
      await client.invalidateQueries({ queryKey: ["evals-all-runs"] });
      setConfirming(false);
      close();
    },
  });
  const p = plan.data;
  const why = plan.error?.message ?? p?.refused ?? start.error?.message;
  return (
    <Dialog open={open} onOpenChange={(o) => !o && close()}>
      {open && (
        <DialogContent
          title="New run"
          className="w-[min(480px,calc(100vw-32px))]"
        >
          {confirming && p ? (
            <Confirm
              plan={p}
              ask={ask}
              back={() => setConfirming(false)}
              start={() => start.mutate()}
              starting={start.isPending}
              error={start.error?.message}
            />
          ) : (
            <div className="flex flex-col gap-3 p-4 text-[13px]">
              <Field label="Cases">
                <select
                  value={ask.set}
                  onChange={(e) => change({ set: e.target.value })}
                  className={SELECT}
                >
                  {(sets.data?.sets ?? []).map((s) => (
                    <option key={s.name} value={s.name}>
                      {s.name} · {s.cases.length} cases
                    </option>
                  ))}
                </select>
              </Field>
              <div className="grid grid-cols-2 gap-3">
                <Field label="Models">
                  <div className="flex flex-col">
                    {(launches.data?.models ?? ["opus", "sonnet"]).map((m) => (
                      <Choice
                        key={m}
                        on={ask.models.includes(m)}
                        label={m}
                        toggle={() => change({ models: flip(ask.models, m) })}
                      />
                    ))}
                  </div>
                </Field>
                <Field label="Ablations">
                  <div className="flex max-h-40 flex-col overflow-auto">
                    {(ablations.data?.ablations ?? []).map((a) => (
                      <Choice
                        key={a.name}
                        on={ask.ablations.includes(a.name)}
                        label={a.name}
                        toggle={() =>
                          change({ ablations: flip(ask.ablations, a.name) })
                        }
                      />
                    ))}
                  </div>
                </Field>
              </div>
              <div className="grid grid-cols-3 gap-3">
                <Field label="Repeats">
                  <input
                    type="number"
                    min={1}
                    value={ask.repeats || ""}
                    placeholder="3"
                    onChange={(e) =>
                      change({ repeats: Number(e.target.value) })
                    }
                    className={INPUT}
                  />
                </Field>
                <Field label="Cap per run ($)">
                  <input
                    type="number"
                    min={0}
                    step={0.5}
                    value={ask.budget_usd || ""}
                    placeholder="1"
                    onChange={(e) =>
                      change({ budget_usd: Number(e.target.value) })
                    }
                    className={INPUT}
                  />
                </Field>
                <Field label="Name">
                  <input
                    value={ask.label}
                    placeholder={
                      ask.label ? "" : (p?.out.split(/[\\/]/).pop() ?? "")
                    }
                    onChange={(e) => change({ label: e.target.value })}
                    className={INPUT}
                  />
                </Field>
              </div>
              <p className="m-0 min-h-[2.6em] text-[12px] text-muted-foreground">
                {why ? (
                  <span className="text-destructive">{why}</span>
                ) : p ? (
                  <>
                    {p.cases} cases, {p.runs} runs, at most {money(p.most_usd)}
                    <br />
                    Into {p.out}
                  </>
                ) : null}
              </p>
              <div className="flex justify-end gap-1.5">
                <Button variant="ghost" onClick={close}>
                  Cancel
                </Button>
                <Button
                  variant="primary"
                  disabled={!p || !!p.refused || start.isPending}
                  onClick={() => setConfirming(true)}
                >
                  {p ? `Start ${p.runs} runs` : "Start"}
                </Button>
              </div>
            </div>
          )}
        </DialogContent>
      )}
    </Dialog>
  );
}

/** The step before anything runs: what starts and the most it can spend. */
function Confirm({
  plan: p,
  ask,
  back,
  start,
  starting,
  error,
}: {
  plan: Plan;
  ask: Ask;
  back: () => void;
  start: () => void;
  starting: boolean;
  error?: string;
}) {
  const columns = ask.ablations.length
    ? ask.ablations.join(", ")
    : "the base playbook";
  return (
    <div className="flex flex-col gap-3 p-4 text-[13px]">
      <p className="m-0 text-foreground">
        Start {p.runs} runs? They can spend at most {money(p.most_usd)} on this
        computer's API key.
      </p>
      <p className="m-0 text-[12px] text-muted-foreground">
        {p.cases} cases from {ask.set}, on {ask.models.join(" and ")} with{" "}
        {columns}, {ask.repeats || 3} repeats each.
      </p>
      {error && <p className="m-0 text-[12px] text-destructive">{error}</p>}
      <div className="flex justify-end gap-1.5 pt-1">
        <Button variant="ghost" onClick={back}>
          Back
        </Button>
        <Button variant="primary" onClick={start} disabled={starting}>
          Start {p.runs} runs
        </Button>
      </div>
    </div>
  );
}

/** The runs started from this page that still run, each with its progress
 * and Stop. Nothing when none run. */
export function Running() {
  const client = useQueryClient();
  const launches = useLaunches();
  const stop = useMutation({
    mutationFn: (name: string) => call(`/evals/launch/${enc(name)}/stop`, {}),
    onSuccess: () => client.invalidateQueries({ queryKey: LAUNCH_KEY }),
  });
  const running = launches.data?.running ?? [];
  if (!running.length) return null;
  return (
    <div className="flex flex-col border-y border-border px-4 py-1.5">
      {running.map((r) => (
        <div
          key={r.name}
          className="flex items-center gap-3 py-1 text-[12.5px]"
          title={r.said}
        >
          <span className="w-48 truncate text-foreground">{r.name}</span>
          <span className="flex w-40">
            <Bar
              fraction={r.runs ? r.finished / r.runs : 0}
              colour={ACCENT_COLOR}
            />
          </span>
          <span className="tabular-nums text-muted-foreground">
            {r.finished} of {r.runs} runs · started {clock(r.started, true)}
          </span>
          <span className="min-w-0 flex-1 truncate text-muted-foreground">
            {r.said}
          </span>
          <Button
            variant="ghost"
            onClick={() => stop.mutate(r.name)}
            disabled={stop.isPending}
          >
            Stop
          </Button>
        </div>
      ))}
    </div>
  );
}
