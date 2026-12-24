import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { duration } from "@/lib/format";
import { ACCENT_COLOR } from "@/lib/tokens";
import { cn } from "@/lib/utils";
import { Popup } from "@/components/ui/popup";
import { Choice } from "@/pages/Events";
import { ChevronDown } from "lucide-react";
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
  jobs: number;
  timeout_min: number;
  effort: string;
  drafts: boolean;
  label: string;
}

interface Plan {
  cases: number;
  left_out: number;
  runs: number;
  most_usd: number;
  out: string;
  refused: string | null;
}

export interface Launched {
  name: string;
  out: string;
  state: string;
  finished: number;
  runs: number;
  most_usd: number;
  started: string;
  said: string;
  spent_usd: number;
  api_errors: number;
  left_s: number | null;
  now: { case: string; column: string; repeat: number; for_s: number }[];
}

const LAUNCH_KEY = ["evals-launch"];

export function useLaunches() {
  return useQuery({
    queryKey: LAUNCH_KEY,
    queryFn: () =>
      call<{ running: Launched[]; models: string[]; efforts: string[]; timeout_min: number }>("/evals/launch"),
    refetchInterval: 5000,
  });
}

const flip = (list: string[], value: string) =>
  list.includes(value) ? list.filter((v) => v !== value) : [...list, value];

// a model by its name without the family prefix
const short = (model: string) => model.replace(/^claude-/, "");

const money = (usd: number) => `$${usd.toFixed(usd < 10 ? 2 : 0)}`;

/** A labelled block of the dialog. */
function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-[12px] text-muted-foreground">{label}</span>
      {children}
    </div>
  );
}

const INPUT =
  "w-full rounded border border-input bg-background px-2 py-1.5 text-[13px] text-foreground placeholder:text-muted-foreground";

export function NewRun({ open, close }: { open: boolean; close: () => void }) {
  const client = useQueryClient();
  const sets = useSets();
  const launches = useLaunches();
  const ablations = useQuery({
    queryKey: ["evals-ablations"],
    enabled: open,
    queryFn: () => call<{ ablations: { name: string; description: string }[] }>("/evals/ablations"),
  });
  const [ask, setAsk] = useState<Ask>({
    set: "",
    models: [],
    ablations: [],
    repeats: 0,
    budget_usd: 0,
    jobs: 0,
    timeout_min: 0,
    effort: "",
    drafts: false,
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
    enabled: open && !!ask.set && ask.models.length > 0 && ask.ablations.length > 0,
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
        <DialogContent title="New run">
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
            <div className="flex flex-col gap-6 p-6 text-[13px]">
              <div className="grid grid-cols-4 gap-x-5 gap-y-4">
                <Field label="Cases">
                  <select
                    value={ask.set}
                    onChange={(e) => change({ set: e.target.value })}
                    className={cn(SELECT, "w-full py-1.5")}
                  >
                    {(sets.data?.sets ?? []).map((s) => (
                      <option key={s.name} value={s.name}>
                        {s.name} · {s.cases.length} cases
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label="Models">
                  <Pick
                    label="Models"
                    options={launches.data?.models ?? []}
                    show={short}
                    chosen={ask.models}
                    toggle={(m) => change({ models: flip(ask.models, m) })}
                  />
                </Field>
                <Field label="Effort">
                  <select
                    value={ask.effort}
                    onChange={(e) => change({ effort: e.target.value })}
                    className={cn(SELECT, "w-full py-1.5")}
                  >
                    <option value="">Default</option>
                    {(launches.data?.efforts ?? []).map((e) => (
                      <option key={e} value={e}>
                        {e}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label="Ablations">
                  <Pick
                    label="Ablations"
                    options={(ablations.data?.ablations ?? []).map((a) => a.name)}
                    chosen={ask.ablations}
                    toggle={(a) => change({ ablations: flip(ask.ablations, a) })}
                  />
                </Field>
                <Field label="Repeats">
                  <input
                    type="number"
                    min={1}
                    value={ask.repeats || ""}
                    placeholder="3"
                    onChange={(e) => change({ repeats: Number(e.target.value) })}
                    className={INPUT}
                  />
                </Field>
                <Field label="At once">
                  <input
                    type="number"
                    min={1}
                    max={8}
                    value={ask.jobs || ""}
                    placeholder="1"
                    onChange={(e) => change({ jobs: Number(e.target.value) })}
                    className={INPUT}
                  />
                </Field>
                <Field label="Cap per run ($)">
                  <input
                    type="number"
                    min={0}
                    step={0.5}
                    value={ask.budget_usd || ""}
                    placeholder="3"
                    onChange={(e) => change({ budget_usd: Number(e.target.value) })}
                    className={INPUT}
                  />
                </Field>
                <Field label="Time limit per run (min)">
                  <input
                    type="number"
                    min={1}
                    step={5}
                    value={ask.timeout_min || ""}
                    placeholder={String(launches.data?.timeout_min ?? "")}
                    onChange={(e) => change({ timeout_min: Number(e.target.value) })}
                    className={INPUT}
                  />
                </Field>
                <Field label="Name">
                  <input
                    value={ask.label}
                    placeholder={ask.label ? "" : (p?.out.split(/[\\/]/).pop() ?? "")}
                    onChange={(e) => change({ label: e.target.value })}
                    className={INPUT}
                  />
                </Field>
              </div>
              <label className="-mt-2 flex items-center gap-1.5 text-muted-foreground">
                <input type="checkbox" checked={ask.drafts} onChange={(e) => change({ drafts: e.target.checked })} />
                Include draft cases (else only ready ones run): scored once their keys are marked
              </label>
              <Matrix ask={ask} plan={p} />
              <div className="flex items-center gap-1.5">
                <span className="min-w-0 flex-1 truncate text-[12px] text-muted-foreground">
                  {why ? (
                    <span className="text-destructive">{why}</span>
                  ) : p ? (
                    <>
                      {p.runs} runs, at most {money(p.most_usd)}
                      {p.left_out > 0 && ` · ${p.left_out} drafts left out`} · into {p.out}
                    </>
                  ) : (
                    "Pick models and ablations"
                  )}
                </span>
                <Button variant="ghost" onClick={close}>
                  Cancel
                </Button>
                <Button
                  variant="primary"
                  disabled={!p || !!p.refused || !ask.ablations.length || start.isPending}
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

/** A setting that takes several of its options: the chosen ones on the
 * button, the options with a tick in its panel. */
function Pick({
  label,
  options,
  chosen,
  toggle,
  show = (o) => o,
}: {
  label: string;
  options: string[];
  chosen: string[];
  toggle: (name: string) => void;
  show?: (option: string) => string;
}) {
  return (
    <Popup
      label={label}
      side="below"
      className="top-[calc(100%+4px)] bottom-auto w-full min-w-48"
      trigger={(open, flipOpen) => (
        <button
          className={cn(SELECT, "flex w-full items-center gap-1 py-1.5 text-left")}
          aria-haspopup="menu"
          aria-expanded={open}
          onClick={flipOpen}
        >
          <span className={cn("min-w-0 flex-1 truncate", !chosen.length && "text-muted-foreground")}>
            {chosen.length ? chosen.map(show).join(", ") : "None"}
          </span>
          <ChevronDown size={14} className="text-muted-foreground" />
        </button>
      )}
    >
      {() => (
        <div role="menu" className="flex flex-col">
          {options.map((o) => (
            <Choice key={o} on={chosen.includes(o)} label={show(o)} toggle={() => toggle(o)} />
          ))}
        </div>
      )}
    </Popup>
  );
}

/** What the settings run, read only: the chosen models down the side, the
 * chosen ablations across the top, and in each cell its runs and the most
 * it can spend. */
function Matrix({ ask, plan: p }: { ask: Ask; plan?: Plan }) {
  const cells = ask.models.length * ask.ablations.length;
  if (!cells) return null;
  return (
    <Field label="What runs">
      <table className="w-full table-fixed border-collapse text-[13px]">
        <thead>
          <tr className="text-[12px] text-muted-foreground">
            <th className="w-24" />
            {ask.ablations.map((a) => (
              <th key={a} className="truncate px-2 pb-1 text-left font-normal">
                {a}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ask.models.map((m) => (
            <tr key={m} className="border-t border-border">
              <th className="py-3 pr-2 text-left font-normal text-muted-foreground">{short(m)}</th>
              {ask.ablations.map((a) => (
                <td key={a} className="px-2 py-3 tabular-nums">
                  {p ? (
                    <>
                      {p.runs / cells} runs <span className="text-muted-foreground">· {money(p.most_usd / cells)}</span>
                    </>
                  ) : null}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </Field>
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
  const columns = ask.ablations.length ? ask.ablations.join(", ") : "the base playbook";
  return (
    <div className="flex flex-col gap-4 p-6 text-[13px]">
      <p className="m-0 text-foreground">
        Start {p.runs} runs? They can spend at most {money(p.most_usd)} on this computer's API key.
      </p>
      <p className="m-0 text-[12px] text-muted-foreground">
        {p.cases} cases from {ask.set}
        {p.left_out > 0 ? ` (${p.left_out} drafts left out)` : ""}, on {ask.models.map(short).join(" and ")}
        {ask.effort ? ` at ${ask.effort} effort` : ""} with {columns}, {ask.repeats || 3} repeats each, {ask.jobs || 1}{" "}
        at once{ask.timeout_min ? `, at most ${ask.timeout_min} min each` : ""}
        {ask.drafts ? ", draft cases included" : ""}.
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

/** The runs started from this page that still run: each with its progress,
 * spend, time left and the runs going now, and Stop. *only* keeps the one in
 * that folder (a run's own page); *open* opens a run's page from its name.
 * Nothing when none run. */
export function Running({ only, open }: { only?: string; open?: (name: string) => void }) {
  const client = useQueryClient();
  const launches = useLaunches();
  const stop = useMutation({
    mutationFn: (name: string) => call(`/evals/launch/${enc(name)}/stop`, {}),
    onSuccess: () => client.invalidateQueries({ queryKey: LAUNCH_KEY }),
  });
  const running = (launches.data?.running ?? []).filter((r) => !only || r.name === only);
  if (!running.length) return null;
  return (
    <div className={cn("flex flex-col gap-3", !only && "px-4 pt-2")}>
      {running.map((r) => (
        <div key={r.name} className="rounded-md border border-border px-4 py-2.5 text-[13px]">
          <div className="flex items-center gap-4">
            {open ? (
              <button
                type="button"
                onClick={() => open(r.name)}
                className="w-56 cursor-pointer truncate border-0 bg-transparent p-0 text-left text-link"
                title="Open the run"
              >
                {r.name}
              </button>
            ) : (
              <span className="w-56 truncate">Running</span>
            )}
            <span className="flex w-48">
              <Bar fraction={r.runs ? r.finished / r.runs : 0} colour={ACCENT_COLOR} />
            </span>
            <span className="tabular-nums text-muted-foreground" title={r.said}>
              {r.finished} of {r.runs} · ${r.spent_usd.toFixed(0)} so far
              {r.left_s != null && ` · about ${duration(r.left_s)} left`}
            </span>
            {r.api_errors > 0 && (
              <span className="text-[var(--fibsem-warn-color)]">
                {r.api_errors} api error{r.api_errors > 1 ? "s" : ""}
              </span>
            )}
            <Button className="ml-auto" variant="ghost" onClick={() => stop.mutate(r.name)} disabled={stop.isPending}>
              Stop
            </Button>
          </div>
          {r.now.length > 0 && (
            <table className="mt-1.5 w-full border-collapse">
              <thead>
                <tr className="text-[12px] text-muted-foreground">
                  <th className="py-1 text-left font-normal">Now</th>
                  <th className="py-1 text-left font-normal">Ablation</th>
                  <th className="py-1 text-left font-normal">Repeat</th>
                  <th className="py-1 text-right font-normal">Running for</th>
                </tr>
              </thead>
              <tbody>
                {r.now.map((n) => (
                  <tr key={`${n.column}/${n.case}/${n.repeat}`} className="border-t border-border">
                    <td className="py-1 font-mono text-[12px]">{n.case}</td>
                    <td className="py-1">{n.column}</td>
                    <td className="py-1">r{n.repeat}</td>
                    <td className="py-1 text-right tabular-nums">{Math.floor(n.for_s / 60)} min</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      ))}
    </div>
  );
}
