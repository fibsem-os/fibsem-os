import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { duration } from "@/lib/format";
import { cn } from "@/lib/utils";
import { AblationsView } from "@/pages/evals/Ablations";
import { NewRun, Running } from "@/pages/evals/NewRun";
import { call, Filter, fraction, percent, SELECT, SearchBox } from "@/pages/evals/ui";
import { ACCENT_COLOR } from "@/lib/tokens";
import { Tabs } from "@/components/ui/tabs";

// Runs: every eval run under the runs folder, across folders and matrices,
// scored on the keys as they are now (`python -m fibsem.ai.evals serve RUNS`).
// All runs lists them; ticked runs open in Compare, pooled by setup; Over
// time follows one setup across runs and commits; Ablations are the playbook
// changes runs compare. A run or a case opens in the review the caller draws.

interface Setup {
  model: string;
  effort: string | null;
  ablation: string | null;
  playbook: string | null;
  commit: string | null;
}

interface TaskHits {
  task: string | null;
  tier: string;
  runs: number;
  hits: number;
}

interface SetupRuns {
  setup: Setup;
  runs: number;
  hits: number;
  key_changed: number;
  spent_usd: number;
  seconds: number;
  tasks: TaskHits[];
}

export interface EvalRun {
  id: string;
  folder: string;
  label: string;
  kind: string;
  started: string | null;
  cases: string[];
  repeats: number | null;
  setups: SetupRuns[];
  runs: number;
  hits: number;
  spent_usd: number;
  seconds: number;
  key_changed: number;
  commits: string[];
  tiers: string[];
}

interface Point {
  label: string;
  started: string | null;
  commit: string | null;
  runs: number;
  hits: number;
  tasks: TaskHits[];
}

const SUBTABS = ["All runs", "Compare", "Over time", "Ablations"] as const;
type Subtab = (typeof SUBTABS)[number];

const day = (date: string | null) => (date ? date.slice(0, 10) : "–");
const rate = (hits: number, runs: number) => (runs ? hits / runs : null);

/** What opens in the review: a run, maybe one case, and the runs it was
 * compared with. */
export interface ReviewTarget {
  run: EvalRun;
  caseId?: string;
  also: EvalRun[];
  back: () => void;
}

/** The Runs page: its sub-tabs, and a run's review as the caller draws it. */
export function RunsView({ review }: { review: (target: ReviewTarget) => ReactNode }) {
  const [tab, setTab] = useState<Subtab>("All runs");
  const [compared, setCompared] = useState<EvalRun[]>([]);
  const [open, setOpen] = useState<Omit<ReviewTarget, "back"> | null>(null);
  if (open) return <>{review({ ...open, back: () => setOpen(null) })}</>;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <Tabs label="Runs" items={SUBTABS} value={tab} onChange={setTab} rule className="px-4" />
      {tab === "All runs" && (
        <AllRuns
          compare={(runs) => {
            setCompared(runs);
            setTab("Compare");
          }}
          open={(run) => setOpen({ run, also: [] })}
        />
      )}
      {tab === "Compare" && (
        <Compare
          runs={compared}
          open={(run, caseId) =>
            setOpen({
              run,
              caseId,
              also: compared.filter((r) => r.id !== run.id),
            })
          }
        />
      )}
      {tab === "Over time" && <OverTime />}
      {tab === "Ablations" && <AblationsView />}
    </div>
  );
}

function useRuns() {
  return useQuery({
    queryKey: ["evals-all-runs"],
    queryFn: () => call<{ runs: EvalRun[] }>("/evals/all-runs"),
  });
}

const setupText = (s: Setup) => [s.model, s.effort, s.ablation, s.playbook].filter(Boolean).join(" ");

function AllRuns({ compare, open }: { compare: (runs: EvalRun[]) => void; open: (run: EvalRun) => void }) {
  const runs = useRuns();
  const all = runs.data?.runs ?? [];
  const [text, setText] = useState("");
  const [tier, setTier] = useState("");
  const [model, setModel] = useState("");
  const [ticked, setTicked] = useState<string[]>([]);
  const [starting, setStarting] = useState(false);
  const shown = all.filter(
    (r) =>
      (!tier || r.tiers.includes(tier)) &&
      (!model || r.setups.some((s) => s.setup.model === model)) &&
      (!text || `${r.label} ${r.folder} ${r.cases.join(" ")}`.toLowerCase().includes(text.toLowerCase())),
  );
  const chosen = all.filter((r) => ticked.includes(r.id));
  const setups = new Set(chosen.flatMap((r) => r.setups.map((s) => setupText(s.setup)))).size;
  const tick = (id: string) => setTicked((t) => (t.includes(id) ? t.filter((x) => x !== id) : [...t, id]));
  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-auto">
      <header className="flex flex-wrap items-center gap-2 px-4 py-3">
        <SearchBox value={text} set={setText} label="Search runs" className="w-48" />
        <Filter label="Tier" value={tier} options={[...new Set(all.flatMap((r) => r.tiers))].sort()} set={setTier} />
        <Filter
          label="Model"
          value={model}
          options={[...new Set(all.flatMap((r) => r.setups.map((s) => s.setup.model)))].sort()}
          set={setModel}
        />
        <span className="ml-auto text-[12px] text-muted-foreground">
          {chosen.length ? `${chosen.length} runs ticked · ${setups} setups` : `${shown.length} of ${all.length} runs`}
        </span>
        <Button disabled={!chosen.length} onClick={() => compare(chosen)}>
          Compare runs
        </Button>
        <Button variant="primary" onClick={() => setStarting(true)}>
          New run
        </Button>
        <NewRun open={starting} close={() => setStarting(false)} />
      </header>
      <Running
        open={(name) => {
          const run = all.find((r) => r.folder === name);
          if (run) open(run);
        }}
      />
      {runs.isError && (
        <p className="px-4 text-[13px] text-destructive">
          No eval server here. Start it with: python -m fibsem.ai.evals serve
        </p>
      )}
      {runs.data && all.length === 0 && (
        <p className="px-4 text-[13px] text-muted-foreground">
          No runs yet: add a runs folder under Folders (top right).
        </p>
      )}
      {shown.length > 0 && (
        <table className="mx-4 border-collapse text-[13px]">
          <thead>
            <tr className="text-left text-[12px] text-muted-foreground">
              <th className="w-6" />
              <th className="py-1 pr-3 font-normal">Date</th>
              <th className="py-1 pr-3 font-normal">Label</th>
              <th className="py-1 pr-3 text-right font-normal">Cases</th>
              <th className="py-1 pr-3 text-right font-normal">Setups</th>
              <th className="py-1 pr-3 text-right font-normal">Repeats</th>
              <th className="py-1 pr-3 font-normal">Commit</th>
              <th className="py-1 pr-3 text-right font-normal">Pass</th>
              <th className="py-1 pr-3 text-right font-normal">Cost</th>
              <th className="py-1 pr-3 text-right font-normal">Time</th>
              <th className="py-1 font-normal" />
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.id} onClick={() => open(r)} className="cursor-pointer border-t border-border hover:bg-accent">
                <td className="py-1.5" onClick={(e) => e.stopPropagation()}>
                  <input
                    type="checkbox"
                    aria-label={`Tick ${r.label}`}
                    checked={ticked.includes(r.id)}
                    onChange={() => tick(r.id)}
                  />
                </td>
                <td className="py-1.5 pr-3 tabular-nums">{day(r.started)}</td>
                <td className="py-1.5 pr-3">
                  {r.label}
                  {r.label !== r.folder && <span className="ml-1.5 text-[11px] text-muted-foreground">{r.folder}</span>}
                </td>
                <td className="py-1.5 pr-3 text-right tabular-nums">{r.cases.length}</td>
                <td
                  className="py-1.5 pr-3 text-right tabular-nums"
                  title={r.setups.map((s) => setupText(s.setup)).join("\n")}
                >
                  {r.setups.length}
                </td>
                <td className="py-1.5 pr-3 text-right tabular-nums">{r.repeats ?? "–"}</td>
                <td className="py-1.5 pr-3 font-mono text-[12px]">{r.commits.length === 1 ? r.commits[0] : "mixed"}</td>
                <td className="py-1.5 pr-3 text-right tabular-nums">
                  {percent(rate(r.hits, r.runs))}
                  <span className="ml-1 text-[11px] text-muted-foreground">{fraction(r.hits, r.runs)}</span>
                </td>
                <td className="py-1.5 pr-3 text-right tabular-nums">${r.spent_usd.toFixed(2)}</td>
                <td className="py-1.5 pr-3 text-right tabular-nums">{duration(r.seconds)}</td>
                <td className="py-1.5 text-[11px] text-[var(--fibsem-warn-color)]" onClick={(e) => e.stopPropagation()}>
                  {r.key_changed > 0 && <SaveRescored run={r.id} count={r.key_changed} />}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="px-4 py-3 text-[12px] text-muted-foreground">
        Pass is on the keys as they are now. Rescored: a key changed after the run, so its saved answers were scored
        again; Save writes those scores into the run's results, keeping the old ones beside them.
      </p>
    </div>
  );
}

function OverTime() {
  const trend = useQuery({
    queryKey: ["evals-over-time"],
    queryFn: () => call<{ setups: Record<string, Point[]> }>("/evals/all-runs/over-time"),
  });
  const setups = Object.keys(trend.data?.setups ?? {}).sort();
  const [setup, setSetup] = useState("");
  const [tier, setTier] = useState("");
  useEffect(() => {
    if (!setup && setups.length) setSetup(setups[0]);
  }, [setup, setups]);
  const points = useMemo(() => {
    const raw = trend.data?.setups[setup] ?? [];
    if (!tier) return raw;
    return raw
      .map((p) => {
        const tasks = p.tasks.filter((t) => t.tier === tier);
        return {
          ...p,
          tasks,
          runs: tasks.reduce((n, t) => n + t.runs, 0),
          hits: tasks.reduce((n, t) => n + t.hits, 0),
        };
      })
      .filter((p) => p.runs > 0);
  }, [trend.data, setup, tier]);
  const tiers = [...new Set((trend.data?.setups[setup] ?? []).flatMap((p) => p.tasks.map((t) => t.tier)))].sort();
  const tasks = [...new Set(points.flatMap((p) => p.tasks.map((t) => t.task ?? "?")))].sort();
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-auto p-4">
      <header className="flex flex-wrap items-center gap-2">
        <span className="text-[13px] text-muted-foreground">Setup</span>
        <select aria-label="Setup" value={setup} onChange={(e) => setSetup(e.target.value)} className={SELECT}>
          {setups.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <Filter label="Tier" value={tier} options={tiers} set={setTier} />
      </header>
      {trend.data && setups.length === 0 && <p className="text-[13px] text-muted-foreground">No runs yet.</p>}
      {points.length > 0 && <PassPlot points={points} />}
      {points.length > 0 && (
        <table className="border-collapse text-[13px]">
          <thead>
            <tr className="text-left text-[12px] text-muted-foreground">
              <th className="py-1 pr-3 font-normal">Task</th>
              {points.map((p, n) => (
                <th key={n} className="py-1 pr-3 text-right font-normal" title={p.label}>
                  {day(p.started)}
                  <div className="font-mono text-[11px]">{p.commit ?? "?"}</div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {tasks.map((task) => (
              <tr key={task} className="border-t border-border">
                <td className="py-1 pr-3">{task}</td>
                {points.map((p, n) => {
                  const rows = p.tasks.filter((t) => (t.task ?? "?") === task);
                  const runs = rows.reduce((s, t) => s + t.runs, 0);
                  const hits = rows.reduce((s, t) => s + t.hits, 0);
                  return (
                    <td key={n} className="py-1 pr-3 text-right tabular-nums">
                      {runs ? fraction(hits, runs) : "–"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

/** Pass rate per run, oldest left, as a line. */
function PassPlot({ points }: { points: Point[] }) {
  const W = 720;
  const H = 200;
  const pad = { l: 40, r: 16, t: 12, b: 28 };
  const x = (n: number) =>
    pad.l + (points.length === 1 ? (W - pad.l - pad.r) / 2 : (n * (W - pad.l - pad.r)) / (points.length - 1));
  const y = (v: number) => pad.t + (1 - v) * (H - pad.t - pad.b);
  const values = points.map((p) => rate(p.hits, p.runs) ?? 0);
  return (
    <figure className="m-0">
      <figcaption className="mb-1 text-[12px] text-muted-foreground">Pass rate per run</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-[720px]" role="img" aria-label="Pass rate per run">
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={pad.l} x2={W - pad.r} y1={y(v)} y2={y(v)} stroke="currentColor" className="text-border" />
            <text
              x={pad.l - 6}
              y={y(v) + 4}
              textAnchor="end"
              fontSize="11"
              fill="currentColor"
              className="text-muted-foreground"
            >
              {Math.round(v * 100)}%
            </text>
          </g>
        ))}
        <polyline
          points={values.map((v, n) => `${x(n)},${y(v)}`).join(" ")}
          fill="none"
          stroke={ACCENT_COLOR}
          strokeWidth="2"
        />
        {values.map((v, n) => (
          <g key={n}>
            <circle cx={x(n)} cy={y(v)} r="4" fill={ACCENT_COLOR}>
              <title>
                {points[n].label}: {fraction(points[n].hits, points[n].runs)}
              </title>
            </circle>
            <text
              x={x(n)}
              y={H - 8}
              textAnchor="middle"
              fontSize="11"
              fill="currentColor"
              className="text-muted-foreground"
            >
              {day(points[n].started).slice(5)}
            </text>
          </g>
        ))}
      </svg>
    </figure>
  );
}

interface CompareCase {
  case: string;
  task: string | null;
  tier: string;
  repeats: {
    run: string;
    repeat: number;
    hit: boolean;
    key_changed: boolean;
  }[];
}

interface CompareSetup {
  name: string;
  setup: Setup;
  runs: number;
  spent_per_case_usd: number;
  seconds_per_run: number;
  tasks: TaskHits[];
  cases: CompareCase[];
}

// A difference from the baseline's pass rate this big (in %) is coloured.
const BIG = 25;
const rowKey = (t: { task: string | null; tier: string }) => `${t.task ?? "?"} · ${t.tier}`;

/** The ticked runs pooled by setup: a task's hits per setup, the first
 * setup the baseline; a cell opens its cases, a case its review. */
function Compare({ runs, open }: { runs: EvalRun[]; open: (run: EvalRun, caseId: string) => void }) {
  const ids = runs.map((r) => r.id).join(",");
  const found = useQuery({
    queryKey: ["evals-compare", ids],
    queryFn: () =>
      call<{ setups: CompareSetup[]; commits: string[] }>(`/evals/all-runs/compare?ids=${encodeURIComponent(ids)}`),
    enabled: runs.length > 0,
  });
  const [tier, setTier] = useState("");
  const [picked, setPicked] = useState<{ setup: string; row: string } | null>(null);
  const [baseName, setBaseName] = useState<string | null>(null);
  if (!runs.length)
    return <p className="p-4 text-[13px] text-muted-foreground">Tick runs on All runs, then Compare runs.</p>;
  const foundSetups = found.data?.setups ?? [];
  // The baseline is shown first; any other column's name makes it the baseline.
  const setups = [...foundSetups.filter((s) => s.name === baseName), ...foundSetups.filter((s) => s.name !== baseName)];
  const tiers = [...new Set(setups.flatMap((s) => s.tasks.map((t) => t.tier)))].sort();
  const rows = [...new Set(setups.flatMap((s) => s.tasks.filter((t) => !tier || t.tier === tier).map(rowKey)))].sort();
  const hitsOf = (s: CompareSetup, row: string) => s.tasks.find((t) => rowKey(t) === row);
  const base = setups[0];
  const chosen = picked && setups.find((s) => s.name === picked.setup);
  const caseCount = new Set(setups.flatMap((s) => s.cases.map((c) => c.case))).size;
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-auto p-4">
      <header className="flex flex-wrap items-center gap-2 text-[13px]">
        <Filter label="Tier" value={tier} options={tiers} set={setTier} />
        <span className="text-muted-foreground">
          {runs.length} runs · {caseCount} cases · pooled by setup
        </span>
      </header>
      {found.data && found.data.commits.length > 1 && (
        <p className="m-0 text-[13px] text-[var(--fibsem-warn-color)]">
          The setups ran on different commits ({found.data.commits.join(", ")}
          ): a difference may come from the code, not the setup.
        </p>
      )}
      {setups.length > 0 && (
        <table className="border-collapse text-[13px]">
          <thead>
            <tr className="text-left text-[12px] text-muted-foreground">
              <th className="py-1 pr-3 font-normal">Task</th>
              {setups.map((s, n) => (
                <th key={s.name} className="py-1 pr-3 font-normal">
                  {n === 0 ? (
                    <div className="text-foreground">{setupText(s.setup)}</div>
                  ) : (
                    <button
                      onClick={() => setBaseName(s.name)}
                      title="Make this the baseline"
                      className="cursor-pointer border-0 bg-transparent p-0 text-left text-[12px] text-foreground hover:underline"
                    >
                      {setupText(s.setup)}
                    </button>
                  )}
                  <div className="font-mono text-[11px]">
                    {n === 0 && "baseline · "}
                    {s.setup.commit ?? "?"}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const b = base && hitsOf(base, row);
              const baseRate = b ? rate(b.hits, b.runs) : null;
              return (
                <tr key={row} className="border-t border-border">
                  <td className="py-1.5 pr-3">{row}</td>
                  {setups.map((s, n) => {
                    const t = hitsOf(s, row);
                    if (!t)
                      return (
                        <td key={s.name} className="py-1.5 pr-3">
                          –
                        </td>
                      );
                    const r = rate(t.hits, t.runs) ?? 0;
                    const diff = n > 0 && baseRate != null ? Math.round((r - baseRate) * 100) : null;
                    const isPicked = picked?.setup === s.name && picked.row === row;
                    return (
                      <td key={s.name} className="py-1 pr-3">
                        <button
                          onClick={() => setPicked({ setup: s.name, row })}
                          className={cn(
                            "flex w-40 cursor-pointer items-center gap-2 rounded border bg-transparent px-1.5 py-1 text-left text-[13px] text-foreground",
                            isPicked ? "border-primary" : "border-transparent",
                          )}
                        >
                          <span className="w-10 tabular-nums">
                            {t.hits}/{t.runs}
                          </span>
                          <span className="h-2 flex-1 rounded-sm bg-accent">
                            <span
                              className="block h-2 rounded-sm bg-link"
                              style={{ width: `${Math.round(r * 100)}%` }}
                            />
                          </span>
                          {diff != null && (
                            <span
                              className={cn(
                                "w-14 text-right text-[11px] tabular-nums",
                                Math.abs(diff) >= BIG
                                  ? diff > 0
                                    ? "text-link"
                                    : "text-[var(--fibsem-warn-color)]"
                                  : "text-muted-foreground",
                              )}
                            >
                              ({diff > 0 ? "+" : ""}
                              {diff}%)
                            </span>
                          )}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
            <tr className="border-t border-border text-muted-foreground">
              <td className="py-1.5 pr-3">Cost per case · time per run</td>
              {setups.map((s) => (
                <td key={s.name} className="py-1.5 pr-3 tabular-nums">
                  ${s.spent_per_case_usd.toFixed(2)} · {duration(s.seconds_per_run)}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      )}
      {chosen && picked && (
        <CaseDots
          setup={chosen}
          row={picked.row}
          open={(runId, caseId) => {
            const run = runs.find((r) => r.id === runId);
            if (run) open(run, caseId);
          }}
        />
      )}
      <p className="m-0 text-[12px] text-muted-foreground">
        Pass is on the keys as they are now. Hits/runs, with (±X%) the pass rate's difference from the baseline's (the
        first column); {BIG}% or more is coloured. Click another column's name to make it the baseline.
      </p>
    </div>
  );
}

/** A setup's cases on one task: a dot per repeat, filled when it passed;
 * mixed cases first. */
function CaseDots({
  setup,
  row,
  open,
}: {
  setup: CompareSetup;
  row: string;
  open: (run: string, caseId: string) => void;
}) {
  const cases = setup.cases
    .filter((c) => rowKey(c) === row)
    .map((c) => {
      const hits = c.repeats.filter((r) => r.hit).length;
      const mixed = hits > 0 && hits < c.repeats.length;
      return { ...c, order: mixed ? 0 : hits === 0 ? 1 : 2 };
    })
    .sort((a, b) => a.order - b.order || a.case.localeCompare(b.case));
  return (
    <section className="rounded border border-border p-3">
      <h3 className="m-0 mb-2 text-[13px] font-semibold">
        {row} · {setupText(setup.setup)}
        <span className="ml-2 text-[12px] font-normal text-muted-foreground">
          A dot per repeat, filled when it passed. Mixed cases first.
        </span>
      </h3>
      <div className="flex flex-col gap-1">
        {cases.map((c) => (
          <div key={c.case} className="flex items-center gap-3 text-[13px]">
            <span className="w-56 truncate">{c.case}</span>
            {c.repeats.map((r, n) => (
              <button
                key={n}
                title={`${r.run} r${r.repeat}: ${r.hit ? "pass" : "fail"}${r.key_changed ? " (rescored)" : ""}`}
                onClick={() => open(r.run, c.case)}
                className={cn(
                  "size-3 cursor-pointer rounded-full border-2 p-0",
                  r.hit ? "border-link bg-link" : "border-[var(--fibsem-warn-color)] bg-transparent",
                )}
              />
            ))}
          </div>
        ))}
      </div>
    </section>
  );
}

// A run's scores on today's keys, written into its results (the old scores
// kept under `rescored`), so the files hold what the page shows.
function SaveRescored({ run, count }: { run: string; count: number }) {
  const client = useQueryClient();
  const save = useMutation({
    mutationFn: () => call<{ saved: number }>(`/evals/results/${encodeURIComponent(run)}/rescore`, {}),
    onSuccess: () => client.invalidateQueries({ queryKey: ["evals-all-runs"] }),
  });
  return (
    <span className="flex items-center gap-1.5 whitespace-nowrap">
      {count} rescored
      <Button
        variant="ghost"
        className="h-auto px-1.5 py-0.5 text-[11px]"
        disabled={save.isPending}
        title="Write the scores on today's keys into this run's results"
        onClick={() => save.mutate()}
      >
        Save
      </Button>
      {save.error && <span className="text-destructive">{save.error.message}</span>}
    </span>
  );
}
