import { useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { type ReactNode, useMemo, useState } from "react";
import { cn } from "@/lib/utils";

// Lab runs: real AutoLamella runs on a microscope, by the agent or by
// AutoLamella alone, each made into a folder by `python -m fibsem.ai.evals
// import-run` and served with `serve --lab LAB`. One row per run; its details
// below the table.

interface Site {
  name: string;
  id: string;
  seconds: number;
  by_task: Record<string, number>;
  outcome: "good" | "failed" | "ungraded";
  why: string;
  agent: string | null;
}

interface LabRun {
  folder: string;
  label: string;
  experiment: { name: string; id: string; path: string };
  ran_by: string;
  date: string | null;
  instrument: string;
  sample: string;
  grids: number;
  tried: number;
  good: number;
  graded: number;
  yield: number | null;
  total_s: number;
  per_good_site_s: number | null;
  screening_per_grid_s: number | null;
  agreement: { agreed: number; of: number };
  decisions: { passed: number; of: number };
  time_by_task_s: Record<string, number>;
  sites: Site[];
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok)
    throw new Error(
      (await response.json().catch(() => null))?.detail ?? response.statusText,
    );
  return response.json();
}

const AGENT = "#58a6ff";
const PLAIN = "#8b949e";
const colour = (ranBy: string) => (ranBy === "agent" ? AGENT : PLAIN);

function duration(seconds: number | null | undefined): string {
  if (seconds == null) return "–";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")}`;
}

const percent = (value: number | null) =>
  value == null ? "–" : `${Math.round(value * 100)}%`;
const day = (date: string | null) => (date ? date.slice(0, 10) : "undated");
const fraction = (a: number, b: number) => (b ? `${a}/${b}` : "–");

function Choose({
  label,
  value,
  options,
  set,
}: {
  label: string;
  value: string;
  options: string[];
  set: (value: string) => void;
}) {
  return (
    <select
      aria-label={label}
      value={value}
      onChange={(e) => set(e.target.value)}
      className="rounded border border-input bg-accent px-2 py-1 text-[13px] text-foreground"
    >
      <option value="">{label}: all</option>
      {options.map((o) => (
        <option key={o} value={o}>
          {o}
        </option>
      ))}
    </select>
  );
}

const distinct = (runs: LabRun[], pick: (r: LabRun) => string) =>
  [...new Set(runs.map(pick))].sort();

export function LabRunsView() {
  const runs = useQuery({
    queryKey: ["evals-lab-runs"],
    queryFn: () => get<{ folder: string | null; runs: LabRun[] }>("/evals/lab/runs"),
  });
  const all = runs.data?.runs ?? [];
  const [text, setText] = useState("");
  const [instrument, setInstrument] = useState("");
  const [sample, setSample] = useState("");
  const [month, setMonth] = useState("");
  const [ranBy, setRanBy] = useState("");
  const [picked, setPicked] = useState<string | null>(null);
  const shown = useMemo(
    () =>
      all.filter(
        (r) =>
          (!instrument || r.instrument === instrument) &&
          (!sample || r.sample === sample) &&
          (!month || day(r.date).startsWith(month)) &&
          (!ranBy || r.ran_by === ranBy) &&
          (!text ||
            `${r.label} ${r.experiment.name} ${r.folder}`
              .toLowerCase()
              .includes(text.toLowerCase())),
      ),
    [all, instrument, sample, month, ranBy, text],
  );
  const run = shown.find((r) => r.folder === picked) ?? shown[0];
  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-auto">
      <header className="flex flex-wrap items-center gap-2 border-b border-border px-4 py-3">
        <label className="flex items-center gap-1 rounded border border-input bg-accent px-2 py-1">
          <Search className="size-3.5 text-muted-foreground" />
          <input
            aria-label="Search runs"
            placeholder="Search"
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="w-40 border-0 bg-transparent text-[13px] text-foreground outline-none"
          />
        </label>
        <Choose
          label="Instrument"
          value={instrument}
          options={distinct(all, (r) => r.instrument)}
          set={setInstrument}
        />
        <Choose
          label="Sample"
          value={sample}
          options={distinct(all, (r) => r.sample)}
          set={setSample}
        />
        <Choose
          label="Month"
          value={month}
          options={distinct(all, (r) => day(r.date).slice(0, 7))}
          set={setMonth}
        />
        <Choose
          label="Ran by"
          value={ranBy}
          options={distinct(all, (r) => r.ran_by)}
          set={setRanBy}
        />
        <span className="ml-auto text-[12px] text-muted-foreground">
          {shown.length} of {all.length} runs
        </span>
      </header>
      {runs.isError && (
        <p className="p-4 text-[13px] text-destructive">
          No eval server here. Start it with: python -m fibsem.ai.evals serve
          --lab LAB
        </p>
      )}
      {runs.data && !runs.data.folder && (
        <p className="p-4 text-[13px] text-muted-foreground">
          No lab runs folder: start serve with --lab LAB, and add runs with
          python -m fibsem.ai.evals import-run EXPERIMENT --out LAB.
        </p>
      )}
      {runs.data?.folder && all.length === 0 && (
        <p className="p-4 text-[13px] text-muted-foreground">
          No lab runs in {runs.data.folder} yet. Add one with python -m
          fibsem.ai.evals import-run EXPERIMENT --out {runs.data.folder}.
        </p>
      )}
      {shown.length > 0 && (
        <div className="flex flex-wrap gap-6 p-4">
          <RunTable runs={shown} picked={run?.folder} pick={setPicked} />
          <YieldBars runs={shown} picked={run?.folder} pick={setPicked} />
        </div>
      )}
      {run && <Details run={run} />}
    </div>
  );
}

function RunTable({
  runs,
  picked,
  pick,
}: {
  runs: LabRun[];
  picked?: string;
  pick: (folder: string) => void;
}) {
  return (
    <table className="min-w-[520px] flex-[1_1_520px] border-collapse text-[13px]">
      <thead>
        <tr className="text-left text-[12px] text-muted-foreground">
          <th className="py-1 pr-3 font-normal">Run</th>
          <th className="py-1 pr-3 font-normal">Ran by</th>
          <th className="py-1 pr-3 text-right font-normal">Good sites</th>
          <th className="py-1 pr-3 text-right font-normal">Yield</th>
          <th className="py-1 text-right font-normal">Total time</th>
        </tr>
      </thead>
      <tbody>
        {runs.map((r) => (
          <tr
            key={r.folder}
            onClick={() => pick(r.folder)}
            className={cn(
              "cursor-pointer border-t border-border hover:bg-accent",
              r.folder === picked && "bg-accent",
            )}
          >
            <td className="py-1.5 pr-3">
              <div>{r.label}</div>
              <div className="text-[11px] text-muted-foreground">
                {day(r.date)} · {r.instrument} · {r.sample}
              </div>
            </td>
            <td className="py-1.5 pr-3">
              <span
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: colour(r.ran_by) }}
              />
              {r.ran_by}
            </td>
            <td className="py-1.5 pr-3 text-right tabular-nums">
              {r.good}/{r.tried}
              {r.graded < r.tried && (
                <span className="ml-1 text-[11px] text-[#f0883e]">
                  {r.tried - r.graded} to grade
                </span>
              )}
            </td>
            <td className="py-1.5 pr-3 text-right tabular-nums">
              {percent(r.yield)}
            </td>
            <td className="py-1.5 text-right tabular-nums">
              {duration(r.total_s)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function YieldBars({
  runs,
  picked,
  pick,
}: {
  runs: LabRun[];
  picked?: string;
  pick: (folder: string) => void;
}) {
  return (
    <figure className="m-0 min-w-[240px] flex-[1_1_260px]">
      <figcaption className="mb-2 flex gap-3 text-[12px] text-muted-foreground">
        Yield per run
        <span>
          <span
            className="mr-1 inline-block size-2 rounded-sm"
            style={{ background: AGENT }}
          />
          agent
        </span>
        <span>
          <span
            className="mr-1 inline-block size-2 rounded-sm"
            style={{ background: PLAIN }}
          />
          AutoLamella
        </span>
      </figcaption>
      {runs.map((r) => (
        <button
          key={r.folder}
          onClick={() => pick(r.folder)}
          title={`${r.label}: ${percent(r.yield)}`}
          className={cn(
            "flex w-full cursor-pointer items-center gap-2 border-0 bg-transparent py-0.5 text-left",
            r.folder === picked ? "opacity-100" : "opacity-70 hover:opacity-100",
          )}
        >
          <span className="w-24 truncate text-[11px] text-muted-foreground">
            {r.label}
          </span>
          <span className="h-3 flex-1 rounded-sm bg-accent">
            <span
              className="block h-3 rounded-sm"
              style={{
                width: `${Math.round((r.yield ?? 0) * 100)}%`,
                background: colour(r.ran_by),
              }}
            />
          </span>
          <span className="w-9 text-right text-[11px] tabular-nums">
            {percent(r.yield)}
          </span>
        </button>
      ))}
    </figure>
  );
}

function Box({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="min-w-[200px] flex-1 rounded border border-border p-3">
      <h3 className="m-0 mb-2 text-[12px] font-semibold text-muted-foreground">
        {title}
      </h3>
      <dl className="m-0 grid grid-cols-[1fr_auto] gap-x-4 gap-y-1 text-[13px]">
        {children}
      </dl>
    </section>
  );
}

function Fact({ name, value }: { name: string; value: ReactNode }) {
  return (
    <>
      <dt className="text-muted-foreground">{name}</dt>
      <dd className="m-0 text-right tabular-nums">{value}</dd>
    </>
  );
}

const OUTCOME_COLOURS: Record<string, string> = {
  good: "text-[#3fb950]",
  failed: "text-[#f85149]",
  ungraded: "text-muted-foreground",
};

function Details({ run }: { run: LabRun }) {
  const agent = run.ran_by === "agent";
  const tasks = Object.entries(run.time_by_task_s);
  const longest = Math.max(1, ...tasks.map(([, s]) => s));
  return (
    <div className="flex flex-col gap-4 border-t border-border p-4">
      <h2 className="m-0 text-[14px] font-semibold">
        {run.label}
        <span className="ml-2 text-[12px] font-normal text-muted-foreground">
          {run.experiment.name} · {day(run.date)} · {run.instrument} ·{" "}
          {run.sample}
        </span>
      </h2>
      <div className="flex flex-wrap gap-3">
        <Box title="Outcome">
          <Fact name="Good sites" value={fraction(run.good, run.tried)} />
          <Fact name="Graded" value={fraction(run.graded, run.tried)} />
          <Fact name="Grids" value={run.grids} />
        </Box>
        <Box title="Time">
          <Fact name="Per good site" value={duration(run.per_good_site_s)} />
          <Fact
            name="Screening per grid"
            value={duration(run.screening_per_grid_s)}
          />
          <Fact name="Total" value={duration(run.total_s)} />
        </Box>
        {agent && (
          <Box title="Agent">
            <Fact
              name="Agreed with outcome"
              value={fraction(run.agreement.agreed, run.agreement.of)}
            />
            <Fact
              name="Decisions passed"
              value={fraction(run.decisions.passed, run.decisions.of)}
            />
          </Box>
        )}
      </div>
      <div className="flex flex-wrap gap-6">
        <table className="min-w-[420px] flex-[2_1_420px] border-collapse text-[13px]">
          <thead>
            <tr className="text-left text-[12px] text-muted-foreground">
              <th className="py-1 pr-3 font-normal">Site</th>
              <th className="py-1 pr-3 font-normal">Outcome</th>
              {agent && <th className="py-1 pr-3 font-normal">Agent said</th>}
              <th className="py-1 text-right font-normal">Time</th>
            </tr>
          </thead>
          <tbody>
            {run.sites.map((s) => (
              <tr key={s.id} className="border-t border-border">
                <td className="py-1 pr-3">{s.name}</td>
                <td className={cn("py-1 pr-3", OUTCOME_COLOURS[s.outcome])}>
                  {s.outcome}
                  {s.why && (
                    <span className="ml-1 text-muted-foreground">
                      · {s.why}
                    </span>
                  )}
                </td>
                {agent && (
                  <td className="py-1 pr-3 text-muted-foreground">
                    {s.agent ?? "–"}
                  </td>
                )}
                <td className="py-1 text-right tabular-nums">
                  {duration(s.seconds)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {tasks.length > 0 && (
          <figure className="m-0 min-w-[240px] flex-[1_1_260px]">
            <figcaption className="mb-2 text-[12px] text-muted-foreground">
              Time per site by task (mean)
            </figcaption>
            {tasks.map(([task, seconds]) => (
              <div key={task} className="flex items-center gap-2 py-0.5">
                <span className="w-28 truncate text-[11px] text-muted-foreground">
                  {task}
                </span>
                <span className="h-3 flex-1 rounded-sm bg-accent">
                  <span
                    className="block h-3 rounded-sm"
                    style={{
                      width: `${Math.round((seconds / longest) * 100)}%`,
                      background: colour(run.ran_by),
                    }}
                  />
                </span>
                <span className="w-14 text-right text-[11px] tabular-nums">
                  {duration(seconds)}
                </span>
              </div>
            ))}
          </figure>
        )}
      </div>
    </div>
  );
}
