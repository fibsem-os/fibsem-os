import { useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Flag } from "lucide-react";
import { type ReactNode, useState } from "react";
import { Markdown } from "@/lib/markdown";
import { cn } from "@/lib/utils";
import { call, duration, enc, Filter } from "@/pages/evals/ui";

// A run's review, opened from Runs: its cases with every setup side by side,
// one case with every repeat drawn on its picture, and one repeat's whole
// log. Read only: a key is changed in Cases.

interface RunDetail {
  id: string;
  label: string;
  started: string | null;
  setups: string[];
  cost_usd: number;
  seconds: number;
  cases: { id: string; task: string; cells: string[][]; flag: boolean }[];
}

interface RepeatRow {
  run: string;
  setup: string;
  colour: number;
  repeat: number;
  folder: string;
  result: string;
  answer: string;
  cost_usd: number;
  seconds: number;
  turns: number | null;
  tokens: number | null;
}

interface CaseDetail {
  id: string;
  task: string;
  task_text: string;
  key_text: string;
  brief: string;
  setups: string[];
  repeats: RepeatRow[];
  flag: number;
  live: { part: string | null; live: string; same: number; eval: string[] }[];
  figures: string[];
  board: Board | null;
}

/** A polishing stop's passes, the key's stop and buffer, and the pass each
 * repeat stopped after, in the repeats' order. */
interface Board {
  passes: { name: string; nm: number | null; sem: boolean; fib: boolean }[];
  stop: string[];
  span: string[];
  target_nm: number | null;
  stopped: (string | null)[];
}

interface Trace {
  skills: string[];
  tools: [string, number][];
  images: number;
  said: string;
  failed: string[];
  turns: number | null;
  tokens: number | null;
  has_log: boolean;
}

interface LogEntry {
  at: number | null;
  kind: "said" | "call" | "refused";
  text: string;
  detail?: string;
  images?: number[];
  side: boolean;
}

interface Log {
  repeat: number;
  status: string;
  cost_usd: number;
  seconds: number;
  turns: number | null;
  tokens: number | null;
  commit: string | null;
  entries: LogEntry[];
}

// The figures' series (the image theme's), without its green, which is the
// key's: a setup has the same colour on the picture and in the tables.
// The figure's setup colours: blue, amber and purple, away from the green
// and red that mean pass and fail.
const SETUP_COLOURS = ["#3987e5", "#c98500", "#9085e9"];
const setupColour = (n: number) => SETUP_COLOURS[n % SETUP_COLOURS.length];
function SetupDot({ n }: { n: number }) {
  return (
    <span
      className="mr-1.5 inline-block size-2 rounded-full align-middle"
      style={{ background: setupColour(n) }}
    />
  );
}

const PASS =
  "color-mix(in srgb, var(--fibsem-ok-color) 60%, var(--background))";
const FAIL =
  "color-mix(in srgb, var(--fibsem-error-text-color) 65%, var(--background))";
const resultColour = (r: string) => (r === "pass" ? PASS : FAIL);

const base = (run: string) => `/evals/results/${enc(run)}`;
const repeatQuery = (r: { folder: string }) => `path=${enc(r.folder)}`;

type Place =
  | { at: "run" }
  | { at: "case"; id: string }
  | { at: "log"; id: string; repeats: RepeatRow[]; index: number };

const PILL =
  "cursor-pointer rounded-full border px-3 py-1 text-[13px] bg-transparent";

/** One run's review: its cases, a case, a repeat's log. *also* are the other
 * runs a case is shown with, when opened from Compare; *back* goes to Runs. */
export function RunReview({
  run,
  caseId,
  also = [],
  back,
}: {
  run: string;
  caseId?: string;
  also?: string[];
  back: () => void;
}) {
  const [place, setPlace] = useState<Place>(
    caseId ? { at: "case", id: caseId } : { at: "run" },
  );
  const detail = useQuery({
    queryKey: ["evals-result", run],
    queryFn: () => call<RunDetail>(base(run)),
  });
  // From Compare a case shows every compared run; from the run, the run's.
  const others = caseId ? also : [];
  const nav: Nav = {
    run,
    label: detail.data?.label ?? run,
    ids: detail.data?.cases.map((c) => c.id) ?? [],
    others,
    back,
    go: setPlace,
  };
  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-auto">
      {place.at === "run" && <RunPage detail={detail} nav={nav} />}
      {place.at === "case" && (
        <CasePage id={place.id} nav={nav} key={place.id} />
      )}
      {place.at === "log" && <LogPage place={place} nav={nav} />}
    </div>
  );
}

interface Nav {
  run: string;
  label: string;
  ids: string[];
  others: string[];
  back: () => void;
  go: (place: Place) => void;
}

const alsoQuery = (others: string[]) =>
  others.length ? `?also=${enc(others.join(","))}` : "";

function Crumbs({ items }: { items: [string, (() => void) | null][] }) {
  return (
    <nav
      aria-label="Breadcrumb"
      className="flex flex-wrap items-center gap-1.5 text-[13px] text-muted-foreground"
    >
      {items.map(([label, go], i) => (
        <span key={i} className="flex items-center gap-1.5">
          {i > 0 && <span>›</span>}
          {go ? (
            <button
              onClick={go}
              className="cursor-pointer border-0 bg-transparent p-0 text-[13px] text-link hover:underline"
            >
              {label}
            </button>
          ) : (
            <span className="text-foreground">{label}</span>
          )}
        </span>
      ))}
    </nav>
  );
}

function Step({
  label,
  at,
  count,
  go,
}: {
  label: string;
  at: number;
  count: number;
  go: (index: number) => void;
}) {
  const button =
    "cursor-pointer rounded border border-border bg-transparent p-1 text-foreground hover:bg-accent disabled:cursor-default disabled:opacity-40";
  return (
    <span className="ml-auto flex items-center gap-2 text-[12px] text-muted-foreground">
      <button
        aria-label={`Previous ${label}`}
        className={button}
        disabled={at <= 0}
        onClick={() => go(at - 1)}
      >
        <ChevronLeft size={14} />
      </button>
      {at + 1} of {count}
      <button
        aria-label={`Next ${label}`}
        className={button}
        disabled={at >= count - 1}
        onClick={() => go(at + 1)}
      >
        <ChevronRight size={14} />
      </button>
    </span>
  );
}

function Dots({ results }: { results: string[] }) {
  return (
    <span className="inline-flex items-center gap-1">
      {results.map((r, i) => (
        <span
          key={i}
          title={r}
          className="inline-block size-[11px] rounded-full border-2"
          style={{
            borderColor: resultColour(r),
            background: r === "pass" ? PASS : "transparent",
          }}
        />
      ))}
    </span>
  );
}

const passes = (results: string[]) =>
  `${results.filter((r) => r === "pass").length}/${results.length}`;

function Loading({ query }: { query: { isError: boolean; error: unknown } }) {
  return (
    <p className="p-4 text-[13px] text-muted-foreground">
      {query.isError ? String(query.error) : "Reading…"}
    </p>
  );
}

const TABLE = "w-full border-collapse text-[13px]";
const TH = "px-3 py-2 text-left text-[12px] font-medium text-muted-foreground";
const TD = "border-t border-border px-3 py-2 align-middle";

function RunPage({
  detail,
  nav,
}: {
  detail: { data?: RunDetail; isError: boolean; error: unknown };
  nav: Nav;
}) {
  const [task, setTask] = useState("");
  if (!detail.data) return <Loading query={detail} />;
  const d = detail.data;
  const run = nav.run;
  const tasks = [...new Set(d.cases.map((c) => c.task))];
  const shown = d.cases.filter((c) => !task || c.task === task);
  const total = (n: number) => passes(d.cases.flatMap((c) => c.cells[n] ?? []));
  return (
    <div className="flex flex-col gap-3 p-4">
      <Crumbs
        items={[
          ["Runs", nav.back],
          [d.label, null],
        ]}
      />
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div>
          <h2 className="m-0 text-[18px] font-semibold">{d.label}</h2>
          <div className="text-[13px] text-muted-foreground">
            {d.started &&
              `${new Date(d.started).toLocaleString(undefined, {
                day: "numeric",
                month: "short",
                hour: "2-digit",
                minute: "2-digit",
              })} · `}
            {d.cases.length} cases · ${d.cost_usd.toFixed(0)} ·{" "}
            {duration(d.seconds)}
          </div>
        </div>
        <span className="ml-auto">
          {tasks.length > 1 && (
            <Filter label="Task" value={task} options={tasks} set={setTask} />
          )}
        </span>
      </div>
      <div className="overflow-x-auto rounded-md border border-border">
        <table className={TABLE}>
          <thead>
            <tr>
              <th className={TH}>Case</th>
              {d.setups.map((s, n) => (
                <th key={s} className={TH}>
                  <span className="flex items-center gap-1.5">
                    <span
                      className="inline-block size-2.5 rounded-full"
                      style={{ background: setupColour(n) }}
                    />
                    {s}
                  </span>
                </th>
              ))}
              <th className={TH} />
            </tr>
          </thead>
          <tbody>
            {shown.map((c) => (
              <tr
                key={c.id}
                onClick={() => nav.go({ at: "case", id: c.id })}
                className="cursor-pointer hover:bg-accent"
              >
                <td className={cn(TD, "font-mono text-[12px] text-link")}>
                  {c.id}
                </td>
                {c.cells.map((cell, n) => (
                  <td key={n} className={TD}>
                    <span className="flex items-center gap-2">
                      <Dots results={cell} />
                      <span className="text-[12px] text-muted-foreground">
                        {cell.length ? passes(cell) : "–"}
                      </span>
                    </span>
                  </td>
                ))}
                <td className={TD}>
                  {c.flag && <KeyFlag task={c.task} id={c.id} run={run} />}
                </td>
              </tr>
            ))}
            <tr>
              <td className={cn(TD, "font-semibold")}>All</td>
              {d.setups.map((s, n) => (
                <td key={s} className={cn(TD, "font-semibold")}>
                  {total(n)}
                </td>
              ))}
              <td className={TD} />
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}

/** Some answers are neither right nor wrong under the key: a link to the
 * case in Cases, where the key is changed. */
function KeyFlag({
  task,
  id,
  run,
  label = "check key",
}: {
  task: string;
  id: string;
  run: string;
  label?: string;
}) {
  return (
    <a
      href={`/ui/evals?case=${enc(`${task}/${id}`)}&run=${enc(run)}`}
      onClick={(e) => e.stopPropagation()}
      title="Some answers are neither right nor wrong under the key: check it in Cases"
      className="inline-flex items-center gap-1 rounded-full border border-[#d2992266] px-2 py-0.5 text-[12px] text-[#d29922] no-underline"
    >
      <Flag size={12} />
      {label}
    </a>
  );
}

// The polishing board: the picked pass's SEM and FIB images large, then
// every pass small with the repeats that stopped after it marked above it,
// and the key's stop and buffer underlined. The picked pass follows the
// picked repeat's stop until a pass is clicked.
function PolishBoard({
  board,
  rows,
  row,
  image,
}: {
  board: Board;
  rows: RepeatRow[];
  row: RepeatRow;
  image: (n: number, beam: "sem" | "fib", width: number) => string;
}) {
  const [clicked, setClicked] = useState<{
    row: RepeatRow;
    pass: number;
  } | null>(null);
  const names = board.passes.map((p) => p.name);
  const stoppedAt = board.stopped[rows.indexOf(row)];
  const follow = names.indexOf(stoppedAt ?? board.stop[0] ?? names[0]);
  const at =
    clicked && clicked.row === row ? clicked.pass : Math.max(0, follow);
  const shown = board.passes[at];
  const buffer = new Set(board.span.filter((n) => !board.stop.includes(n)));
  return (
    <div className="flex flex-col gap-3">
      {shown && (
        <div className="grid grid-cols-2 gap-2">
          {(["sem", "fib"] as const).map((beam) => (
            <div key={beam} className="flex flex-col gap-1">
              {shown[beam] ? (
                <img
                  src={image(at, beam, 900)}
                  alt={`${beam.toUpperCase()} after ${shown.name}`}
                  className="aspect-[3/2] w-full rounded bg-black object-contain"
                />
              ) : (
                <div className="aspect-[3/2] w-full rounded bg-black" />
              )}
              <span className="text-[12px] text-muted-foreground">
                {beam.toUpperCase()} · {shown.name}
                {beam === "fib" &&
                  shown.nm != null &&
                  ` · measured ${shown.nm} nm`}
              </span>
            </div>
          ))}
        </div>
      )}
      <div
        className="grid gap-1"
        style={{
          gridTemplateColumns: `repeat(${Math.min(board.passes.length, 16)}, minmax(0, 1fr))`,
        }}
      >
        {board.passes.map((p, n) => {
          const stops = rows.filter((_, r) => board.stopped[r] === p.name);
          const key = board.stop.includes(p.name);
          return (
            <button
              key={p.name}
              onClick={() => setClicked({ row, pass: n })}
              title={stops.map((r) => `${r.setup} r${r.repeat}`).join(", ")}
              className="flex min-w-0 cursor-pointer flex-col items-center gap-1 border-0 bg-transparent p-0"
            >
              <span className="flex h-3 items-center gap-0.5">
                {stops.map((r) => (
                  <span
                    key={`${r.setup}/${r.repeat}`}
                    className={cn(
                      "inline-block rounded-full",
                      r === row ? "size-2.5 ring-1 ring-foreground" : "size-2",
                    )}
                    style={{ background: setupColour(r.colour) }}
                  />
                ))}
              </span>
              {p.fib ? (
                <img
                  src={image(n, "fib", 160)}
                  alt={`FIB after ${p.name}`}
                  className={cn(
                    "aspect-[3/2] w-full rounded-sm border-2 bg-black object-cover",
                    n === at ? "border-foreground" : "border-transparent",
                  )}
                />
              ) : (
                <span className="aspect-[3/2] w-full rounded-sm bg-black" />
              )}
              <span
                className={cn(
                  "h-1 w-full rounded-full",
                  key
                    ? "bg-foreground"
                    : buffer.has(p.name)
                      ? "bg-muted-foreground"
                      : "",
                )}
              />
              <span
                className={cn(
                  "text-[11px]",
                  key
                    ? "font-semibold text-foreground"
                    : "text-muted-foreground",
                )}
              >
                {p.name}
              </span>
            </button>
          );
        })}
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <span className="inline-block h-1 w-4 rounded-full bg-foreground" />{" "}
          key stop
        </span>
        {buffer.size > 0 && (
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-1 w-4 rounded-full bg-muted-foreground" />{" "}
            buffer
          </span>
        )}
        <span>● where each repeat stopped</span>
        {board.target_nm != null && <span>target {board.target_nm} nm</span>}
      </div>
    </div>
  );
}

// A figure's address: the runs it compares and, if one, the repeat it shows.
function figureSrc(path: string, also: string, only: number | null): string {
  if (only == null) return path + also;
  return `${path}${also ? `${also}&` : "?"}only=${only}`;
}

function CasePage({ id, nav }: { id: string; nav: Nav }) {
  const { run, ids, go } = nav;
  const detail = useQuery({
    queryKey: ["evals-result-case", run, id, nav.others],
    queryFn: () =>
      call<CaseDetail>(`${base(run)}/cases/${enc(id)}${alsoQuery(nav.others)}`),
  });
  const [tab, setTab] = useState<"Results" | "Brief">("Results");
  const [picked, setPicked] = useState(0);
  // the picture shows only the picked repeat once a row is clicked
  const [alone, setAlone] = useState(false);
  const [figure, setFigure] = useState(0);
  const at = ids.indexOf(id);
  const crumbs: [string, (() => void) | null][] = [
    ["Runs", nav.back],
    [nav.label, () => go({ at: "run" })],
    [id, null],
  ];
  if (!detail.data)
    return (
      <div className="flex flex-col gap-3 p-4">
        <Crumbs items={crumbs} />
        <Loading query={detail} />
      </div>
    );
  const d = detail.data;
  const shown = Math.min(picked, d.repeats.length - 1);
  const row = d.repeats[shown];
  const only = alone && d.repeats.length > 1 ? shown : null;
  return (
    <div className="flex flex-col gap-3 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <Crumbs items={crumbs} />
        <Step
          label="case"
          at={at}
          count={ids.length}
          go={(n) => go({ at: "case", id: ids[n] })}
        />
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
        <h2 className="m-0 text-[18px] font-semibold">{d.task_text}</h2>
        {d.key_text && (
          <span className="text-[13px] text-muted-foreground">
            {d.key_text}
          </span>
        )}
        {d.flag > 0 && (
          <KeyFlag task={d.task} id={d.id} run={run} label="key may be wrong" />
        )}
      </div>
      <div className="flex flex-wrap items-start gap-4">
        <figure className="m-0 flex min-w-0 flex-[1_1_560px] flex-col gap-2 rounded-md border border-border bg-card p-3">
          {(d.figures.length > 1 || only != null) && (
            <div className="flex flex-wrap items-center gap-1.5">
              {d.figures.map((caption, n) => (
                <button
                  key={n}
                  onClick={() => setFigure(n)}
                  className={cn(
                    PILL,
                    n === figure
                      ? "border-foreground text-foreground"
                      : "border-border text-muted-foreground",
                  )}
                >
                  {caption}
                </button>
              ))}
              {only != null && (
                <span className="ml-auto flex items-center gap-2 text-[12px] text-muted-foreground">
                  <span>
                    <SetupDot n={row.colour} />
                    {row.setup} r{row.repeat} only
                  </span>
                  <button
                    onClick={() => setAlone(false)}
                    className="cursor-pointer border-0 bg-transparent p-0 text-link hover:underline"
                  >
                    Show all repeats
                  </button>
                </span>
              )}
            </div>
          )}
          {d.board && (
            <PolishBoard
              board={d.board}
              rows={d.repeats}
              row={row}
              image={(n, beam, width) =>
                `${base(run)}/cases/${enc(id)}/passes/${n}/${beam}.png?width=${width}`
              }
            />
          )}
          {d.figures.length > 0 ? (
            <img
              src={figureSrc(
                `${base(run)}/cases/${enc(id)}/figures/${figure}.png`,
                alsoQuery(nav.others),
                only,
              )}
              alt={
                only != null
                  ? `${d.task_text}: the key and ${row.setup} r${row.repeat}'s answer`
                  : `${d.task_text}: the key and every repeat's answer`
              }
              className="w-full rounded bg-black"
            />
          ) : (
            <p className="m-0 text-[13px] text-muted-foreground">No picture.</p>
          )}
        </figure>
        <div className="flex min-w-0 flex-[1_1_420px] flex-col gap-3">
          <div role="tablist" className="flex gap-1 border-b border-border">
            {(["Results", "Brief"] as const).map((t) => (
              <button
                key={t}
                role="tab"
                aria-selected={t === tab}
                onClick={() => setTab(t)}
                className={cn(
                  "cursor-pointer border-0 border-b-2 bg-transparent px-3 py-1.5 text-[13px]",
                  t === tab
                    ? "border-foreground font-medium text-foreground"
                    : "border-transparent text-muted-foreground",
                )}
              >
                {t}
              </button>
            ))}
          </div>
          {tab === "Brief" ? (
            <p className="m-0 text-[13px] whitespace-pre-wrap">{d.brief}</p>
          ) : (
            <>
              <div className="overflow-x-auto rounded-md border border-border">
                <table className={TABLE}>
                  <thead>
                    <tr>
                      {["Repeat", "Result", "Answer", "Cost", "Time"].map(
                        (h) => (
                          <th key={h} className={TH}>
                            {h}
                          </th>
                        ),
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {d.repeats.map((r, n) => (
                      <tr
                        key={`${r.setup}/${r.repeat}`}
                        onClick={() => {
                          setPicked(n);
                          setAlone(true);
                        }}
                        className={cn(
                          "cursor-pointer hover:bg-accent",
                          r === row && "bg-accent",
                        )}
                      >
                        <td className={cn(TD, "whitespace-nowrap")}>
                          <SetupDot n={r.colour} />
                          {r.setup} r{r.repeat}
                        </td>
                        <td
                          className={cn(TD, "font-semibold")}
                          style={{ color: resultColour(r.result) }}
                        >
                          {r.result}
                        </td>
                        <td className={TD}>{r.answer || "–"}</td>
                        <td className={cn(TD, "text-muted-foreground")}>
                          ${r.cost_usd.toFixed(2)}
                        </td>
                        <td
                          className={cn(
                            TD,
                            "whitespace-nowrap text-muted-foreground",
                          )}
                        >
                          {duration(r.seconds)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {d.live.map((l) => (
                <p
                  key={l.part ?? ""}
                  className="m-0 text-[12px] text-muted-foreground"
                >
                  {l.part ? `Part ${l.part}: ` : ""}The real run scored {l.live}
                  ; {l.same} of {l.eval.length} repeats did the same.
                </p>
              ))}
              {row && (
                <TraceBox
                  row={row}
                  open={() =>
                    go({
                      at: "log",
                      id,
                      repeats: d.repeats,
                      index: d.repeats.indexOf(row),
                    })
                  }
                />
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function Line({ label, children }: { label: string; children: ReactNode }) {
  return (
    <>
      <span className="text-muted-foreground">{label}</span>
      <span className="min-w-0 break-words">{children}</span>
    </>
  );
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

// What the agent said, as the Markdown it wrote (tables, lists, bold).
function Said({ text }: { text: string }) {
  return (
    <div className="min-w-0 break-words text-[13px] [&_table]:text-[12px]">
      <Markdown text={text} />
    </div>
  );
}

function TraceBox({ row, open }: { row: RepeatRow; open: () => void }) {
  const got = useQuery({
    queryKey: ["evals-trace", row.run, row.folder],
    queryFn: () =>
      call<Trace>(`${base(row.run)}/repeat/trace?${repeatQuery(row)}`),
  });
  const t = got.data;
  return (
    <div className="rounded-md border border-border bg-card px-4 py-3 text-[13px]">
      <div className="mb-1.5 font-medium">
        <SetupDot n={row.colour} />
        {row.setup} r{row.repeat}
      </div>
      {!t ? (
        <Loading query={got} />
      ) : (
        <div className="grid grid-cols-[80px_minmax(0,1fr)] gap-x-3 gap-y-1">
          <Line label="Did">
            {[
              t.turns != null && plural(t.turns, "turn"),
              `${t.tools.reduce((n, [, c]) => n + c, 0)} tool calls`,
              `${t.images} images`,
              t.tokens != null && `${Math.round(t.tokens / 1000)}k tokens`,
            ]
              .filter(Boolean)
              .join(", ")}
          </Line>
          {t.said && (
            <Line label="Said">
              <Said text={t.said} />
            </Line>
          )}
          <Line label="Skills">{t.skills.join(", ") || "none"}</Line>
          <Line label="Tools">
            {t.tools.map(([n, c]) => (c > 1 ? `${n} ×${c}` : n)).join(", ") ||
              "none"}
          </Line>
          {t.failed.length > 0 && (
            <Line label="Refused">
              <span className="text-destructive">{t.failed.join("; ")}</span>
            </Line>
          )}
        </div>
      )}
      {t?.has_log && (
        <button
          onClick={open}
          className="mt-2 cursor-pointer border-0 bg-transparent p-0 text-[12px] text-link hover:underline"
        >
          Full log
        </button>
      )}
    </div>
  );
}

function clock(seconds: number | null): string {
  if (seconds == null) return "";
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function LogPage({
  place,
  nav,
}: {
  place: Extract<Place, { at: "log" }>;
  nav: Nav;
}) {
  const { id, repeats, index } = place;
  const { go } = nav;
  const row = repeats[index];
  const log = useQuery({
    queryKey: ["evals-log", row.run, row.folder],
    queryFn: () => call<Log>(`${base(row.run)}/repeat/log?${repeatQuery(row)}`),
  });
  const [callsOnly, setCallsOnly] = useState(false);
  const [images, setImages] = useState(true);
  const crumbs: [string, (() => void) | null][] = [
    ["Runs", nav.back],
    [nav.label, () => go({ at: "run" })],
    [id, () => go({ at: "case", id })],
    [`${row.setup} r${row.repeat}`, null],
  ];
  const l = log.data;
  const entries = (l?.entries ?? []).filter(
    (e) => !callsOnly || e.kind !== "said",
  );
  return (
    <div className="flex flex-col gap-3 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <Crumbs items={crumbs} />
        <Step
          label="repeat"
          at={index}
          count={repeats.length}
          go={(n) => go({ ...place, index: n })}
        />
      </div>
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h2 className="m-0 text-[18px] font-semibold">
          <SetupDot n={row.colour} />
          {row.setup}, repeat {row.repeat}
        </h2>
        <span
          className="font-semibold"
          style={{ color: resultColour(row.result) }}
        >
          {row.result}
        </span>
        {l && (
          <span className="text-[13px] text-muted-foreground">
            {[
              row.answer,
              l.turns != null && plural(l.turns, "turn"),
              `${l.entries.filter((e) => e.kind !== "said").length} tool calls`,
              l.tokens != null && `${Math.round(l.tokens / 1000)}k tokens`,
              `$${l.cost_usd.toFixed(2)}`,
              duration(l.seconds),
              l.commit,
            ]
              .filter(Boolean)
              .join(" · ")}
          </span>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-4 text-[13px]">
        <label className="flex items-center gap-1.5">
          <input
            type="checkbox"
            checked={callsOnly}
            onChange={(e) => setCallsOnly(e.target.checked)}
          />
          Tool calls only
        </label>
        <label className="flex items-center gap-1.5">
          <input
            type="checkbox"
            checked={images}
            onChange={(e) => setImages(e.target.checked)}
          />
          Show images
        </label>
      </div>
      {!l ? (
        <Loading query={log} />
      ) : !l.entries.length ? (
        <p className="m-0 text-[13px] text-muted-foreground">
          This repeat kept no transcript.
        </p>
      ) : (
        <ol className="m-0 list-none rounded-md border border-border bg-card px-4 py-1">
          {entries.map((e, i) => (
            <li
              key={i}
              className={cn(
                "grid grid-cols-[48px_minmax(0,1fr)] gap-3 border-t border-border py-2.5 first:border-t-0",
                e.side && "pl-6",
              )}
            >
              <span className="pt-0.5 font-mono text-[11px] text-muted-foreground">
                {clock(e.at)}
              </span>
              <div className="flex min-w-0 flex-col gap-1.5">
                {e.side && (
                  <span className="text-[11px] text-muted-foreground">
                    subagent
                  </span>
                )}
                {e.kind === "said" ? (
                  <Said text={e.text} />
                ) : (
                  <div
                    className={cn(
                      "break-words whitespace-pre-wrap font-mono text-[12px]",
                      e.kind === "refused" &&
                        "text-[var(--fibsem-error-text-color)]",
                    )}
                  >
                    {e.text}
                  </div>
                )}
                {e.detail && (
                  <div className="text-[12px] text-muted-foreground">
                    {e.kind === "refused" ? "refused: " : ""}
                    {e.detail}
                  </div>
                )}
                {images && !!e.images?.length && (
                  <div className="flex flex-wrap gap-2">
                    {e.images.map((n) => (
                      <img
                        key={n}
                        src={`${base(row.run)}/repeat/log/images/${n}?${repeatQuery(row)}`}
                        alt="What the tool showed the agent"
                        className="h-[110px] rounded border border-border"
                      />
                    ))}
                  </div>
                )}
              </div>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
