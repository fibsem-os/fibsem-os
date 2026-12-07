import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ListFilter } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Popup } from "@/components/ui/popup";
import { cn } from "@/lib/utils";

// The cases: every case under the cases folder, viewed and its key edited in
// its task's own editor. Served by
// `python -m fibsem.ai.evals serve --cases CASES` on this computer.

type Key = Record<string, unknown>;

interface CaseRow {
  id: string;
  task: string;
  tier: string;
  folder: string;
  status: string;
  key_status: string;
  problems: number;
}

interface Picture {
  path: string;
  size: [number, number];
}

interface Point {
  x_px: number;
  y_px: number;
  square?: number;
  from?: string;
  [k: string]: unknown;
}

type Editor =
  | {
      kind: "points";
      picture: Picture | null;
      good: Point[];
      bad: Point[];
      hit_radius_px: number;
    }
  | {
      kind: "target";
      picture: Picture | null;
      masks: { ok?: string; bad?: string };
      target_px: { x: number; y: number } | null;
      pixel_size_um: number | null;
      lamella_um: Record<string, number>;
    }
  | {
      kind: "stop";
      passes: { name: string; images: { sem?: string; fib?: string } }[];
      stop_after: string[];
      target_nm: number | null;
    }
  | { kind: "view"; picture: Picture | null };

interface Source {
  experiment?: { id?: string; name?: string; path?: string };
  agent_sessions?: { id: string; folder?: string }[];
  item?: { name?: string; id?: string };
  run?: { case?: string; folder?: string };
  simulator?: { seed?: number };
}

interface CaseDetail {
  id: string;
  task: string;
  tier: string;
  brief: string;
  status: string;
  key_status: string;
  problems: string[];
  source: Source;
  sample: string;
  instrument: string;
  key: Key;
  key_text: string;
  editor: Editor;
  edits: number;
  last: { id: string; action: string } | null;
}

const TASKS: Record<string, string> = {
  "grid-selection": "Grid selection",
  "site-placement": "Site placement",
  "milling-polishing": "Polishing",
  "grid-squares": "Grid squares",
  coincidence: "Coincidence",
  "fm-target": "FM target",
  correlation: "Correlation",
};
const taskName = (task: string) => TASKS[task] ?? task;

const GOOD = "#3fb950";
const BAD = "#f85149";
const NEW = "#f0883e";

const enc = encodeURIComponent;
const casePath = (id: string) => `/evals/cases/${enc(id)}`;
const imageUrl = (id: string, path: string) =>
  `${casePath(id)}/image.png?path=${enc(path)}`;

async function call<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers:
      body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok)
    throw new Error(
      (await response.json().catch(() => null))?.detail ?? response.statusText,
    );
  return response.json();
}

/** A case's status as written: "draft" for one made and not yet looked over. */
function Status({ status }: { status: string }) {
  if (!status) return null;
  return (
    <span
      className="text-[12px] font-semibold"
      style={{ color: status === "draft" ? NEW : GOOD }}
    >
      {status}
    </span>
  );
}

// --- the list ---------------------------------------------------------------

function CaseList({
  rows,
  picked,
  pick,
}: {
  rows: CaseRow[];
  picked: string | null;
  pick: (id: string) => void;
}) {
  const [task, setTask] = useState<string | null>(null);
  const tasks = [...new Set(rows.map((r) => r.task))];
  const shown = rows.filter((r) => task === null || r.task === task);
  const item = (on: boolean) =>
    cn(
      "flex cursor-pointer items-center gap-2 rounded border-0 bg-transparent px-2 py-1.5 text-left text-[13px] text-foreground hover:bg-accent",
      on && "bg-accent",
    );
  const filtered = task !== null;
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-center gap-2">
        <span className="text-[12px] text-muted-foreground">
          {filtered
            ? `${shown.length} of ${rows.length} cases`
            : `${rows.length} cases`}
        </span>
        <div className="ml-auto">
          <Popup
            label="Filter"
            align="right"
            className="top-[calc(100%+4px)] bottom-auto w-52"
            trigger={(isOpen, toggle) => (
              <button
                className={cn(
                  "flex shrink-0 cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[12px] hover:bg-accent hover:text-foreground",
                  filtered ? "text-link" : "text-muted-foreground",
                )}
                aria-label="Filter"
                aria-haspopup="menu"
                aria-expanded={isOpen}
                onClick={toggle}
              >
                <ListFilter size={14} />
                {task !== null ? taskName(task) : "All"}
              </button>
            )}
          >
            {(close) => (
              <div role="menu" className="flex flex-col">
                {[null, ...tasks].map((t) => (
                  <button
                    key={t ?? "all"}
                    role="menuitemradio"
                    aria-checked={task === t}
                    className={item(task === t)}
                    onClick={() => {
                      setTask(t);
                      close();
                    }}
                  >
                    {t === null ? "All tasks" : taskName(t)}
                    <span className="ml-auto text-[12px] text-muted-foreground">
                      {t === null
                        ? rows.length
                        : rows.filter((r) => r.task === t).length}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </Popup>
        </div>
      </div>
      {shown.map((r) => (
        <button
          key={r.id}
          onClick={() => pick(r.id)}
          className={cn(
            "flex cursor-pointer flex-col gap-1 rounded border px-3 py-2 text-left",
            r.id === picked
              ? "border-primary bg-accent"
              : "border-border bg-transparent hover:bg-accent",
          )}
        >
          <span className="flex items-center gap-2">
            <span className="text-[12px] text-muted-foreground">
              {taskName(r.task)}
            </span>
            <span className="ml-auto">
              <Status status={r.status} />
            </span>
          </span>
          <span className="truncate text-[13px]">{r.id}</span>
          {r.problems > 0 && (
            <span className="text-[11px] text-destructive">
              {r.problems} problems
            </span>
          )}
        </button>
      ))}
    </div>
  );
}

// --- the editors ------------------------------------------------------------

/** An image with an SVG over it in the image's own px. */
function Canvas({
  src,
  size,
  onPick,
  children,
  layers,
}: {
  src: string;
  size: [number, number];
  onPick?: (x: number, y: number) => void;
  children?: ReactNode;
  layers?: ReactNode;
}) {
  const [w, h] = size;
  const click = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!onPick) return;
    const box = e.currentTarget.getBoundingClientRect();
    onPick(
      ((e.clientX - box.left) / box.width) * w,
      ((e.clientY - box.top) / box.height) * h,
    );
  };
  return (
    <div
      className="relative w-full overflow-hidden rounded border border-border bg-black"
      style={{ aspectRatio: `${w} / ${h}` }}
    >
      <img
        src={src}
        alt=""
        className="absolute inset-0 h-full w-full"
        draggable={false}
      />
      {layers}
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className={cn(
          "absolute inset-0 h-full w-full",
          onPick && "cursor-crosshair",
        )}
        onClick={click}
      >
        {children}
      </svg>
    </div>
  );
}

function SaveBar({
  changed,
  busy,
  error,
  save,
  discard,
  canUndo,
  undo,
  children,
}: {
  changed: boolean;
  busy: boolean;
  error: unknown;
  save: () => void;
  discard: () => void;
  canUndo: boolean;
  undo: () => void;
  children?: ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center gap-2 text-[12px] text-muted-foreground">
      {children}
      <span className="ml-auto" />
      {changed && <span style={{ color: NEW }}>Not saved</span>}
      <Button disabled={!changed || busy} variant="primary" onClick={save}>
        Save key
      </Button>
      <Button disabled={!changed || busy} onClick={discard}>
        Discard
      </Button>
      <Button
        disabled={changed || busy || !canUndo}
        variant="ghost"
        onClick={undo}
      >
        Undo last save
      </Button>
      {error ? (
        <p className="m-0 w-full text-[13px] text-destructive">
          {String(error)}
        </p>
      ) : null}
    </div>
  );
}

type Saver = {
  save: (key: Key) => void;
  busy: boolean;
  error: unknown;
  undo: () => void;
  canUndo: boolean;
};

const near = (points: Point[], x: number, y: number, r: number) => {
  let best = -1;
  let bestD = r;
  points.forEach((p, i) => {
    const d = Math.hypot(p.x_px - x, p.y_px - y);
    if (d <= bestD) {
      best = i;
      bestD = d;
    }
  });
  return best;
};

const MODES = [
  { mode: "good", label: "Good", key: "g" },
  { mode: "bad", label: "Bad", key: "b" },
  { mode: "clear", label: "Clear", key: "c" },
] as const;

/** Grid selection: squares on the overview marked good or bad; a pick within
 * the hit radius of a good one is a hit. */
function PointsEditor({
  d,
  e,
  saver,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "points" }>;
  saver: Saver;
}) {
  const [good, setGood] = useState(e.good);
  const [bad, setBad] = useState(e.bad);
  const [radius, setRadius] = useState(e.hit_radius_px);
  const [mode, setMode] = useState<"good" | "bad" | "clear">("good");
  useEffect(() => {
    setGood(e.good);
    setBad(e.bad);
    setRadius(e.hit_radius_px);
  }, [e]);
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName))
        return;
      const m = MODES.find((x) => x.key === ev.key.toLowerCase());
      if (m && !ev.metaKey && !ev.ctrlKey) setMode(m.mode);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  if (!e.picture)
    return (
      <p className="text-[13px] text-destructive">
        The case's overview is missing.
      </p>
    );
  const changed =
    JSON.stringify(good) !== JSON.stringify(e.good) ||
    JSON.stringify(bad) !== JSON.stringify(e.bad) ||
    radius !== e.hit_radius_px;
  const pick = (x: number, y: number) => {
    const g = near(good, x, y, radius);
    const b = near(bad, x, y, radius);
    // the square clicked on, if any, keeps what it was (its number) and moves
    const hit: Point | null = g >= 0 ? good[g] : b >= 0 ? bad[b] : null;
    const nextGood = good.filter((_, i) => i !== g);
    const nextBad = bad.filter((_, i) => i !== b);
    const point: Point = hit ?? {
      x_px: Math.round(x * 10) / 10,
      y_px: Math.round(y * 10) / 10,
      from: "review",
    };
    if (mode === "good") nextGood.push(point);
    if (mode === "bad") nextBad.push(point);
    setGood(nextGood);
    setBad(nextBad);
  };
  const stroke = e.picture.size[0] / 400;
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2 text-[12px] text-muted-foreground">
        Click a square to mark it:
        {MODES.map((m) => (
          <Button
            key={m.mode}
            variant={mode === m.mode ? "primary" : "default"}
            onClick={() => setMode(m.mode)}
            title={`${m.label} (${m.key.toUpperCase()})`}
          >
            {m.label}
          </Button>
        ))}
        <label className="ml-2 flex items-center gap-2">
          Hit radius
          <input
            type="range"
            min={10}
            max={Math.round(e.picture.size[0] / 10)}
            value={radius}
            onChange={(ev) => setRadius(Number(ev.target.value))}
          />
          {radius} px
        </label>
      </div>
      <Canvas
        src={imageUrl(d.id, e.picture.path)}
        size={e.picture.size}
        onPick={pick}
      >
        {good.map((p, i) => (
          <circle
            key={`g${i}`}
            cx={p.x_px}
            cy={p.y_px}
            r={radius}
            fill={`${GOOD}22`}
            stroke={GOOD}
            strokeWidth={stroke}
          />
        ))}
        {bad.map((p, i) => (
          <circle
            key={`b${i}`}
            cx={p.x_px}
            cy={p.y_px}
            r={radius}
            fill={`${BAD}22`}
            stroke={BAD}
            strokeWidth={stroke}
          />
        ))}
      </Canvas>
      <SaveBar
        changed={changed}
        busy={saver.busy}
        error={saver.error}
        save={() => saver.save({ ...d.key, good, bad, hit_radius_px: radius })}
        discard={() => {
          setGood(e.good);
          setBad(e.bad);
          setRadius(e.hit_radius_px);
        }}
        canUndo={saver.canUndo}
        undo={saver.undo}
      >
        <span>
          <span style={{ color: GOOD }}>{good.length} good</span> ·{" "}
          <span style={{ color: BAD }}>{bad.length} bad</span>
        </span>
      </SaveBar>
    </div>
  );
}

/** Site placement: the FIB image with the key's masks (green: a lamella
 * centred here is fine, red: costly) and its target; a click moves it. */
function TargetEditor({
  d,
  e,
  saver,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "target" }>;
  saver: Saver;
}) {
  const [target, setTarget] = useState(e.target_px);
  const [masks, setMasks] = useState({ ok: true, bad: true });
  useEffect(() => setTarget(e.target_px), [e]);
  if (!e.picture)
    return (
      <p className="text-[13px] text-destructive">
        The case's FIB image is missing.
      </p>
    );
  const [w] = e.picture.size;
  const changed = JSON.stringify(target) !== JSON.stringify(e.target_px);
  const px = e.pixel_size_um ? 1 / e.pixel_size_um : null;
  const lam = e.lamella_um;
  const width = px && lam.width ? lam.width * px : 0;
  const gap = px && lam.spacing ? lam.spacing * px : 0;
  const upper =
    px && lam.upper_trench_height ? lam.upper_trench_height * px : 0;
  const lower =
    px && lam.lower_trench_height ? lam.lower_trench_height * px : 0;
  const stroke = w / 400;
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-3 text-[12px] text-muted-foreground">
        Click to move the target.
        {(["ok", "bad"] as const).map(
          (m) =>
            e.masks[m] && (
              <label key={m} className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={masks[m]}
                  onChange={(ev) =>
                    setMasks({ ...masks, [m]: ev.target.checked })
                  }
                />
                <span style={{ color: m === "ok" ? GOOD : BAD }}>
                  {m === "ok" ? "Fine here" : "Costly here"}
                </span>
              </label>
            ),
        )}
      </div>
      <Canvas
        src={imageUrl(d.id, e.picture.path)}
        size={e.picture.size}
        onPick={(x, y) => setTarget({ x: Math.round(x), y: Math.round(y) })}
        layers={(["ok", "bad"] as const).map(
          (m) =>
            e.masks[m] &&
            masks[m] && (
              <img
                key={m}
                src={`${casePath(d.id)}/mask.png?path=${enc(e.masks[m]!)}&tint=${m}`}
                alt=""
                className="pointer-events-none absolute inset-0 h-full w-full"
              />
            ),
        )}
      >
        {target && (
          <g
            fill="none"
            stroke={target === e.target_px ? "#ffffff" : NEW}
            strokeWidth={stroke}
          >
            {width > 0 && (
              <>
                <rect
                  x={target.x - width / 2}
                  y={target.y - gap / 2 - upper}
                  width={width}
                  height={upper}
                />
                <rect
                  x={target.x - width / 2}
                  y={target.y + gap / 2}
                  width={width}
                  height={lower}
                />
              </>
            )}
            <path
              d={`M${target.x - stroke * 6} ${target.y}H${target.x + stroke * 6}M${target.x} ${target.y - stroke * 6}V${target.y + stroke * 6}`}
            />
          </g>
        )}
      </Canvas>
      <SaveBar
        changed={changed}
        busy={saver.busy}
        error={saver.error}
        save={() => saver.save({ ...d.key, target_px: target })}
        discard={() => setTarget(e.target_px)}
        canUndo={saver.canUndo}
        undo={saver.undo}
      >
        {target && (
          <span>
            Target ({Math.round(target.x)}, {Math.round(target.y)}) px
          </span>
        )}
      </SaveBar>
    </div>
  );
}

/** Polishing: the passes in order; the key is where stopping is right, one
 * pass or a span. A click sets one, shift-click stretches the span. */
function StopEditor({
  d,
  e,
  saver,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "stop" }>;
  saver: Saver;
}) {
  const [stop, setStop] = useState(e.stop_after);
  useEffect(() => setStop(e.stop_after), [e]);
  const names = e.passes.map((p) => p.name);
  const changed = JSON.stringify(stop) !== JSON.stringify(e.stop_after);
  const pick = (name: string, extend: boolean) => {
    if (!extend || !stop.length) return setStop([name]);
    const at = [...stop.map((s) => names.indexOf(s)), names.indexOf(name)];
    setStop(names.slice(Math.min(...at), Math.max(...at) + 1));
  };
  return (
    <div className="flex flex-col gap-2">
      <div className="text-[12px] text-muted-foreground">
        Click the pass after which stopping is right; shift-click to make it a
        span.
        {e.target_nm ? ` Target ${e.target_nm} nm.` : ""}
      </div>
      <div className="flex gap-3 overflow-x-auto pb-1">
        {e.passes.map((p) => {
          const on = stop.includes(p.name);
          return (
            <button
              key={p.name}
              onClick={(ev) => pick(p.name, ev.shiftKey)}
              className={cn(
                "flex w-[260px] shrink-0 cursor-pointer flex-col gap-1 rounded border-2 bg-transparent p-1.5 text-left",
                on
                  ? "border-[#3fb950]"
                  : "border-border hover:border-muted-foreground",
              )}
            >
              <span className="flex items-center text-[13px] font-semibold">
                {p.name}
                {on && (
                  <span className="ml-auto text-[12px]" style={{ color: GOOD }}>
                    stop here
                  </span>
                )}
              </span>
              {(["fib", "sem"] as const).map(
                (beam) =>
                  p.images[beam] && (
                    <img
                      key={beam}
                      src={imageUrl(d.id, p.images[beam]!)}
                      alt={`${p.name} ${beam}`}
                      className="w-full rounded bg-black"
                      draggable={false}
                    />
                  ),
              )}
            </button>
          );
        })}
      </div>
      <SaveBar
        changed={changed}
        busy={saver.busy}
        error={saver.error}
        save={() =>
          saver.save({
            ...d.key,
            stop_after: stop.length === 1 ? stop[0] : stop,
          })
        }
        discard={() => setStop(e.stop_after)}
        canUndo={saver.canUndo}
        undo={saver.undo}
      >
        <span>Stop after {stop.join(" – ") || "nothing"}</span>
      </SaveBar>
    </div>
  );
}

function ViewOnly({
  d,
  e,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "view" }>;
}) {
  return (
    <div className="flex flex-col gap-2">
      <p className="m-0 text-[12px] text-muted-foreground">
        No editor for {taskName(d.task)} yet: the key is below, edit it in
        case.yaml.
      </p>
      {e.picture && (
        <Canvas src={imageUrl(d.id, e.picture.path)} size={e.picture.size} />
      )}
    </div>
  );
}

// --- one case ---------------------------------------------------------------

function Fold({
  title,
  open,
  children,
}: {
  title: string;
  open?: boolean;
  children: ReactNode;
}) {
  return (
    <details
      open={open}
      className="rounded-md border border-border bg-card px-4 py-2"
    >
      <summary className="cursor-pointer text-[13px] font-semibold text-muted-foreground">
        {title}
      </summary>
      <div className="mt-2 flex flex-col gap-2">{children}</div>
    </details>
  );
}

function CaseView({ id }: { id: string }) {
  const client = useQueryClient();
  const detail = useQuery({
    queryKey: ["evals-casebook", id],
    queryFn: () => call<CaseDetail>(casePath(id)),
  });
  const done = (next: CaseDetail) => {
    client.setQueryData(["evals-casebook", id], next);
    client.invalidateQueries({ queryKey: ["evals-casebook-list"] });
  };
  const save = useMutation({
    mutationFn: (key: Key) => call<CaseDetail>(`${casePath(id)}/key`, { key }),
    onSuccess: done,
  });
  const undo = useMutation({
    mutationFn: () => call<CaseDetail>(`${casePath(id)}/undo`, {}),
    onSuccess: done,
  });
  if (detail.isError)
    return (
      <p className="p-4 text-[13px] text-destructive">{String(detail.error)}</p>
    );
  if (!detail.data)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">Reading the case…</p>
    );
  const d = detail.data;
  const e = d.editor;
  const saver: Saver = {
    save: save.mutate,
    busy: save.isPending || undo.isPending,
    error: save.error ?? undo.error,
    undo: () => undo.mutate(),
    canUndo: d.edits > 0 && d.last?.action === "edit",
  };
  const { run, experiment, item } = d.source;
  const sessions = d.source.agent_sessions ?? [];
  return (
    <div className="flex flex-col gap-3 p-4">
      <header className="flex flex-col gap-1">
        <h2 className="m-0 text-[16px] font-semibold">{taskName(d.task)}</h2>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-[13px] text-muted-foreground">
          <span>{d.id}</span>
          <Status status={d.status} />
          <span>{d.tier}</span>
          {experiment?.name && <span>experiment {experiment.name}</span>}
          {item?.name && <span>{item.name}</span>}
          {sessions.length > 0 && (
            <span title={sessions.map((s) => s.id).join(", ")}>
              agent session {sessions.map((s) => s.id.slice(0, 8)).join(", ")}
            </span>
          )}
          {d.source.simulator?.seed != null && (
            <span>sim seed {d.source.simulator.seed}</span>
          )}
          {d.edits > 0 && <span>{d.edits} key edits</span>}
        </div>
        {d.problems.map((p, i) => (
          <div key={i} className="text-[13px] text-destructive">
            {p}
          </div>
        ))}
      </header>
      <p className="m-0 max-w-[900px] text-[13px]">{d.brief}</p>
      {e.kind === "points" && <PointsEditor d={d} e={e} saver={saver} />}
      {e.kind === "target" && <TargetEditor d={d} e={e} saver={saver} />}
      {e.kind === "stop" && <StopEditor d={d} e={e} saver={saver} />}
      {e.kind === "view" && <ViewOnly d={d} e={e} />}
      <Fold title="The key as saved" open={e.kind === "view"}>
        <pre className="m-0 overflow-x-auto text-[12px] whitespace-pre-wrap">
          {d.key_text}
        </pre>
      </Fold>
      <Fold title="Where it came from">
        <pre className="m-0 overflow-x-auto text-[12px] whitespace-pre-wrap">
          {[
            experiment?.name && `experiment: ${experiment.name}`,
            experiment?.id && `experiment id: ${experiment.id}`,
            experiment?.path && `experiment folder: ${experiment.path}`,
            ...sessions.map(
              (s) =>
                `agent session: ${s.id}${s.folder ? `  (${s.folder})` : ""}`,
            ),
            item?.name &&
              `item: ${item.name}${item.id ? `  (${item.id})` : ""}`,
            run?.case && `eval run of: ${run.case}`,
            run?.folder && `eval run folder: ${run.folder}`,
            d.sample && `sample: ${d.sample}`,
            d.instrument && `instrument: ${d.instrument}`,
          ]
            .filter(Boolean)
            .join("\n")}
        </pre>
      </Fold>
    </div>
  );
}

export function CasesView() {
  const list = useQuery({
    queryKey: ["evals-casebook-list"],
    queryFn: () => call<{ root: string; cases: CaseRow[] }>("/evals/cases"),
  });
  const [picked, setPicked] = useState<string | null>(null);
  useEffect(() => {
    if (!picked && list.data?.cases.length) setPicked(list.data.cases[0].id);
  }, [picked, list.data]);
  if (list.isError)
    return (
      <p className="p-4 text-[13px] text-destructive">{String(list.error)}</p>
    );
  if (!list.data)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">
        Reading the cases…
      </p>
    );
  if (!list.data.root)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">
        No cases folder: start serve with --cases CASES.
      </p>
    );
  if (!list.data.cases.length)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">
        No cases in {list.data.root} yet.
      </p>
    );
  return (
    <div className="flex min-h-0 flex-1 flex-wrap items-stretch overflow-auto">
      <aside className="flex max-w-[300px] min-w-[240px] flex-[1_1_260px] flex-col gap-2 border-r border-border p-4">
        <CaseList rows={list.data.cases} picked={picked} pick={setPicked} />
      </aside>
      <div className="min-w-0 flex-[999_1_640px]">
        {picked && <CaseView key={picked} id={picked} />}
      </div>
    </div>
  );
}
