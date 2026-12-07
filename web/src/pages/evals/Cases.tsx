import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ListFilter, Search } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Popup } from "@/components/ui/popup";
import { cn } from "@/lib/utils";

// The cases: every case under the cases folder, viewed and its key edited in
// its task's own editor. Served by `python -m fibsem.ai.evals serve --cases
// CASES` on this computer. The picture is the page: the tools, the brief and
// where the case came from sit in a narrow column beside it.

type Key = Record<string, unknown>;

interface CaseRow {
  id: string;
  task: string;
  status: string;
  problems: number;
  experiment: string;
  item: string;
}

interface Picture {
  path: string;
  size: [number, number];
}

interface Point {
  x_px: number;
  y_px: number;
  [k: string]: unknown;
}

interface Pass {
  name: string;
  images: { sem?: string; fib?: string };
  measured_nm?: number | null;
  true_nm?: number | null;
  damage?: string | null;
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
      mask: string | null;
      target_px: { x: number; y: number } | null;
      tolerance_um: number;
      fiducial_px: { x: number; y: number } | null;
      pixel_size_um: number | null;
      lamella_um: Record<string, number>;
    }
  | {
      kind: "stop";
      passes: Pass[];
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
  folder: string;
  brief: string;
  status: string;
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
const QUIET = "#8b949e";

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

const statusColour = (status: string) =>
  status === "draft" ? NEW : status ? GOOD : QUIET;

function Dot({ colour, title }: { colour: string; title: string }) {
  return (
    <span
      title={title}
      className="inline-block h-2 w-2 shrink-0 rounded-full"
      style={{ background: colour }}
    />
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
  const [query, setQuery] = useState("");
  const [only, setOnly] = useState<{
    task: string | null;
    status: string | null;
  }>({ task: null, status: null });
  const allTasks = [...new Set(rows.map((r) => r.task))];
  const statuses = [...new Set(rows.map((r) => r.status || "none"))];
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const shown = rows.filter(
    (r) =>
      (only.task === null || r.task === only.task) &&
      (only.status === null || (r.status || "none") === only.status) &&
      words.every((w) =>
        [r.id, r.experiment, r.item, taskName(r.task)]
          .join(" ")
          .toLowerCase()
          .includes(w),
      ),
  );
  const tasks = allTasks.filter((t) => shown.some((r) => r.task === t));
  const filtered = only.task !== null || only.status !== null;
  const option = (on: boolean) =>
    cn(
      "flex cursor-pointer items-center gap-2 rounded border-0 bg-transparent px-2 py-1.5 text-left text-[13px] text-foreground hover:bg-accent",
      on && "bg-accent",
    );
  const group = (
    title: string,
    values: (string | null)[],
    field: "task" | "status",
    label: (v: string) => string,
  ) => (
    <>
      <div className="px-2 pt-1 pb-0.5 text-[11px] text-muted-foreground">
        {title}
      </div>
      {values.map((v) => (
        <button
          key={v ?? "all"}
          role="menuitemradio"
          aria-checked={only[field] === v}
          className={option(only[field] === v)}
          onClick={() => setOnly({ ...only, [field]: v })}
        >
          {v === null ? "All" : label(v)}
        </button>
      ))}
    </>
  );
  return (
    <nav className="flex flex-col gap-4">
      <div className="flex items-center gap-1">
        <label className="flex min-w-0 flex-1 items-center gap-1.5 rounded border border-input px-2 py-1 text-muted-foreground focus-within:border-primary">
          <Search size={14} className="shrink-0" />
          <input
            value={query}
            onChange={(ev) => setQuery(ev.target.value)}
            placeholder="Search"
            aria-label="Search cases"
            className="min-w-0 flex-1 border-0 bg-transparent text-[13px] text-foreground outline-none"
          />
        </label>
        <Popup
          label="Filter"
          align="right"
          side="below"
          className="top-[calc(100%+4px)] bottom-auto w-48"
          trigger={(isOpen, toggle) => (
            <button
              className={cn(
                "flex shrink-0 cursor-pointer items-center rounded border-0 bg-transparent p-1.5 hover:bg-accent",
                filtered ? "text-link" : "text-muted-foreground",
              )}
              title="Filter"
              aria-label="Filter"
              aria-haspopup="menu"
              aria-expanded={isOpen}
              onClick={toggle}
            >
              <ListFilter size={16} />
            </button>
          )}
        >
          {() => (
            <div role="menu" className="flex flex-col">
              {group("Task", [null, ...allTasks], "task", taskName)}
              <div className="my-1 border-t border-border" />
              {group("Status", [null, ...statuses], "status", (v) => v)}
            </div>
          )}
        </Popup>
      </div>
      {!shown.length && (
        <p className="m-0 px-2 text-[12px] text-muted-foreground">
          No cases match.
        </p>
      )}
      {tasks.map((task) => (
        <div key={task} className="flex flex-col gap-0.5">
          <div className="px-2 pb-1 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
            {taskName(task)}
          </div>
          {shown
            .filter((r) => r.task === task)
            .map((r) => (
              <button
                key={r.id}
                onClick={() => pick(r.id)}
                title={r.id}
                className={cn(
                  "flex cursor-pointer items-center gap-2 rounded border-0 px-2 py-1.5 text-left text-[13px] text-foreground",
                  r.id === picked
                    ? "bg-accent"
                    : "bg-transparent hover:bg-accent",
                )}
              >
                <Dot
                  colour={statusColour(r.status)}
                  title={r.status || "no status"}
                />
                <span className="truncate">{r.id}</span>
                {r.problems > 0 && (
                  <span className="ml-auto text-[11px] text-destructive">
                    {r.problems}
                  </span>
                )}
              </button>
            ))}
        </div>
      ))}
    </nav>
  );
}

// --- shared pieces ----------------------------------------------------------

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
      className="relative w-full overflow-hidden rounded bg-black"
      style={{
        aspectRatio: `${w} / ${h}`,
        width: `min(100%, calc((100vh - 120px) * ${w / h}))`,
      }}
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
        preserveAspectRatio="none"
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

type Saver = {
  save: (key: Key) => void;
  busy: boolean;
  error: unknown;
  undo: () => void;
  canUndo: boolean;
};

/** Save and Discard while there is a change; Undo of the last save when not. */
function SaveRow({
  changed,
  saver,
  save,
  discard,
}: {
  changed: boolean;
  saver: Saver;
  save: () => void;
  discard: () => void;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      {changed ? (
        <div className="flex gap-2">
          <Button disabled={saver.busy} variant="primary" onClick={save}>
            Save
          </Button>
          <Button disabled={saver.busy} variant="ghost" onClick={discard}>
            Discard
          </Button>
        </div>
      ) : (
        saver.canUndo && (
          <Button
            className="self-start"
            disabled={saver.busy}
            variant="ghost"
            onClick={saver.undo}
          >
            Undo last save
          </Button>
        )
      )}
      {saver.error ? (
        <p className="m-0 text-[12px] text-destructive">
          {String(saver.error)}
        </p>
      ) : null}
    </div>
  );
}

function Segmented<T extends string>({
  options,
  value,
  set,
}: {
  options: { value: T; label: string; colour?: string; hint?: string }[];
  value: T;
  set: (v: T) => void;
}) {
  return (
    <div className="flex rounded border border-border p-0.5">
      {options.map((o) => (
        <button
          key={o.value}
          title={o.hint}
          onClick={() => set(o.value)}
          className={cn(
            "flex-1 cursor-pointer rounded-sm border-0 px-2 py-1 text-[12px]",
            value === o.value
              ? "bg-accent text-foreground"
              : "bg-transparent text-muted-foreground hover:text-foreground",
          )}
        >
          <span
            style={
              value === o.value && o.colour ? { color: o.colour } : undefined
            }
          >
            {o.label}
          </span>
        </button>
      ))}
    </div>
  );
}

/** The page's two parts: the picture, and the column beside it. */
function Split({
  main,
  side,
  info,
}: {
  main: ReactNode;
  side: ReactNode;
  info: ReactNode;
}) {
  return (
    <div className="flex min-h-0 flex-1 flex-wrap gap-4">
      <div className="min-w-0 flex-[999_1_560px]">{main}</div>
      <aside className="flex flex-[1_1_240px] flex-col gap-5 text-[12px] lg:max-w-[280px]">
        {side}
        {info}
      </aside>
    </div>
  );
}

// --- the editors ------------------------------------------------------------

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

type Mark = "good" | "bad" | "clear";
const MARKS: { value: Mark; label: string; colour?: string; hint: string }[] = [
  {
    value: "good",
    label: "Good",
    colour: GOOD,
    hint: "Click a square to mark it good (G)",
  },
  {
    value: "bad",
    label: "Bad",
    colour: BAD,
    hint: "Click a square to mark it bad (B)",
  },
  {
    value: "clear",
    label: "Clear",
    hint: "Click a square to take it out of the key (C)",
  },
];

function useKeys(keys: Record<string, () => void>) {
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName))
        return;
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const run = keys[ev.key.toLowerCase()] ?? keys[ev.key];
      if (run) {
        ev.preventDefault();
        run();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });
}

/** Grid selection: squares on the overview marked good or bad; a pick within
 * the hit radius of a good one is a hit. */
function PointsEditor({
  d,
  e,
  saver,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "points" }>;
  saver: Saver;
  info: ReactNode;
}) {
  const [good, setGood] = useState(e.good);
  const [bad, setBad] = useState(e.bad);
  const [radius, setRadius] = useState(e.hit_radius_px);
  const [mark, setMark] = useState<Mark>("good");
  useEffect(() => {
    setGood(e.good);
    setBad(e.bad);
    setRadius(e.hit_radius_px);
  }, [e]);
  useKeys({
    g: () => setMark("good"),
    b: () => setMark("bad"),
    c: () => setMark("clear"),
  });
  if (!e.picture)
    return (
      <p className="text-[13px] text-destructive">The overview is missing.</p>
    );
  const changed =
    JSON.stringify(good) !== JSON.stringify(e.good) ||
    JSON.stringify(bad) !== JSON.stringify(e.bad) ||
    radius !== e.hit_radius_px;
  const pick = (x: number, y: number) => {
    const g = near(good, x, y, radius);
    const b = near(bad, x, y, radius);
    // the square clicked on keeps what it was (its number) and moves
    const hit: Point | null = g >= 0 ? good[g] : b >= 0 ? bad[b] : null;
    const nextGood = good.filter((_, i) => i !== g);
    const nextBad = bad.filter((_, i) => i !== b);
    const point: Point = hit ?? {
      x_px: Math.round(x * 10) / 10,
      y_px: Math.round(y * 10) / 10,
      from: "review",
    };
    if (mark === "good") nextGood.push(point);
    if (mark === "bad") nextBad.push(point);
    setGood(nextGood);
    setBad(nextBad);
  };
  const stroke = e.picture.size[0] / 400;
  const circles = (points: Point[], colour: string) =>
    points.map((p, i) => (
      <circle
        key={i}
        cx={p.x_px}
        cy={p.y_px}
        r={radius}
        fill={`${colour}22`}
        stroke={colour}
        strokeWidth={stroke}
      />
    ));
  return (
    <Split
      main={
        <Canvas
          src={imageUrl(d.id, e.picture.path)}
          size={e.picture.size}
          onPick={pick}
        >
          {circles(good, GOOD)}
          {circles(bad, BAD)}
        </Canvas>
      }
      side={
        <>
          <Segmented options={MARKS} value={mark} set={setMark} />
          <label className="flex flex-col gap-1 text-muted-foreground">
            <span className="flex">
              Hit radius
              <span className="ml-auto text-foreground">{radius} px</span>
            </span>
            <input
              type="range"
              min={10}
              max={Math.round(e.picture.size[0] / 10)}
              value={radius}
              onChange={(ev) => setRadius(Number(ev.target.value))}
            />
          </label>
          <div>
            <span style={{ color: GOOD }}>{good.length} good</span>
            <span className="text-muted-foreground"> · </span>
            <span style={{ color: BAD }}>{bad.length} bad</span>
          </div>
          <SaveRow
            changed={changed}
            saver={saver}
            save={() =>
              saver.save({ ...d.key, good, bad, hit_radius_px: radius })
            }
            discard={() => {
              setGood(e.good);
              setBad(e.bad);
              setRadius(e.hit_radius_px);
            }}
          />
        </>
      }
      info={info}
    />
  );
}

/** Site placement: the FIB image, the key's mask on a simulator case (green:
 * a lamella centred here passes), and the person's marks for the lamella and
 * the fiducial; a click moves the chosen mark. Pass or fail: each mark
 * hits within the tolerance (the lamella by the mask where there is one). */
function TargetEditor({
  d,
  e,
  saver,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "target" }>;
  saver: Saver;
  info: ReactNode;
}) {
  const [target, setTarget] = useState(e.target_px);
  const [fiducial, setFiducial] = useState(e.fiducial_px);
  const [tolerance, setTolerance] = useState(e.tolerance_um);
  const [mark, setMark] = useState<"lamella" | "fiducial">("lamella");
  const [masks, setMasks] = useState(true);
  const reset = () => {
    setTarget(e.target_px);
    setFiducial(e.fiducial_px);
    setTolerance(e.tolerance_um);
  };
  useEffect(reset, [e]);
  // a simulator case scores the lamella by its mask; a real one by the mark
  const masked = !!e.mask;
  // the tolerance counts for the lamella mark without a mask, and the fiducial mark
  const tolerant = !masked || !!fiducial;
  useKeys({
    m: () => setMasks((m) => !m),
    l: () => setMark("lamella"),
    f: () => setMark("fiducial"),
  });
  if (!e.picture)
    return (
      <p className="text-[13px] text-destructive">The FIB image is missing.</p>
    );
  const changed =
    JSON.stringify(target) !== JSON.stringify(e.target_px) ||
    JSON.stringify(fiducial) !== JSON.stringify(e.fiducial_px) ||
    (tolerant && tolerance !== e.tolerance_um);
  const px = e.pixel_size_um ? 1 / e.pixel_size_um : 0;
  const lam = e.lamella_um;
  const um = (name: string) => (lam[name] ?? 0) * px;
  const [width, gap, upper, lower] = [
    um("width"),
    um("spacing"),
    um("upper_trench_height"),
    um("lower_trench_height"),
  ];
  const [fidX, fidH] = [um("fiducial_offset_x"), um("fiducial_height")];
  // where the fiducial goes: the person's mark, else the protocol's offset
  const fid =
    fiducial ??
    (target && fidH > 0 ? { x: target.x + fidX, y: target.y } : null);
  const stroke = e.picture.size[0] / 400;
  const pick = (x: number, y: number) => {
    const at = { x: Math.round(x), y: Math.round(y) };
    if (mark === "lamella") setTarget(at);
    else setFiducial(at);
  };
  return (
    <Split
      main={
        <Canvas
          src={imageUrl(d.id, e.picture.path)}
          size={e.picture.size}
          onPick={pick}
          layers={
            masks &&
            e.mask && (
              <img
                src={`${casePath(d.id)}/mask.png?path=${enc(e.mask)}`}
                alt=""
                className="pointer-events-none absolute inset-0 h-full w-full"
              />
            )
          }
        >
          {target && (
            <g
              fill="none"
              stroke={changed ? NEW : "#ffffff"}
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
              {!masked && px > 0 && (
                <circle
                  cx={target.x}
                  cy={target.y}
                  r={tolerance * px}
                  strokeDasharray={`${stroke * 2} ${stroke * 2}`}
                  opacity={0.7}
                />
              )}
              <path
                d={`M${target.x - stroke * 6} ${target.y}H${target.x + stroke * 6}M${target.x} ${target.y - stroke * 6}V${target.y + stroke * 6}`}
              />
            </g>
          )}
          {fiducial && px > 0 && (
            <circle
              cx={fiducial.x}
              cy={fiducial.y}
              r={tolerance * px}
              fill="none"
              stroke="#58a6ff"
              strokeWidth={stroke}
              strokeDasharray={`${stroke * 2} ${stroke * 2}`}
              opacity={0.7}
            />
          )}
          {fid && fidH > 0 && (
            <rect
              x={fid.x - fidH / 2}
              y={fid.y - fidH / 2}
              width={fidH}
              height={fidH}
              fill="none"
              stroke={fiducial ? "#58a6ff" : "#ffffff"}
              strokeWidth={stroke}
              strokeDasharray={
                fiducial ? undefined : `${stroke * 3} ${stroke * 2}`
              }
            />
          )}
        </Canvas>
      }
      side={
        <>
          <Segmented
            options={[
              {
                value: "lamella",
                label: "Lamella",
                hint: "Click to place the lamella's centre (L)",
              },
              {
                value: "fiducial",
                label: "Fiducial",
                hint: "Click to place the fiducial (F)",
              },
            ]}
            value={mark}
            set={setMark}
          />
          {target && (
            <div className="flex flex-col gap-0.5">
              <span>
                Lamella {Math.round(target.x)}, {Math.round(target.y)} px
              </span>
              <span className="text-muted-foreground">
                Fiducial{" "}
                {fiducial ? (
                  <>
                    {fiducial.x}, {fiducial.y} px{" "}
                    <button
                      className="cursor-pointer border-0 bg-transparent p-0 text-[12px] text-link"
                      onClick={() => setFiducial(null)}
                    >
                      reset
                    </button>
                  </>
                ) : (
                  <span title="Without a mark only the lamella is scored">
                    not marked
                  </span>
                )}
              </span>
            </div>
          )}
          {masked && (
            <label
              className="flex items-center gap-2 text-muted-foreground"
              title="Show the key's mask (M)"
            >
              <input
                type="checkbox"
                checked={masks}
                onChange={(ev) => setMasks(ev.target.checked)}
              />
              <span>
                <span style={{ color: GOOD }}>Mask</span>: lamella centres that
                pass
              </span>
            </label>
          )}
          {tolerant && (
            <label className="flex flex-col gap-1 text-muted-foreground">
              <span className="flex">
                Hit within
                <span className="ml-auto text-foreground">
                  {tolerance.toFixed(1)} µm
                </span>
              </span>
              <input
                type="range"
                min={0.5}
                max={10}
                step={0.5}
                value={tolerance}
                onChange={(ev) => setTolerance(Number(ev.target.value))}
              />
            </label>
          )}
          <SaveRow
            changed={changed}
            saver={saver}
            save={() => {
              const key: Key = { ...d.key, target_px: target };
              if (fiducial) key.fiducial_px = fiducial;
              else delete key.fiducial_px;
              if (tolerant) key.tolerance_um = tolerance;
              saver.save(key);
            }}
            discard={reset}
          />
        </>
      }
      info={info}
    />
  );
}

const nm = (value?: number | null) =>
  value == null ? "-" : `${Math.round(value)} nm`;

/** Polishing: one pass large, the passes below in order. The key is where
 * stopping is right, one pass or a span. */
function StopEditor({
  d,
  e,
  saver,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "stop" }>;
  saver: Saver;
  info: ReactNode;
}) {
  const names = e.passes.map((p) => p.name);
  const [stop, setStop] = useState(e.stop_after);
  const [at, setAt] = useState(() =>
    Math.max(names.indexOf(e.stop_after[0] ?? ""), 0),
  );
  useEffect(() => setStop(e.stop_after), [e]);
  const step = (by: number) =>
    setAt((i) => Math.min(Math.max(i + by, 0), names.length - 1));
  useKeys({ arrowleft: () => step(-1), arrowright: () => step(1) });
  const pass = e.passes[at];
  if (!pass)
    return (
      <p className="text-[13px] text-destructive">The case has no passes.</p>
    );
  const changed = JSON.stringify(stop) !== JSON.stringify(e.stop_after);
  const span = (name: string) => {
    if (!stop.length) return [name];
    const ends = [...stop.map((s) => names.indexOf(s)), names.indexOf(name)];
    return names.slice(Math.min(...ends), Math.max(...ends) + 1);
  };
  const beams = (["fib", "sem"] as const).filter((b) => pass.images[b]);
  return (
    <Split
      main={
        <div className="flex flex-col gap-3">
          <div
            className="grid gap-2"
            style={{
              gridTemplateColumns: `repeat(${beams.length}, minmax(0, 1fr))`,
            }}
          >
            {beams.map((b) => (
              <img
                key={b}
                src={imageUrl(d.id, pass.images[b]!)}
                alt={`${pass.name} ${b}`}
                className="w-full rounded bg-black"
                draggable={false}
              />
            ))}
          </div>
          <div className="flex gap-1.5 overflow-x-auto pb-1">
            {e.passes.map((p, i) => {
              const keyed = stop.includes(p.name);
              return (
                <button
                  key={p.name}
                  onClick={(ev) =>
                    ev.shiftKey ? setStop(span(p.name)) : setAt(i)
                  }
                  title={`${p.name}: measured ${nm(p.measured_nm)}${p.true_nm != null ? `, true ${nm(p.true_nm)}` : ""}`}
                  className={cn(
                    "flex w-[92px] shrink-0 cursor-pointer flex-col gap-1 rounded border-2 bg-transparent p-1 text-left",
                    i === at
                      ? "border-primary"
                      : "border-transparent hover:border-border",
                  )}
                >
                  {p.images.fib && (
                    <img
                      src={imageUrl(d.id, p.images.fib)}
                      alt=""
                      className="w-full rounded bg-black"
                      draggable={false}
                    />
                  )}
                  <span className="flex items-center gap-1 text-[11px]">
                    {p.name}
                    {keyed && (
                      <Dot colour={GOOD} title="stopping here is right" />
                    )}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      }
      side={
        <>
          <div className="flex flex-col gap-1">
            <div className="text-[14px] font-semibold">{pass.name}</div>
            <div className="text-muted-foreground">
              measured {nm(pass.measured_nm)}
              {pass.true_nm != null && <> · true {nm(pass.true_nm)}</>}
              {e.target_nm ? <> · target {e.target_nm} nm</> : null}
            </div>
            {pass.damage && (
              <div style={{ color: BAD }}>damage: {pass.damage}</div>
            )}
          </div>
          <div className="flex gap-2">
            <Button
              variant={
                stop.length === 1 && stop[0] === pass.name
                  ? "primary"
                  : "default"
              }
              onClick={() => setStop([pass.name])}
            >
              Stop here
            </Button>
            <Button
              variant="ghost"
              title="Shift-click a pass below to do the same"
              onClick={() => setStop(span(pass.name))}
            >
              Widen to here
            </Button>
          </div>
          <div>
            Stop after{" "}
            <span style={{ color: GOOD }}>
              {stop.length ? stop.join(" – ") : "nothing"}
            </span>
          </div>
          <SaveRow
            changed={changed}
            saver={saver}
            save={() =>
              saver.save({
                ...d.key,
                stop_after: stop.length === 1 ? stop[0] : stop,
              })
            }
            discard={() => setStop(e.stop_after)}
          />
        </>
      }
      info={info}
    />
  );
}

function ViewOnly({
  d,
  e,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "view" }>;
  info: ReactNode;
}) {
  return (
    <Split
      main={
        e.picture ? (
          <Canvas src={imageUrl(d.id, e.picture.path)} size={e.picture.size} />
        ) : null
      }
      side={
        <div className="flex flex-col gap-1">
          <span className="text-muted-foreground">
            Key (no editor yet: edit case.yaml)
          </span>
          <pre className="m-0 overflow-x-auto text-[11px] whitespace-pre-wrap">
            {d.key_text}
          </pre>
        </div>
      }
      info={info}
    />
  );
}

// --- one case ---------------------------------------------------------------

/** The brief, and where the case came from, as quiet rows. */
type Row = [string, string | null | undefined];

/** A folder by its last part; the whole path shows on hover. */
const folderName = (path?: string | null) =>
  path ? path.replace(/\/+$/, "").split(/[\\/]/).pop() : path;

/** One titled group of rows: each label over its value. */
function Section({
  title,
  rows,
  children,
}: {
  title: string;
  rows?: Row[];
  children?: ReactNode;
}) {
  const shown = (rows ?? []).filter(([, value]) => value);
  if (!shown.length && !children) return null;
  return (
    <section className="flex flex-col gap-2">
      <h3 className="m-0 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
        {title}
      </h3>
      {children}
      {shown.map(([label, value], i) => (
        <div key={i} className="flex flex-col">
          <span className="text-[11px] text-muted-foreground">{label}</span>
          <span className="truncate" title={value ?? undefined}>
            {label.endsWith("folder") || label === "Made from"
              ? folderName(value)
              : value}
          </span>
        </div>
      ))}
    </section>
  );
}

/** The brief and where the case came from. */
function Info({ d }: { d: CaseDetail }) {
  const { experiment, item } = d.source;
  const sessions = d.source.agent_sessions ?? [];
  return (
    <div className="flex flex-col gap-5 border-t border-border pt-4">
      <Section title="Brief">
        <p className="m-0 leading-relaxed text-muted-foreground">{d.brief}</p>
      </Section>
      <Section
        title="Experiment"
        rows={[
          ["Name", experiment?.name],
          ["Id", experiment?.id],
          ["Experiment folder", experiment?.path],
          ["Lamella", item?.name],
          ["Sample", d.sample],
          ["Instrument", d.instrument],
        ]}
      />
      <Section
        title="Agent"
        rows={sessions.flatMap((s): Row[] => [
          ["Session", s.id],
          ["Session folder", s.folder],
        ])}
      />
    </div>
  );
}

/** One line over the picture: what the case is and where it lives. */
function CaseBar({ d }: { d: CaseDetail }) {
  const { run, simulator } = d.source;
  const rows: Row[] = [
    ["Task", taskName(d.task)],
    ["Kind", d.tier],
    ["Status", d.status],
    ["Key edits", d.edits ? String(d.edits) : null],
    ["Sim seed", simulator?.seed != null ? String(simulator.seed) : null],
    ["Made from", run?.folder ? folderName(run.folder) : null],
    ["Case folder", folderName(d.folder)],
  ];
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-1 rounded-md border border-border bg-muted/40 px-3 py-1.5 text-[12px]">
      {rows
        .filter(([, value]) => value)
        .map(([label, value], i) => (
          <span key={i} className="flex min-w-0 gap-1.5">
            <span className="text-muted-foreground">{label}</span>
            <span className="truncate" title={value ?? undefined}>
              {value}
            </span>
          </span>
        ))}
    </div>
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
  const info = <Info d={d} />;
  return (
    <div className="flex flex-col gap-3 p-4">
      <header className="flex items-center gap-2">
        <Dot colour={statusColour(d.status)} title={d.status || "no status"} />
        <h2 className="m-0 truncate text-[15px] font-semibold">{d.id}</h2>
      </header>
      <CaseBar d={d} />
      {d.problems.map((p, i) => (
        <div key={i} className="text-[12px] text-destructive">
          {p}
        </div>
      ))}
      {e.kind === "points" && (
        <PointsEditor d={d} e={e} saver={saver} info={info} />
      )}
      {e.kind === "target" && (
        <TargetEditor d={d} e={e} saver={saver} info={info} />
      )}
      {e.kind === "stop" && (
        <StopEditor d={d} e={e} saver={saver} info={info} />
      )}
      {e.kind === "view" && <ViewOnly d={d} e={e} info={info} />}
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
    <div className="flex min-h-0 flex-1 overflow-auto">
      <aside className="w-[240px] shrink-0 border-r border-border p-3">
        <CaseList rows={list.data.cases} picked={picked} pick={setPicked} />
      </aside>
      <div className="min-w-0 flex-1">
        {picked && <CaseView key={picked} id={picked} />}
      </div>
    </div>
  );
}
