import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CircleCheck, CircleDashed, ListFilter, Search } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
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
      pixel_size_um: number | null;
      max_picks: number;
      min_good_fraction: number;
    }
  | {
      kind: "target";
      picture: Picture | null;
      target_px: { x: number; y: number } | null;
      tolerance_um: number;
      neighbours_px?: { x: number; y: number }[];
      pixel_size_um: number | null;
      lamella_um: Record<string, number>;
    }
  | {
      kind: "stop";
      passes: Pass[];
      stop_after: string[];
      target_nm: number | null;
    }
  | {
      kind: "pair";
      sem: Picture | null;
      picture: Picture | null;
      target_px: { x: number; y: number } | null;
      tolerance_um: number;
      pixel_size_um: number | null;
    }
  | { kind: "view"; picture: Picture | null };

interface Source {
  experiment?: { id?: string; name?: string; path?: string };
  agent_sessions?: { id: string; folder?: string }[];
  item?: { name?: string; id?: string };
  run?: { case?: string; folder?: string };
  simulator?: { seed?: number };
}

interface AgentFile {
  name: string;
  path: string | null;
  bytes: number | null;
  kind: "image" | "text" | null;
}

interface CaseDetail {
  id: string;
  task: string;
  tier: string;
  folder: string;
  brief: string;
  brief_own: boolean;
  status: string;
  problems: string[];
  source: Source;
  sample: string;
  instrument: string;
  key: Key;
  key_text: string;
  editor: Editor;
  edits: number;
  files: AgentFile[];
  values: [string, string][];
  last: { id: string; action: string } | null;
}

const TASKS: Record<string, string> = {
  "grid-selection": "Grid selection",
  "site-placement": "Site placement",
  "site-coincidence": "Site coincidence",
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

/** A case's status as an icon: ready (checked), draft (dashed), or none. */
function StatusIcon({ status }: { status: string }) {
  if (status === "ready")
    return (
      <span title="Ready" className="flex shrink-0">
        <CircleCheck size={14} color={GOOD} />
      </span>
    );
  if (status === "draft")
    return (
      <span title="Draft: not checked yet" className="flex shrink-0">
        <CircleDashed size={14} className="text-muted-foreground" />
      </span>
    );
  return <span className="w-[14px] shrink-0" />;
}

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
                <StatusIcon status={r.status} />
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
  onDrag,
  children,
  layers,
}: {
  src: string;
  size: [number, number];
  onPick?: (x: number, y: number) => void;
  /** Press, then move while held: the image px under the pointer, and how
   * many image px one screen px is (to grab a mark near the pointer). */
  onDrag?: (x: number, y: number, first: boolean, perScreenPx: number) => void;
  children?: ReactNode;
  layers?: ReactNode;
}) {
  const [w, h] = size;
  const [held, setHeld] = useState(false);
  const at = (e: React.MouseEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return [
      ((e.clientX - box.left) / box.width) * w,
      ((e.clientY - box.top) / box.height) * h,
      w / box.width,
    ] as const;
  };
  const click = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!onPick || onDrag) return;
    const [x, y] = at(e);
    onPick(x, y);
  };
  const down = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!onDrag || e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setHeld(true);
    const [x, y, scale] = at(e);
    onDrag(x, y, true, scale);
  };
  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!onDrag || !held) return;
    const [x, y, scale] = at(e);
    onDrag(x, y, false, scale);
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
          (onPick || onDrag) && "cursor-crosshair",
          held && "cursor-grabbing",
        )}
        onClick={click}
        onPointerDown={down}
        onPointerMove={move}
        onPointerUp={() => setHeld(false)}
        onPointerCancel={() => setHeld(false)}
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
  scoring,
  info,
}: {
  main: ReactNode;
  side: ReactNode;
  scoring?: ReactNode;
  info: Panel;
}) {
  return (
    <div className="flex min-h-0 flex-1 flex-wrap gap-4">
      <div className="min-w-0 flex-[999_1_560px]">{main}</div>
      <aside className="flex flex-[1_1_240px] flex-col gap-5 text-[12px] lg:max-w-[280px]">
        {info(side, scoring)}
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
  info: Panel;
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
      scoring={
        <div className="flex flex-col gap-2">
          <Stepper
            label="A pick hits within"
            title="How far from a marked square's centre a pick still counts as that square"
            value={radius}
            text={
              e.pixel_size_um
                ? `${Math.round(radius * e.pixel_size_um)} µm`
                : `${radius} px`
            }
            step={
              e.pixel_size_um
                ? Math.max(1, Math.round(5 / e.pixel_size_um))
                : 10
            }
            min={5}
            max={Math.round(e.picture.size[0] / 8)}
            set={(v) => setRadius(Math.round(v))}
          />
          <p className="m-0 leading-relaxed text-muted-foreground">
            The agent's first {e.max_picks} picks count. It passes when at least{" "}
            {Math.round(e.min_good_fraction * 100)}% of them are different good
            squares, and at least one is. A pick on a bad square or an unmarked
            one counts against it.
          </p>
        </div>
      }
      info={info}
    />
  );
}

/** Site placement: the FIB image and the person's lamella mark with the
 * protocol's milling drawn around it; drag it to move it. */
function TargetEditor({
  d,
  e,
  saver,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "target" }>;
  saver: Saver;
  info: Panel;
}) {
  const [target, setTarget] = useState(e.target_px);
  const [tolerance, setTolerance] = useState(e.tolerance_um);
  const reset = () => {
    setTarget(e.target_px);
    setTolerance(e.tolerance_um);
  };
  useEffect(reset, [e]);
  if (!e.picture)
    return (
      <p className="text-[13px] text-destructive">The FIB image is missing.</p>
    );
  const moved = JSON.stringify(target) !== JSON.stringify(e.target_px);
  const changed = moved || tolerance !== e.tolerance_um;
  const px = e.pixel_size_um ? 1 / e.pixel_size_um : 0;
  const stroke = e.picture.size[0] / 400;
  const drag = (x: number, y: number) =>
    setTarget({ x: Math.round(x), y: Math.round(y) });
  return (
    <Split
      main={
        <Canvas
          src={imageUrl(d.id, e.picture.path)}
          size={e.picture.size}
          onDrag={drag}
        >
          {(e.neighbours_px ?? []).map((n, i) => (
            <Footprint
              key={i}
              at={n}
              lam={e.lamella_um}
              px={px}
              stroke={stroke}
              colour="#8b949e"
              dim
            />
          ))}
          {target && px > 0 && (
            <>
              <Footprint
                at={target}
                lam={e.lamella_um}
                px={px}
                stroke={stroke}
                colour={moved ? NEW : "#ffffff"}
                fiducial
              />
              <circle
                cx={target.x}
                cy={target.y}
                r={tolerance * px}
                fill="none"
                stroke={moved ? NEW : "#ffffff"}
                strokeWidth={stroke}
                strokeDasharray={`${stroke * 2} ${stroke * 2}`}
                opacity={0.7}
              />
            </>
          )}
        </Canvas>
      }
      side={
        <>
          <p className="m-0 text-muted-foreground">
            Drag the lamella to where you would place it.
          </p>
          <SaveRow
            changed={changed}
            saver={saver}
            save={() => {
              const key: Key = { ...d.key, target_px: target };
              delete key.fiducial_px;
              key.tolerance_um = tolerance;
              saver.save(key);
            }}
            discard={reset}
          />
        </>
      }
      scoring={
        <div className="flex flex-col gap-2">
          <Stepper
            label="Lamella hits within"
            title="The agent's lamella hits when it is this close"
            value={tolerance}
            text={`${tolerance} µm`}
            step={0.5}
            min={0.5}
            max={10}
            set={setTolerance}
          />
          <p className="m-0 leading-relaxed text-muted-foreground">
            The fiducial passes when it is wholly inside the image and clear of
            this lamella's milling (the dashed box) and each neighbour's. Both
            must pass.
          </p>
        </div>
      }
      info={info}
    />
  );
}

/** Two images from one stage position: the SEM's centre, and where that
 * point is on the FIB image (the key, dragged). */
function PairEditor({
  d,
  e,
  saver,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "pair" }>;
  saver: Saver;
  info: Panel;
}) {
  const [target, setTarget] = useState(e.target_px);
  const [tolerance, setTolerance] = useState(e.tolerance_um);
  const reset = () => {
    setTarget(e.target_px);
    setTolerance(e.tolerance_um);
  };
  useEffect(reset, [e]);
  if (!e.picture || !e.sem)
    return (
      <p className="text-[13px] text-destructive">
        The {e.sem ? "FIB" : "SEM"} image is missing.
      </p>
    );
  const moved = JSON.stringify(target) !== JSON.stringify(e.target_px);
  const changed = moved || tolerance !== e.tolerance_um;
  const px = e.pixel_size_um ? 1 / e.pixel_size_um : 0;
  const [sw, sh] = e.sem.size;
  const semStroke = sw / 300;
  const stroke = e.picture.size[0] / 300;
  const arm = sw / 30;
  const colour = moved ? NEW : GOOD;
  return (
    <Split
      main={
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          <div className="flex flex-col gap-1">
            <span className="text-[12px] text-muted-foreground">
              SEM: its centre
            </span>
            <Canvas src={imageUrl(d.id, e.sem.path)} size={e.sem.size}>
              <path
                d={`M${sw / 2 - arm} ${sh / 2}H${sw / 2 + arm}M${sw / 2} ${sh / 2 - arm}V${sh / 2 + arm}`}
                stroke="#ffffff"
                strokeWidth={semStroke}
              />
            </Canvas>
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-[12px] text-muted-foreground">
              FIB: the same point
            </span>
            <Canvas
              src={imageUrl(d.id, e.picture.path)}
              size={e.picture.size}
              onDrag={(x, y) =>
                setTarget({ x: Math.round(x), y: Math.round(y) })
              }
            >
              {target && (
                <>
                  <path
                    d={`M${target.x - arm} ${target.y}H${target.x + arm}M${target.x} ${target.y - arm}V${target.y + arm}`}
                    stroke={colour}
                    strokeWidth={stroke}
                  />
                  {px > 0 && (
                    <circle
                      cx={target.x}
                      cy={target.y}
                      r={tolerance * px}
                      fill="none"
                      stroke={colour}
                      strokeWidth={stroke}
                      strokeDasharray={`${stroke * 2} ${stroke * 2}`}
                      opacity={0.7}
                    />
                  )}
                </>
              )}
            </Canvas>
          </div>
        </div>
      }
      side={
        <>
          <p className="m-0 text-muted-foreground">
            Drag the mark on the FIB image to the feature at the SEM image's
            centre.
          </p>
          <SaveRow
            changed={changed}
            saver={saver}
            save={() =>
              saver.save({
                ...d.key,
                target_px: target,
                tolerance_um: tolerance,
              })
            }
            discard={reset}
          />
        </>
      }
      scoring={
        <Stepper
          label="Answer hits within"
          title="The agent's point on the FIB image hits when it is this close to the mark"
          value={tolerance}
          text={`${tolerance} µm`}
          step={0.5}
          min={0.5}
          max={10}
          set={setTolerance}
        />
      }
      info={info}
    />
  );
}

/** A number set with − and + (no slider). */
function Stepper({
  label,
  title,
  value,
  text,
  step,
  min,
  max,
  set,
}: {
  label: string;
  title?: string;
  value: number;
  text: string;
  step: number;
  min: number;
  max: number;
  set: (v: number) => void;
}) {
  return (
    <div className="flex items-center gap-2 text-muted-foreground">
      <span title={title}>{label}</span>
      <span className="ml-auto flex items-center rounded border border-border">
        {[-step, step].map((d, i) => (
          <button
            key={d}
            className={cn(
              "h-6 w-6 cursor-pointer border-0 bg-transparent text-foreground hover:bg-muted",
              i === 1 && "order-last",
            )}
            onClick={() =>
              set(Math.min(max, Math.max(min, +(value + d).toFixed(3))))
            }
          >
            {d < 0 ? "−" : "+"}
          </button>
        ))}
        <span className="min-w-12 px-1 text-center text-foreground">
          {text}
        </span>
      </span>
    </div>
  );
}

/** The pattern colours of the case's patterns picture (setup_ib_patterns.png). */
const PATTERN = { trench: "yellow", relief: "magenta", fiducial: "lime" };

/** A lamella's milling at a point: its trenches and stress-relief cuts, the
 * dashed box around them that a fiducial must stay out of, and (for the
 * lamella being placed) its fiducial where the protocol starts it. */
function Footprint({
  at,
  lam,
  px,
  stroke,
  colour,
  fiducial,
  dim,
}: {
  at: { x: number; y: number };
  lam: Record<string, number>;
  px: number;
  stroke: number;
  colour: string;
  fiducial?: boolean;
  dim?: boolean;
}) {
  const um = (name: string, fallback = 0) => (lam[name] ?? fallback) * px;
  const [w, gap, up, lo] = [
    um("width"),
    um("spacing"),
    um("upper_trench_height"),
    um("lower_trench_height"),
  ];
  const [mw, mh, md] = [
    um("micro_expansion_width", 0.5),
    um("micro_expansion_height", 18),
    um("micro_expansion_distance", 10),
  ];
  const [fx, fh] = [um("fiducial_offset_x"), um("fiducial_height")];
  const left = Math.min(at.x - w / 2, at.x - md - mw / 2);
  const right = Math.max(at.x + w / 2, at.x + md + mw / 2);
  const top = Math.min(at.y - gap / 2 - up, at.y - mh / 2);
  const bottom = Math.max(at.y + gap / 2 + lo, at.y + mh / 2);
  return (
    <g fill="none" stroke={colour} strokeWidth={stroke} opacity={dim ? 0.6 : 1}>
      <g stroke={PATTERN.trench}>
        <rect x={at.x - w / 2} y={at.y - gap / 2 - up} width={w} height={up} />
        <rect x={at.x - w / 2} y={at.y + gap / 2} width={w} height={lo} />
      </g>
      {[-1, 1].map((side) => (
        <rect
          key={side}
          stroke={PATTERN.relief}
          x={at.x + side * md - mw / 2}
          y={at.y - mh / 2}
          width={mw}
          height={mh}
        />
      ))}
      <rect
        x={left}
        y={top}
        width={right - left}
        height={bottom - top}
        strokeDasharray={`${stroke * 3} ${stroke * 2}`}
        opacity={0.5}
      />
      {fiducial && fh > 0 && (
        <path
          stroke={PATTERN.fiducial}
          strokeDasharray={`${stroke * 3} ${stroke * 2}`}
          d={`M${at.x + fx - fh / 2} ${at.y - fh / 2}L${at.x + fx + fh / 2} ${at.y + fh / 2}M${at.x + fx - fh / 2} ${at.y + fh / 2}L${at.x + fx + fh / 2} ${at.y - fh / 2}`}
        />
      )}
      <path
        d={`M${at.x - stroke * 6} ${at.y}H${at.x + stroke * 6}M${at.x} ${at.y - stroke * 6}V${at.y + stroke * 6}`}
      />
    </g>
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
  info: Panel;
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
      scoring={
        <p className="m-0 leading-relaxed text-muted-foreground">
          The agent passes when the first pass it says stop at is in the stop
          span ({stop.length ? stop.join(" – ") : "not set"}). Stopping before
          it scores early, after it late.
        </p>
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
  info: Panel;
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
      {title && (
        <h3 className="m-0 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
          {title}
        </h3>
      )}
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

/** The side panel, given the editor's tools. */
type Panel = (tools: ReactNode, scoring?: ReactNode) => ReactNode;

/** The side panel: the case (its tools, brief and details) or where it came
 * from, as two tabs. */
function Info({
  d,
  tools,
  scoring,
}: {
  d: CaseDetail;
  tools: ReactNode;
  scoring?: ReactNode;
}) {
  const [tab, setTab] = useState<"case" | "files" | "experiment">("case");
  const [open, setOpen] = useState<AgentFile | null>(null);
  const { experiment, item } = d.source;
  const sessions = d.source.agent_sessions ?? [];
  return (
    <>
      <div className="flex gap-4 border-b border-border">
        {(["case", "files", "experiment"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={cn(
              "-mb-px cursor-pointer border-0 border-b-2 bg-transparent px-0 pb-1.5 text-[12px] capitalize",
              tab === t
                ? "border-link text-foreground"
                : "border-transparent text-muted-foreground hover:text-foreground",
            )}
          >
            {t}
          </button>
        ))}
      </div>
      {tab === "case" ? (
        <>
          {tools}
          <Section title={d.brief_own ? "Brief (this case's own)" : "Brief"}>
            <p className="m-0 leading-relaxed text-muted-foreground">
              {d.brief}
            </p>
          </Section>
          {scoring && <Section title="Scoring">{scoring}</Section>}
        </>
      ) : tab === "files" ? (
        <>
          <Section title="What the agent gets">
            <ul className="m-0 list-none p-0">
              {d.files.map((f) => (
                <li
                  key={f.name}
                  className="flex justify-between gap-3 py-0.5 font-mono text-[12px]"
                >
                  {f.kind && f.path ? (
                    <button
                      onClick={() => setOpen(f)}
                      className="cursor-pointer break-all border-0 bg-transparent p-0 text-left font-mono text-link hover:underline"
                    >
                      {f.name}
                    </button>
                  ) : (
                    <span className="break-all">{f.name}</span>
                  )}
                  <span className="shrink-0 text-muted-foreground">
                    {size(f.bytes)}
                  </span>
                </li>
              ))}
            </ul>
          </Section>
          {d.values.length > 0 && (
            <Section title="Values in the task" rows={d.values} />
          )}
          <FileView id={d.id} file={open} onClose={() => setOpen(null)} />
        </>
      ) : (
        <Section
          title=""
          rows={[
            ["Name", experiment?.name],
            ["Lamella", item?.name],
            ["Sample", d.sample],
            ["Instrument", d.instrument],
            ...sessions.map((s): Row => ["Agent session", s.id]),
            ["Experiment folder", experiment?.path],
            ["Id", experiment?.id],
          ]}
        />
      )}
    </>
  );
}

/** One of the agent's files, as it would read it: an image, or a text
 * file's text. */
function FileView({
  id,
  file,
  onClose,
}: {
  id: string;
  file: AgentFile | null;
  onClose: () => void;
}) {
  const text = useQuery({
    queryKey: ["case-file", id, file?.path],
    enabled: file?.kind === "text" && !!file.path,
    queryFn: async () => {
      const r = await fetch(
        `${casePath(id)}/text?path=${enc(file?.path ?? "")}`,
      );
      if (!r.ok) throw new Error(await r.text());
      return r.text();
    },
  });
  return (
    <Dialog open={file != null} onOpenChange={(o) => !o && onClose()}>
      {file && (
        <DialogContent
          title={file.name}
          className="w-[min(1200px,calc(100vw-32px))]"
        >
          <div className="min-h-0 overflow-auto p-4">
            {file.kind === "image" && file.path ? (
              <img
                src={imageUrl(id, file.path)}
                alt={file.name}
                className="block h-auto max-w-full"
              />
            ) : (
              <pre className="m-0 whitespace-pre-wrap font-mono text-[12px] leading-snug">
                {text.isLoading
                  ? "Loading..."
                  : text.error
                    ? String(text.error)
                    : text.data}
              </pre>
            )}
          </div>
        </DialogContent>
      )}
    </Dialog>
  );
}

const size = (bytes: number | null) =>
  bytes == null
    ? ""
    : bytes < 1e3
      ? `${bytes} B`
      : bytes < 1e6
        ? `${Math.round(bytes / 1e3)} kB`
        : `${(bytes / 1e6).toFixed(1)} MB`;

/** Under the name: what the case is, as one row of labels over values. */
function CaseBar({ d }: { d: CaseDetail }) {
  const { run, simulator } = d.source;
  const rows: Row[] = [
    ["Task", taskName(d.task)],
    ["Kind", d.tier],
    ["Status", d.status],
    ["Key edits", d.edits ? String(d.edits) : null],
    ["Sim seed", simulator?.seed != null ? String(simulator.seed) : null],
    ["Made from", run?.folder],
    ["Case folder", d.folder],
  ];
  return (
    <div className="flex flex-wrap gap-x-7 gap-y-2 text-[12px]">
      {rows
        .filter(([, value]) => value)
        .map(([label, value], i) => (
          <span key={i} className="flex max-w-[24rem] min-w-0 flex-col">
            <span className="text-[11px] text-muted-foreground">{label}</span>
            <span className="truncate" title={value ?? undefined}>
              {label.endsWith("folder") || label === "Made from"
                ? folderName(value)
                : value}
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
  const mark = useMutation({
    mutationFn: (status: string) =>
      call<CaseDetail>(`${casePath(id)}/status`, { status }),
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
  const info: Panel = (tools, scoring) => (
    <Info d={d} tools={tools} scoring={scoring} />
  );
  return (
    <div className="flex flex-col gap-3 p-4">
      <header className="flex items-center gap-2">
        <StatusIcon status={d.status} />
        <h2 className="m-0 truncate text-[15px] font-semibold">{d.id}</h2>
        <span className="ml-auto flex items-center gap-2 text-[12px]">
          {mark.error && (
            <span className="text-destructive">{String(mark.error)}</span>
          )}
          {d.status === "ready" ? (
            <Button
              variant="ghost"
              disabled={mark.isPending}
              onClick={() => mark.mutate("draft")}
            >
              Back to draft
            </Button>
          ) : (
            <Button
              disabled={mark.isPending || d.problems.length > 0}
              title={
                d.problems.length
                  ? "Fix the key's problems first"
                  : "The key is right: use this case"
              }
              onClick={() => mark.mutate("ready")}
            >
              Mark ready
            </Button>
          )}
        </span>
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
      {e.kind === "pair" && (
        <PairEditor d={d} e={e} saver={saver} info={info} />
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
