import { type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { Key } from "./types";

/** An image with an SVG over it in the image's own px. */
export function Canvas({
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

export type Saver = {
  save: (key: Key) => void;
  busy: boolean;
  error: unknown;
  undo: () => void;
  canUndo: boolean;
};

/** Save and Discard while there is a change; Undo of the last save when not. */
export function SaveRow({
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

/** The page's two parts: the picture, and the column beside it. */
export function Split({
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

export function useKeys(keys: Record<string, () => void>) {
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

/** A number set with − and + (no slider). */
export function Stepper({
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

/** The brief, and where the case came from, as quiet rows. */
export type Row = [string, string | null | undefined];

/** A folder by its last part; the whole path shows on hover. */
export const folderName = (path?: string | null) =>
  path ? path.replace(/\/+$/, "").split(/[\\/]/).pop() : path;

/** One titled group of rows: each label over its value. */
export function Section({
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
export type Panel = (tools: ReactNode, scoring?: ReactNode) => ReactNode;

export const size = (bytes: number | null) =>
  bytes == null
    ? ""
    : bytes < 1e3
      ? `${bytes} B`
      : bytes < 1e6
        ? `${Math.round(bytes / 1e3)} kB`
        : `${(bytes / 1e6).toFixed(1)} MB`;
