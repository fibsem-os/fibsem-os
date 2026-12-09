import { type ReactNode, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { Key } from "./types";
import { Zoom } from "./Zoom";

/** An image with an SVG over it in the image's own px, zoomable. */
export function Canvas({
  src,
  size,
  onPick,
  onDrag,
  children,
  layers,
  legend,
  pixelUm,
  dim = false,
}: {
  src: string;
  size: [number, number];
  /** A click: the image px under it, and whether alt (option) was held. */
  onPick?: (x: number, y: number, alt: boolean) => void;
  /** Press, then move while held: the image px under the pointer, and how
   * many image px one screen px is (to grab a mark near the pointer). */
  onDrag?: (x: number, y: number, first: boolean, perScreenPx: number) => void;
  children?: ReactNode;
  layers?: ReactNode;
  /** What the marks mean, over the picture's corner. */
  legend?: LegendItem[];
  /** One image px in µm, for a scale bar. */
  pixelUm?: number | null;
  /** Greyed out: nothing to mark on it. */
  dim?: boolean;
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
    onPick(x, y, e.altKey);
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
    <Zoom
      className="w-full rounded bg-black"
      style={{
        aspectRatio: `${w} / ${h}`,
        width: `min(100%, calc((100vh - 120px) * ${w / h}))`,
      }}
      dragMoves={!onPick && !onDrag}
      reset={src}
      overlay={legend && <Legend items={legend} />}
      scale={pixelUm ? { widthPx: w, metresPerPx: pixelUm * 1e-6 } : null}
    >
      <img
        src={src}
        alt=""
        className={cn(
          "absolute inset-0 h-full w-full",
          dim && "opacity-40 grayscale",
        )}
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
    </Zoom>
  );
}

/** One line of a picture's legend: a small drawing of the mark (in a
 * 16 x 10 SVG box) and what it is. */
export type LegendItem = { label: string; mark: ReactNode };

function Legend({ items }: { items: LegendItem[] }) {
  return (
    <div className="pointer-events-none absolute bottom-2 left-2 flex flex-col gap-0.5 rounded bg-black/70 px-2 py-1.5 text-[11px] leading-tight text-white">
      {items.map((i) => (
        <span key={i.label} className="flex items-center gap-1.5">
          <svg viewBox="0 0 16 10" className="h-2.5 w-4 shrink-0" fill="none">
            {i.mark}
          </svg>
          {i.label}
        </span>
      ))}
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

/** Saves the editor's key a moment after the last change (*next*, null
 * when nothing changed), and once more when the editor closes; Undo steps
 * back through the saves. A key the case refuses stays unsaved, with why
 * and a Discard. */
export function AutoSave({
  next,
  saver,
  discard,
}: {
  next: Key | null;
  saver: Saver;
  discard: () => void;
}) {
  const text = next ? JSON.stringify(next) : "";
  const tried = useRef("");
  const pending = useRef({ text, save: saver.save });
  pending.current = { text, save: saver.save };
  useEffect(() => {
    if (!text) tried.current = ""; // saved, or back as it was
    if (!text || text === tried.current) return;
    const t = setTimeout(() => {
      tried.current = text;
      saver.save(JSON.parse(text));
    }, 600);
    return () => clearTimeout(t);
    // saver.save changes every render; the key text is what matters
  }, [text]);
  // a change not yet saved when the editor closes (another case opened)
  useEffect(
    () => () => {
      const { text, save } = pending.current;
      if (text && text !== tried.current) save(JSON.parse(text));
    },
    [],
  );
  const refused = !!text && text === tried.current && !!saver.error;
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center gap-2 text-[12px] text-muted-foreground">
        <span>
          {saver.busy
            ? "Saving…"
            : refused
              ? "Not saved"
              : text
                ? "Changed"
                : "Saved"}
        </span>
        {refused && (
          <Button variant="ghost" onClick={discard}>
            Discard
          </Button>
        )}
        {!text && saver.canUndo && (
          <Button variant="ghost" disabled={saver.busy} onClick={saver.undo}>
            Undo
          </Button>
        )}
      </div>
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
