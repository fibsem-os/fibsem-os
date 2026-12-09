import {
  type CSSProperties,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import { roundLength } from "@/components/layer-view";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";

type View = { s: number; x: number; y: number };
const FIT: View = { s: 1, x: 0, y: 0 };
const MAX = 16;

/** *view* zoomed by *by* about the box point (*px*, *py*), kept covering the box. */
function zoomed(view: View, by: number, box: DOMRect, px: number, py: number) {
  const s = Math.max(1, Math.min(MAX, view.s * by));
  const k = s / view.s;
  return held({ s, x: px - (px - view.x) * k, y: py - (py - view.y) * k }, box);
}

/** *view* moved back so the picture still covers the whole box. */
function held(view: View, box: DOMRect): View {
  const clamp = (v: number, size: number) =>
    Math.min(0, Math.max(size * (1 - view.s), v));
  return {
    s: view.s,
    x: clamp(view.x, box.width),
    y: clamp(view.y, box.height),
  };
}

/**
 * A picture that zooms and pans. The wheel (or a pinch) zooms where it
 * points; a right, middle or Shift drag moves it, and so does a plain drag
 * when *dragMoves* (a picture with nothing to mark). Marks drawn inside zoom
 * with it, and a point read from an element's own box stays right.
 */
export function Zoom({
  children,
  className,
  style,
  dragMoves = false,
  reset,
  overlay,
  scale,
}: {
  children: ReactNode;
  /** Drawn over the picture, not zoomed with it (e.g. a legend). */
  overlay?: ReactNode;
  className?: string;
  style?: CSSProperties;
  dragMoves?: boolean;
  /** Back to the whole picture when this changes (e.g. the image shown). */
  reset?: unknown;
  /** A scale bar: the picture's width in image px and one px's size in
   * metres. */
  scale?: { widthPx: number; metresPerPx: number } | null;
}) {
  const box = useRef<HTMLDivElement>(null);
  const [view, setView] = useState(FIT);
  const drag = useRef<{ x: number; y: number; view: View } | null>(null);
  const moved = useRef(false);

  useEffect(() => setView(FIT), [reset]);

  // the box's width on screen, for the scale bar's length
  const [across, setAcross] = useState(0);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const seen = new ResizeObserver(() => setAcross(el.clientWidth));
    seen.observe(el);
    return () => seen.disconnect();
  }, []);
  // metres per screen px, at this zoom
  const perScreenPx =
    scale && across > 0
      ? (scale.metresPerPx * scale.widthPx) / (across * view.s)
      : null;
  const bar = perScreenPx ? roundLength((perScreenPx * across) / 5) : null;

  // React's wheel listener can't stop the page scrolling
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const r = el.getBoundingClientRect();
      // a pinch comes as a wheel with ctrl held, in small steps
      const by = e.ctrlKey
        ? Math.exp(-e.deltaY * 0.01)
        : e.deltaY < 0
          ? 1.2
          : 1 / 1.2;
      setView((v) => zoomed(v, by, r, e.clientX - r.left, e.clientY - r.top));
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, []);

  const step = (by: number) => {
    const r = box.current?.getBoundingClientRect();
    if (r) setView((v) => zoomed(v, by, r, r.width / 2, r.height / 2));
  };

  const zoomedIn = view.s > 1;
  return (
    <div
      ref={box}
      className={cn(
        "group/zoom relative touch-none overflow-hidden",
        className,
      )}
      style={style}
      onContextMenu={(e) => e.preventDefault()}
      onPointerDownCapture={(e) => {
        const moves =
          e.button === 1 ||
          e.button === 2 ||
          (e.button === 0 && (e.shiftKey || dragMoves));
        if (!moves || !zoomedIn) return;
        e.stopPropagation();
        e.preventDefault();
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = { x: e.clientX, y: e.clientY, view };
        moved.current = false;
      }}
      onPointerMove={(e) => {
        const d = drag.current;
        if (!d) return;
        moved.current = true;
        const r = e.currentTarget.getBoundingClientRect();
        setView(
          held(
            {
              ...d.view,
              x: d.view.x + e.clientX - d.x,
              y: d.view.y + e.clientY - d.y,
            },
            r,
          ),
        );
      }}
      onPointerUp={() => (drag.current = null)}
      onPointerCancel={() => (drag.current = null)}
      onClickCapture={(e) => {
        // the click ending a move is not a pick
        if (moved.current) e.stopPropagation();
        moved.current = false;
      }}
      onDoubleClick={(e) => {
        if (dragMoves) {
          const r = e.currentTarget.getBoundingClientRect();
          setView((v) =>
            v.s > 1
              ? FIT
              : zoomed(v, 3, r, e.clientX - r.left, e.clientY - r.top),
          );
        }
      }}
    >
      <div
        className={cn(
          "relative h-full w-full origin-top-left",
          dragMoves && zoomedIn && "cursor-grab",
          drag.current && "cursor-grabbing",
        )}
        style={{
          transform: `translate(${view.x}px, ${view.y}px) scale(${view.s})`,
        }}
      >
        {children}
      </div>
      {overlay}
      {bar && perScreenPx && (
        <div className="pointer-events-none absolute bottom-2 right-2 flex flex-col items-center gap-1 rounded-sm bg-black/60 px-1.5 py-1 text-[11px] leading-none text-white">
          <span>{fmt.length(bar)}</span>
          <span
            className="block h-1 bg-white"
            style={{ width: bar / perScreenPx }}
          />
        </div>
      )}
      <div
        className={cn(
          "absolute right-2 top-2 flex items-center gap-0.5 rounded border border-border bg-background/85 p-0.5 text-[11px] text-foreground transition-opacity",
          !zoomedIn && "opacity-0 group-hover/zoom:opacity-100",
        )}
        title={
          dragMoves
            ? "Scroll to zoom; drag to move"
            : "Scroll to zoom; right-drag or Shift-drag to move"
        }
        onPointerDownCapture={(e) => e.stopPropagation()}
      >
        <ZoomButton label="Zoom out" onClick={() => step(1 / 1.5)}>
          −
        </ZoomButton>
        <span className="w-9 text-center tabular-nums">
          {Math.round(view.s * 100)}%
        </span>
        <ZoomButton label="Zoom in" onClick={() => step(1.5)}>
          +
        </ZoomButton>
        <ZoomButton label="Whole picture" onClick={() => setView(FIT)}>
          Fit
        </ZoomButton>
      </div>
    </div>
  );
}

function ZoomButton({
  label,
  onClick,
  children,
}: {
  label: string;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className="min-w-6 cursor-pointer rounded border-0 bg-transparent px-1.5 py-0.5 text-foreground hover:bg-muted"
      onClick={(e) => {
        e.stopPropagation();
        onClick();
      }}
    >
      {children}
    </button>
  );
}
