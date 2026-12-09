import { type ReactNode, useRef, useState } from "react";
import { cn } from "@/lib/utils";

// The side list's width, dragged at its right edge and kept per browser,
// the same on every tab.
const KEY = "fibsem.evals.side.width";
const DEFAULT = 240;
const MIN = 180;
const MAX = 560;
const clamp = (width: number) =>
  Math.round(Math.min(MAX, Math.max(MIN, width)));

function saved(): number {
  try {
    const kept = Number(localStorage.getItem(KEY));
    return kept ? clamp(kept) : DEFAULT;
  } catch {
    return DEFAULT;
  }
}

function keep(width: number) {
  try {
    localStorage.setItem(KEY, String(width));
  } catch {
    // a browser that keeps nothing starts from the default next time
  }
}

/** The list down the left of a tab: scrolls on its own, and its right edge
 * drags to resize it (double-click: back to the default width). */
export function Side({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  const [width, setWidth] = useState(saved);
  const drag = useRef<{ x: number; width: number } | null>(null);
  return (
    <aside
      className="relative flex shrink-0 flex-col border-r border-border"
      style={{ width }}
    >
      <div className={cn("min-h-0 flex-1 overflow-y-auto p-3", className)}>
        {children}
      </div>
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize the list"
        aria-valuemin={MIN}
        aria-valuemax={MAX}
        aria-valuenow={width}
        title="Drag to resize; double-click for the default width"
        className="absolute inset-y-0 -right-[3px] z-10 w-[6px] cursor-col-resize hover:bg-primary/40"
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, width };
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (d) setWidth(clamp(d.width + e.clientX - d.x));
        }}
        onPointerUp={() => {
          drag.current = null;
          keep(width);
        }}
        onDoubleClick={() => {
          setWidth(DEFAULT);
          keep(DEFAULT);
        }}
      />
    </aside>
  );
}
