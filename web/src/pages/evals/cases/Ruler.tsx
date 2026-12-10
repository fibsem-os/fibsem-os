import { useRef, useState } from "react";
import * as fmt from "@/lib/format";
import { CURRENT_POSITION_COLOUR } from "@/lib/tokens";
import { cn } from "@/lib/utils";

/** A ruler's two ends, in the image's own px. */
export type Line = { x1: number; y1: number; x2: number; y2: number };

/** An image's own size in px and one px's size in metres [x, y], from its
 * metadata. */
export type Scale = { size: [number, number]; pixel_m: [number, number] };

/** How long *line* is on the sample, in metres. */
export const lineMetres = (line: Line, scale: Scale) =>
  Math.hypot(
    (line.x2 - line.x1) * scale.pixel_m[0],
    (line.y2 - line.y1) * scale.pixel_m[1],
  );

/**
 * An SVG over an image (in the image's px) for measuring: when *on*, a
 * left-click and drag draws a ruler with its length on the sample; a click
 * without dragging clears it. Inside a Zoom, it zooms with the picture.
 */
export function Ruler({
  scale,
  line,
  setLine,
  on,
}: {
  scale: Scale;
  line: Line | null;
  setLine: (line: Line | null) => void;
  on: boolean;
}) {
  const [w, h] = scale.size;
  const held = useRef(false);
  // image px per screen px, so the marks keep their size on screen
  const [k, setK] = useState(1);
  const at = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    setK(w / box.width);
    return [
      Math.min(w, Math.max(0, ((e.clientX - box.left) / box.width) * w)),
      Math.min(h, Math.max(0, ((e.clientY - box.top) / box.height) * h)),
    ] as const;
  };
  const down = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!on || e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    held.current = true;
    const [x, y] = at(e);
    setLine({ x1: x, y1: y, x2: x, y2: y });
  };
  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!held.current || !line) return;
    const [x, y] = at(e);
    setLine({ ...line, x2: x, y2: y });
  };
  const up = () => {
    held.current = false;
    // a click, not a drag: no ruler
    if (line && Math.hypot(line.x2 - line.x1, line.y2 - line.y1) < 2 * k)
      setLine(null);
  };
  const angle = line ? Math.atan2(line.y2 - line.y1, line.x2 - line.x1) : 0;
  const tick = (x: number, y: number) => {
    const t = 6 * k;
    const nx = -Math.sin(angle) * t;
    const ny = Math.cos(angle) * t;
    return `M${x - nx} ${y - ny}L${x + nx} ${y + ny}`;
  };
  const stroke = {
    stroke: CURRENT_POSITION_COLOUR,
    strokeWidth: 1.5,
    fill: "none",
    vectorEffect: "non-scaling-stroke" as const,
  };
  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="none"
      className={cn(
        "absolute inset-0 h-full w-full",
        on ? "cursor-crosshair" : "pointer-events-none",
      )}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
    >
      {line && (
        <g>
          <path
            d={`M${line.x1} ${line.y1}L${line.x2} ${line.y2}`}
            {...stroke}
            stroke="black"
            strokeWidth={3.5}
            strokeOpacity={0.6}
          />
          <path
            d={`M${line.x1} ${line.y1}L${line.x2} ${line.y2}${tick(line.x1, line.y1)}${tick(line.x2, line.y2)}`}
            {...stroke}
          />
          <text
            x={(line.x1 + line.x2) / 2}
            y={(line.y1 + line.y2) / 2 - 8 * k}
            fontSize={13 * k}
            textAnchor="middle"
            fill={CURRENT_POSITION_COLOUR}
            stroke="black"
            strokeWidth={3 * k}
            paintOrder="stroke"
            className="select-none"
          >
            {fmt.length(lineMetres(line, scale))}
          </text>
        </g>
      )}
    </svg>
  );
}
