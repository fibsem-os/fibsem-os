import { useEffect, useState } from "react";
import { BAD, CaseDetail, Editor, Key, NEW, imageUrl } from "./types";
import {
  Canvas,
  LegendItem,
  Panel,
  AutoSave,
  Saver,
  Split,
  Stepper,
} from "./parts";
import { TEXT_MUTED_COLOR } from "@/lib/tokens";

/** The pattern colours of the case's patterns picture (setup_ib_patterns.png). */
export const PATTERN = {
  trench: "yellow",
  relief: "magenta",
  fiducial: "lime",
};

type Point = { x: number; y: number };
type Box = [number, number, number, number];

/** A lamella's sizes in image px. */
function sizes(lam: Record<string, number>, px: number) {
  const um = (name: string, fallback = 0) => (lam[name] ?? fallback) * px;
  return {
    w: um("width"),
    gap: um("spacing"),
    up: um("upper_trench_height"),
    lo: um("lower_trench_height"),
    mw: um("micro_expansion_width", 0.5),
    mh: um("micro_expansion_height", 18),
    md: um("micro_expansion_distance", 10),
    fx: um("fiducial_offset_x"),
    fh: um("fiducial_height"),
  };
}

/** The box round a lamella's milling at *at*, which a fiducial must clear. */
function milled(at: Point, lam: Record<string, number>, px: number): Box {
  const { w, gap, up, lo, mw, mh, md } = sizes(lam, px);
  return [
    Math.min(at.x - w / 2, at.x - md - mw / 2),
    Math.min(at.y - gap / 2 - up, at.y - mh / 2),
    Math.max(at.x + w / 2, at.x + md + mw / 2),
    Math.max(at.y + gap / 2 + lo, at.y + mh / 2),
  ];
}

const overlap = (a: Box, b: Box) =>
  a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];

/** Where the fiducial is: the person's mark, else where the protocol starts
 * it beside the lamella. */
function fiducialAt(
  target: Point,
  fid: Point | null,
  lam: Record<string, number>,
  px: number,
): Point {
  return fid ?? { x: target.x + sizes(lam, px).fx, y: target.y };
}

/** Whether a fiducial at *at* keeps the rules the score applies: inside the
 * image, clear of its own lamella's milling and of each neighbour's. */
function fiducialFits(
  at: Point,
  target: Point,
  neighbours: Point[],
  lam: Record<string, number>,
  px: number,
  size: [number, number],
): boolean {
  const half = sizes(lam, px).fh / 2;
  const box: Box = [at.x - half, at.y - half, at.x + half, at.y + half];
  const inside =
    box[0] >= 0 && box[1] >= 0 && box[2] <= size[0] && box[3] <= size[1];
  return (
    inside &&
    !overlap(box, milled(target, lam, px)) &&
    !neighbours.some((n) => overlap(box, milled(n, lam, px)))
  );
}

/** A lamella's milling at a point: its trenches and stress-relief cuts, the
 * dashed box around them that a fiducial must stay out of, and (for the
 * lamella being placed) its fiducial: at *fiducialPx* when given, else where
 * the protocol starts it; red when it breaks a rule. */
/** What the placement marks mean. */
function legend(others: boolean): LegendItem[] {
  const dash = "3 2";
  return [
    {
      label: "Trenches",
      mark: <rect x="1" y="2" width="14" height="6" stroke={PATTERN.trench} />,
    },
    {
      label: "Stress relief",
      mark: <rect x="5" y="1" width="6" height="8" stroke={PATTERN.relief} />,
    },
    {
      label: "Fiducial",
      mark: <path d="M4 1L12 9M4 9L12 1" stroke={PATTERN.fiducial} />,
    },
    {
      label: "Milled area",
      mark: (
        <rect
          x="1"
          y="1"
          width="14"
          height="8"
          stroke="white"
          strokeDasharray={dash}
        />
      ),
    },
    {
      label: "Hits within",
      mark: <circle cx="8" cy="5" r="4" stroke="white" strokeDasharray="2 2" />,
    },
    ...(others
      ? [
          {
            label: "Other lamella",
            mark: (
              <g stroke={TEXT_MUTED_COLOR}>
                <rect
                  x="1"
                  y="1"
                  width="14"
                  height="8"
                  strokeDasharray={dash}
                />
                <path d="M5 5H11M8 2V8" />
              </g>
            ),
          },
        ]
      : []),
  ];
}

/** Another lamella on the image: its centre and the ground its milling
 * takes (which this lamella's fiducial must stay clear of), no patterns. */
function Neighbour({
  at,
  lam,
  px,
  stroke,
}: {
  at: Point;
  lam: Record<string, number>;
  px: number;
  stroke: number;
}) {
  const [left, top, right, bottom] = milled(at, lam, px);
  return (
    <g
      pointerEvents="none"
      fill="none"
      stroke={TEXT_MUTED_COLOR}
      strokeWidth={stroke}
    >
      <rect
        x={left}
        y={top}
        width={right - left}
        height={bottom - top}
        strokeDasharray={`${stroke * 3} ${stroke * 2}`}
      />
      <path
        d={`M${at.x - stroke * 6} ${at.y}H${at.x + stroke * 6}M${at.x} ${at.y - stroke * 6}V${at.y + stroke * 6}`}
      />
    </g>
  );
}

export function Footprint({
  at,
  lam,
  px,
  stroke,
  colour,
  fiducial,
  fiducialPx,
  fiducialBad,
}: {
  at: Point;
  lam: Record<string, number>;
  px: number;
  stroke: number;
  colour: string;
  fiducial?: boolean;
  fiducialPx?: Point | null;
  fiducialBad?: boolean;
}) {
  const { w, gap, up, lo, mw, mh, md, fh } = sizes(lam, px);
  const [left, top, right, bottom] = milled(at, lam, px);
  const f = fiducialAt(at, fiducialPx ?? null, lam, px);
  return (
    <g fill="none" stroke={colour} strokeWidth={stroke}>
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
          stroke={fiducialBad ? BAD : PATTERN.fiducial}
          strokeWidth={fiducialPx ? stroke * 1.5 : stroke}
          strokeDasharray={
            fiducialPx ? undefined : `${stroke * 3} ${stroke * 2}`
          }
          d={`M${f.x - fh / 2} ${f.y - fh / 2}L${f.x + fh / 2} ${f.y + fh / 2}M${f.x - fh / 2} ${f.y + fh / 2}L${f.x + fh / 2} ${f.y - fh / 2}`}
        />
      )}
      <path
        d={`M${at.x - stroke * 6} ${at.y}H${at.x + stroke * 6}M${at.x} ${at.y - stroke * 6}V${at.y + stroke * 6}`}
      />
    </g>
  );
}

/** The key with this lamella place, fiducial mark (none: the protocol's
 * place) and tolerance. */
/** The key that rejects the site: no place to mark. */
function rejectKey(key: Key): Key {
  const next: Key = { ...key, reject: true };
  delete next.target_px;
  delete next.fiducial_px;
  return next;
}

function targetKey(
  key: Key,
  target: Point,
  fid: Point | null,
  tolerance: number,
): Key {
  const next: Key = { ...key, target_px: target, tolerance_um: tolerance };
  delete next.reject;
  if (fid) next.fiducial_px = fid;
  else delete next.fiducial_px;
  return next;
}

/** Site placement: the FIB image and the person's lamella mark with the
 * protocol's milling drawn around it; the lamella and its fiducial (grabbed
 * near its centre) each move on their own. */
export function TargetEditor({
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
  const [fid, setFid] = useState<Point | null>(e.fiducial_px ?? null);
  const [tolerance, setTolerance] = useState(e.tolerance_um);
  // no lamella should be milled here: the key rejects the site
  const [reject, setReject] = useState(e.reject);
  // what a press grabbed: the fiducial or the lamella (each moves alone)
  const [grabbed, setGrabbed] = useState<"lamella" | "fiducial">("lamella");
  const reset = () => {
    setTarget(e.target_px);
    setFid(e.fiducial_px ?? null);
    setTolerance(e.tolerance_um);
    setReject(e.reject);
  };
  useEffect(reset, [e]);
  if (!e.picture)
    return (
      <p className="text-[13px] text-destructive">The FIB image is missing.</p>
    );
  const moved =
    JSON.stringify(target) !== JSON.stringify(e.target_px) ||
    JSON.stringify(fid) !== JSON.stringify(e.fiducial_px ?? null);
  const changed = reject
    ? !e.reject
    : moved || tolerance !== e.tolerance_um || e.reject;
  const toggleReject = (on: boolean) => {
    setReject(on);
    if (!on && !target && e.picture)
      // back to placing: start in the middle of the image
      setTarget({
        x: Math.round(e.picture.size[0] / 2),
        y: Math.round(e.picture.size[1] / 2),
      });
  };
  const px = e.pixel_size_um ? 1 / e.pixel_size_um : 0;
  const stroke = e.picture.size[0] / 400;
  const neighbours = e.neighbours_px ?? [];
  const f = target && px > 0 ? fiducialAt(target, fid, e.lamella_um, px) : null;
  const fits =
    !f ||
    !target ||
    fiducialFits(f, target, neighbours, e.lamella_um, px, e.picture.size);
  const drag = (x: number, y: number, first: boolean, perScreenPx: number) => {
    const at = { x: Math.round(x), y: Math.round(y) };
    let what = grabbed;
    if (first) {
      // a press within reach of the fiducial's centre takes the fiducial
      const reach = Math.max(sizes(e.lamella_um, px).fh / 2, 12 * perScreenPx);
      what =
        f && Math.hypot(x - f.x, y - f.y) <= reach ? "fiducial" : "lamella";
      setGrabbed(what);
    }
    if (what === "fiducial") {
      setFid(at);
      return;
    }
    if (first && !fid && f)
      // the two move independently: the fiducial stays where it was
      setFid({ x: Math.round(f.x), y: Math.round(f.y) });
    setTarget(at);
  };
  return (
    <Split
      main={
        <Canvas
          src={imageUrl(d.id, e.picture.path)}
          size={e.picture.size}
          onDrag={reject ? undefined : drag}
          pixelUm={e.pixel_size_um}
          legend={reject ? undefined : legend(neighbours.length > 0)}
          dim={reject}
        >
          {px > 0 &&
            neighbours.map((n, i) => (
              <Neighbour
                key={i}
                at={n}
                lam={e.lamella_um}
                px={px}
                stroke={stroke}
              />
            ))}
          {!reject && target && px > 0 && (
            <>
              <Footprint
                at={target}
                lam={e.lamella_um}
                px={px}
                stroke={stroke}
                colour={moved ? NEW : "white"}
                fiducial
                fiducialPx={fid}
                fiducialBad={!fits}
              />
              <circle
                cx={target.x}
                cy={target.y}
                r={tolerance * px}
                fill="none"
                stroke={moved ? NEW : "white"}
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
          <label className="flex cursor-pointer items-start gap-2">
            <input
              type="checkbox"
              className="mt-0.5"
              checked={reject}
              onChange={(ev) => toggleReject(ev.target.checked)}
            />
            <span>
              Reject the site: no lamella should be milled here (a grid bar,
              torn or lifting film, a cell that won't survive)
            </span>
          </label>
          {reject ? (
            <p className="m-0 text-muted-foreground">
              An agent passes only by rejecting it too; placing a lamella here
              is a miss.
            </p>
          ) : (
            <p className="m-0 text-muted-foreground">
              Drag the lamella to where you would place it, and the fiducial
              (the X) to where it should go. Each moves on its own.
            </p>
          )}
          {!reject && fid && (
            <button
              onClick={() => setFid(null)}
              className="cursor-pointer self-start border-0 bg-transparent p-0 text-[12px] text-link hover:underline"
            >
              Put the fiducial back at the protocol's place
            </button>
          )}
          {!reject && !fits && (
            <p className="m-0 text-[12px] text-destructive">
              The fiducial breaks a rule: it must be inside the image and clear
              of the milling (the dashed boxes).
            </p>
          )}
          <AutoSave
            next={
              !changed
                ? null
                : reject
                  ? rejectKey(d.key)
                  : target
                    ? targetKey(d.key, target, fid, tolerance)
                    : null
            }
            saver={saver}
            discard={reset}
          />
        </>
      }
      scoring={
        <div className="flex flex-col gap-2">
          {!reject && (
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
          )}
          <p className="m-0 leading-relaxed text-muted-foreground">
            A site the key rejects passes only when the agent rejects it too; an
            agent that rejects a site the key places on misses. Otherwise, the
            fiducial passes when it is wholly inside the image and clear of this
            lamella's milling (the dashed box) and every other lamella's (the
            grey boxes). Both must pass.
          </p>
        </div>
      }
      info={info}
    />
  );
}
