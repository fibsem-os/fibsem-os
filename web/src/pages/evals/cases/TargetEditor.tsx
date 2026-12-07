import { useEffect, useState } from "react";
import { CaseDetail, Editor, Key, NEW, imageUrl } from "./types";
import { Canvas, Panel, SaveRow, Saver, Split, Stepper } from "./parts";

/** The pattern colours of the case's patterns picture (setup_ib_patterns.png). */
export const PATTERN = {
  trench: "yellow",
  relief: "magenta",
  fiducial: "lime",
};

/** A lamella's milling at a point: its trenches and stress-relief cuts, the
 * dashed box around them that a fiducial must stay out of, and (for the
 * lamella being placed) its fiducial where the protocol starts it. */
export function Footprint({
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

/** Site placement: the FIB image and the person's lamella mark with the
 * protocol's milling drawn around it; drag it to move it. */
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
