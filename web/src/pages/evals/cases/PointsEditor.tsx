import { useEffect, useState } from "react";
import { CaseDetail, Editor, GOOD, Key, imageUrl } from "./types";
import { Canvas, Panel, AutoSave, Saver, Split, Stepper } from "./parts";

/** The key with these good cells: the old bad-cell fields go. */
function pointsKey(key: Key, good: unknown, tolerance: number): Key {
  const next: Key = { ...key, good, tolerance_um: tolerance };
  delete next.bad;
  delete next.hit_radius_px;
  return next;
}

/** Grid selection: the good cells on the overview, the only marks; a pick
 * within the tolerance of one is right, any other pick wrong. */
export function PointsEditor({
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
  const [tolerance, setTolerance] = useState(e.tolerance_um);
  const reset = () => {
    setGood(e.good);
    setTolerance(e.tolerance_um);
  };
  useEffect(reset, [e]);
  if (!e.picture)
    return (
      <p className="text-[13px] text-destructive">The overview is missing.</p>
    );
  if (!e.pixel_size_um)
    return (
      <p className="text-[13px] text-destructive">
        The case has no pixel_size_um for its overview.
      </p>
    );
  const changed =
    JSON.stringify(good) !== JSON.stringify(e.good) ||
    tolerance !== e.tolerance_um;
  // the ring in image px: across, and up (shorter on a slanted FIB view)
  const rx = tolerance / e.pixel_size_um;
  const ry = rx * e.foreshortening;
  const toggle = (x: number, y: number) => {
    const at = good.findIndex(
      (p) => Math.hypot((p.x_px - x) / rx, (p.y_px - y) / ry) <= 1,
    );
    if (at >= 0) setGood(good.filter((_, i) => i !== at));
    else
      setGood([
        ...good,
        {
          x_px: Math.round(x * 10) / 10,
          y_px: Math.round(y * 10) / 10,
          from: "review",
        },
      ]);
  };
  const stroke = e.picture.size[0] / 400;
  return (
    <Split
      main={
        <Canvas
          src={imageUrl(d.id, e.picture.path)}
          size={e.picture.size}
          onPick={toggle}
          pixelUm={e.pixel_size_um}
        >
          {good.map((p, i) => (
            <ellipse
              key={i}
              cx={p.x_px}
              cy={p.y_px}
              rx={rx}
              ry={ry}
              fill={`${GOOD}22`}
              stroke={GOOD}
              strokeWidth={stroke}
            />
          ))}
        </Canvas>
      }
      side={
        <>
          <p className="m-0 text-muted-foreground">
            Click a cell to mark it good; click a mark to take it off. Mark
            every cell you would mill: a pick on a cell left unmarked counts as
            wrong.
          </p>
          <div style={{ color: GOOD }}>{good.length} good cells</div>
          <AutoSave
            next={changed ? pointsKey(d.key, good, tolerance) : null}
            saver={saver}
            discard={reset}
          />
        </>
      }
      scoring={
        <div className="flex flex-col gap-2">
          <Stepper
            label="A pick hits within"
            title="How far from a good cell's mark a pick still counts as that cell, on the film"
            value={tolerance}
            text={`${tolerance} µm`}
            step={5}
            min={5}
            max={50}
            set={setTolerance}
          />
          <p className="m-0 leading-relaxed text-muted-foreground">
            The agent's first {e.max_picks} picks count: each on a different
            good cell is right, any other is wrong. It passes with at least one
            right and at least {Math.round(e.min_good_fraction * 100)}% right.
          </p>
        </div>
      }
      info={info}
    />
  );
}
