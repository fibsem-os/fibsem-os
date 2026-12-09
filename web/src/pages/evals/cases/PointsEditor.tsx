import { useEffect, useState } from "react";
import { CaseDetail, Editor, GOOD, Key, Point, SECOND, imageUrl } from "./types";
import { Canvas, Panel, AutoSave, Saver, Split, Stepper } from "./parts";

/** The key with these good and second-tier cells: the old bad-cell fields
 * go, and second_tier only when there are some. */
function pointsKey(
  key: Key,
  good: Point[],
  second: Point[],
  tolerance: number,
): Key {
  const next: Key = { ...key, good, tolerance_um: tolerance };
  if (second.length) next.second_tier = second;
  else delete next.second_tier;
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
  const [second, setSecond] = useState(e.second_tier ?? []);
  const [tolerance, setTolerance] = useState(e.tolerance_um);
  const reset = () => {
    setGood(e.good);
    setSecond(e.second_tier ?? []);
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
    JSON.stringify(second) !== JSON.stringify(e.second_tier ?? []) ||
    tolerance !== e.tolerance_um;
  // the ring in image px: across, and up (shorter on a slanted FIB view)
  const rx = tolerance / e.pixel_size_um;
  const ry = rx * e.foreshortening;
  const near = (list: Point[], x: number, y: number) =>
    list.findIndex(
      (p) => Math.hypot((p.x_px - x) / rx, (p.y_px - y) / ry) <= 1,
    );
  // a click marks a good cell, an alt-click a second-tier one; clicking a
  // mark of the same kind takes it off, of the other kind switches it
  const toggle = (x: number, y: number, alt: boolean) => {
    const mine = alt ? second : good;
    const other = alt ? good : second;
    const setMine = alt ? setSecond : setGood;
    const setOther = alt ? setGood : setSecond;
    const at = near(mine, x, y);
    if (at >= 0) {
      setMine(mine.filter((_, i) => i !== at));
      return;
    }
    const was = near(other, x, y);
    if (was >= 0) {
      setOther(other.filter((_, i) => i !== was));
      setMine([...mine, other[was]]);
      return;
    }
    setMine([
      ...mine,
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
          {second.map((p, i) => (
            <ellipse
              key={`s${i}`}
              cx={p.x_px}
              cy={p.y_px}
              rx={rx}
              ry={ry}
              fill={`${SECOND}22`}
              stroke={SECOND}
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
          <p className="m-0 text-muted-foreground">
            Alt-click (option-click) marks a second-tier cell in yellow: one
            you would mill if there were time. These are collected, not scored:
            a pick on one still counts as wrong.
          </p>
          <div style={{ color: GOOD }}>{good.length} good cells</div>
          <div style={{ color: SECOND }}>{second.length} second-tier cells</div>
          <AutoSave
            next={changed ? pointsKey(d.key, good, second, tolerance) : null}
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
