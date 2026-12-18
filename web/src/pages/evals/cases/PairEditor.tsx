import { useEffect, useState } from "react";
import { CaseDetail, Editor, GOOD, NEW, imageUrl } from "./types";
import { Canvas, Panel, AutoSave, Saver, Split, Stepper } from "./parts";
import { SELECT } from "../ui";

/** The key with *axis* set, or without one when both axes are scored. */
function withAxis(key: Record<string, unknown>, axis: string) {
  const { axis: _old, ...rest } = key;
  return axis ? { ...rest, axis } : rest;
}

/** Two images from one stage position: the SEM's centre, and where that
 * point is on the FIB image (the key, dragged). */
export function PairEditor({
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
  const [axis, setAxis] = useState(e.axis ?? "");
  const reset = () => {
    setTarget(e.target_px);
    setTolerance(e.tolerance_um);
    setAxis(e.axis ?? "");
  };
  useEffect(reset, [e]);
  if (!e.picture || !e.sem)
    return <p className="text-[13px] text-destructive">The {e.sem ? "FIB" : "SEM"} image is missing.</p>;
  const moved = JSON.stringify(target) !== JSON.stringify(e.target_px);
  const changed = moved || tolerance !== e.tolerance_um || axis !== (e.axis ?? "");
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
            <span className="text-[12px] text-muted-foreground">SEM: its centre</span>
            <Canvas src={imageUrl(d.id, e.sem.path)} size={e.sem.size}>
              <path
                d={`M${sw / 2 - arm} ${sh / 2}H${sw / 2 + arm}M${sw / 2} ${sh / 2 - arm}V${sh / 2 + arm}`}
                stroke="white"
                strokeWidth={semStroke}
              />
            </Canvas>
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-[12px] text-muted-foreground">FIB: the same point</span>
            <Canvas
              src={imageUrl(d.id, e.picture.path)}
              size={e.picture.size}
              pixelUm={e.pixel_size_um}
              onDrag={(x, y) => setTarget({ x: Math.round(x), y: Math.round(y) })}
            >
              {target && (
                <>
                  <path
                    d={`M${target.x - arm} ${target.y}H${target.x + arm}M${target.x} ${target.y - arm}V${target.y + arm}`}
                    stroke={colour}
                    strokeWidth={stroke}
                  />
                  {px > 0 && axis && (
                    // one axis scored: a band of the tolerance either side
                    <path
                      d={
                        axis === "y"
                          ? `M0 ${target.y - tolerance * px}H${e.picture.size[0]}M0 ${target.y + tolerance * px}H${e.picture.size[0]}`
                          : `M${target.x - tolerance * px} 0V${e.picture.size[1]}M${target.x + tolerance * px} 0V${e.picture.size[1]}`
                      }
                      stroke={colour}
                      strokeWidth={stroke}
                      strokeDasharray={`${stroke * 2} ${stroke * 2}`}
                      opacity={0.7}
                    />
                  )}
                  {px > 0 && !axis && (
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
            Drag the mark on the FIB image to the feature at the SEM image's centre.
          </p>
          <AutoSave
            next={changed ? withAxis({ ...d.key, target_px: target, tolerance_um: tolerance }, axis) : null}
            saver={saver}
            discard={reset}
          />
        </>
      }
      scoring={
        <>
          <label
            className="flex items-center gap-2"
            title="Score the distance on one axis only, when the mark is sure in that axis alone"
          >
            <span className="text-muted-foreground">Score</span>
            <select value={axis} onChange={(ev) => setAxis(ev.target.value as "" | "x" | "y")} className={SELECT}>
              <option value="">both axes</option>
              <option value="y">y only</option>
              <option value="x">x only</option>
            </select>
          </label>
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
        </>
      }
      info={info}
    />
  );
}
