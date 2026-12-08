import { useEffect, useState } from "react";
import { CaseDetail, Editor, GOOD, NEW, imageUrl } from "./types";
import { Canvas, Panel, SaveRow, Saver, Split, Stepper } from "./parts";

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
  const reset = () => {
    setTarget(e.target_px);
    setTolerance(e.tolerance_um);
  };
  useEffect(reset, [e]);
  if (!e.picture || !e.sem)
    return (
      <p className="text-[13px] text-destructive">
        The {e.sem ? "FIB" : "SEM"} image is missing.
      </p>
    );
  const moved = JSON.stringify(target) !== JSON.stringify(e.target_px);
  const changed = moved || tolerance !== e.tolerance_um;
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
            <span className="text-[12px] text-muted-foreground">
              SEM: its centre
            </span>
            <Canvas src={imageUrl(d.id, e.sem.path)} size={e.sem.size}>
              <path
                d={`M${sw / 2 - arm} ${sh / 2}H${sw / 2 + arm}M${sw / 2} ${sh / 2 - arm}V${sh / 2 + arm}`}
                stroke="#ffffff"
                strokeWidth={semStroke}
              />
            </Canvas>
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-[12px] text-muted-foreground">
              FIB: the same point
            </span>
            <Canvas
              src={imageUrl(d.id, e.picture.path)}
              size={e.picture.size}
              onDrag={(x, y) =>
                setTarget({ x: Math.round(x), y: Math.round(y) })
              }
            >
              {target && (
                <>
                  <path
                    d={`M${target.x - arm} ${target.y}H${target.x + arm}M${target.x} ${target.y - arm}V${target.y + arm}`}
                    stroke={colour}
                    strokeWidth={stroke}
                  />
                  {px > 0 && (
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
            Drag the mark on the FIB image to the feature at the SEM image's
            centre.
          </p>
          <SaveRow
            changed={changed}
            saver={saver}
            save={() =>
              saver.save({
                ...d.key,
                target_px: target,
                tolerance_um: tolerance,
              })
            }
            discard={reset}
          />
        </>
      }
      scoring={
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
      }
      info={info}
    />
  );
}
