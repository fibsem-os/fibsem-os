import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { BAD, CaseDetail, Editor, GOOD, imageUrl } from "./types";
import { Panel, AutoSave, Saver, Split, Stepper, useKeys } from "./parts";
import { Zoom } from "./Zoom";
import { Dot } from "../ui";

export const nm = (value?: number | null) =>
  value == null ? "-" : `${Math.round(value)} nm`;

/** Polishing: one pass large, the passes below in order. The key is where
 * stopping is right, one pass or a span, or no stop in these passes. */
export function StopEditor({
  d,
  e,
  saver,
  info,
}: {
  d: CaseDetail;
  e: Extract<Editor, { kind: "stop" }>;
  saver: Saver;
  info: Panel;
}) {
  const names = e.passes.map((p) => p.name);
  const [stop, setStop] = useState(e.stop_after);
  const [buffer, setBuffer] = useState(e.buffer_passes);
  const [noStop, setNoStop] = useState(e.no_stop);
  const [at, setAt] = useState(() =>
    Math.max(names.indexOf(e.stop_after[0] ?? ""), 0),
  );
  const reset = () => {
    setStop(e.stop_after);
    setBuffer(e.buffer_passes);
    setNoStop(e.no_stop);
  };
  useEffect(reset, [e]);
  const step = (by: number) =>
    setAt((i) => Math.min(Math.max(i + by, 0), names.length - 1));
  useKeys({ arrowleft: () => step(-1), arrowright: () => step(1) });
  const pass = e.passes[at];
  if (!pass)
    return (
      <p className="text-[13px] text-destructive">The case has no passes.</p>
    );
  const changed =
    JSON.stringify(stop) !== JSON.stringify(e.stop_after) ||
    buffer !== e.buffer_passes ||
    noStop !== e.no_stop;
  // the passes that count as right: the stop and the buffer either side
  const ends = (noStop ? [] : stop)
    .map((s) => names.indexOf(s))
    .filter((i) => i >= 0);
  const right = ends.length
    ? names.slice(
        Math.max(0, Math.min(...ends) - buffer),
        Math.max(...ends) + buffer + 1,
      )
    : [];
  const spanText = right.length
    ? right.length > 1
      ? `${right[0]} – ${right[right.length - 1]}`
      : right[0]
    : "not set";
  const beams = (["sem", "fib"] as const).filter((b) => pass.images[b]);
  return (
    <Split
      main={
        <div className="flex flex-col gap-3">
          <div
            className="grid gap-2"
            style={{
              gridTemplateColumns: `repeat(${beams.length}, minmax(0, 1fr))`,
            }}
          >
            {beams.map((b) => (
              <Zoom key={b} className="rounded bg-black" dragMoves>
                <img
                  src={imageUrl(d.id, pass.images[b]!)}
                  alt={`${pass.name} ${b}`}
                  className="block w-full"
                  draggable={false}
                />
              </Zoom>
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {e.passes.map((p, i) => {
              const keyed = !noStop && stop.includes(p.name);
              const near = !keyed && right.includes(p.name);
              return (
                <button
                  key={p.name}
                  onClick={() => setAt(i)}
                  title={`${p.name}: measured ${nm(p.measured_nm)}${p.true_nm != null ? `, true ${nm(p.true_nm)}` : ""}`}
                  className={cn(
                    "flex w-[92px] shrink-0 cursor-pointer flex-col gap-1 rounded border-2 bg-transparent p-1 text-left",
                    i === at
                      ? "border-primary"
                      : "border-transparent hover:border-border",
                  )}
                >
                  {p.images.fib && (
                    <img
                      src={imageUrl(d.id, p.images.fib)}
                      alt=""
                      className="w-full rounded bg-black"
                      draggable={false}
                    />
                  )}
                  <span className="flex items-center gap-1 text-[11px]">
                    {p.name}
                    {keyed && <Dot colour={GOOD} title="the key's stop" />}
                    {near && (
                      <Dot
                        colour={`${GOOD}66`}
                        title="within the buffer: stopping here is right too"
                      />
                    )}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      }
      side={
        <>
          <div className="flex flex-col gap-1">
            <div className="text-[14px] font-semibold">{pass.name}</div>
            <div className="text-muted-foreground">
              measured {nm(pass.measured_nm)}
              {pass.true_nm != null && <> · true {nm(pass.true_nm)}</>}
              {e.target_nm ? <> · target {e.target_nm} nm</> : null}
            </div>
            {pass.damage && (
              <div style={{ color: BAD }}>damage: {pass.damage}</div>
            )}
          </div>
          <div className="flex flex-wrap gap-2">
            <Button
              variant={
                !noStop && stop.length === 1 && stop[0] === pass.name
                  ? "primary"
                  : "default"
              }
              onClick={() => {
                setStop([pass.name]);
                setNoStop(false);
              }}
            >
              Stop here
            </Button>
            <Button
              variant={noStop ? "primary" : "default"}
              title="The lamella should have been polished further: stopping after any of these passes is early"
              onClick={() => setNoStop(true)}
            >
              No stop in these passes
            </Button>
          </div>
          <div>
            {noStop ? (
              <span style={{ color: GOOD }}>No stop in these passes</span>
            ) : (
              <>
                Stop after{" "}
                <span style={{ color: GOOD }}>
                  {stop.length ? stop.join(" – ") : "nothing"}
                </span>
              </>
            )}
          </div>
          <AutoSave
            next={changed ? stopKey(d.key, noStop, stop, buffer) : null}
            saver={saver}
            discard={reset}
          />
        </>
      }
      scoring={
        noStop ? (
          <p className="m-0 leading-relaxed text-muted-foreground">
            The agent passes when it carries on after every pass. Stopping after
            any of them fails as early.
          </p>
        ) : (
          <div className="flex flex-col gap-2">
            <Stepper
              label="Buffer"
              title="Passes either side of the stop that still count as right"
              value={buffer}
              text={`± ${buffer} pass${buffer === 1 ? "" : "es"}`}
              step={1}
              min={0}
              max={3}
              set={setBuffer}
            />
            <p className="m-0 leading-relaxed text-muted-foreground">
              The agent passes when the first pass it says stop at is in{" "}
              {spanText}. Stopping before it fails as early, after it fails as
              late.
            </p>
          </div>
        )
      }
      info={info}
    />
  );
}

/** The key the editor saves: a stop (one pass or a span) with its buffer,
 * or no stop in these passes. */
function stopKey(
  key: Record<string, unknown>,
  noStop: boolean,
  stop: string[],
  buffer: number,
): Record<string, unknown> {
  const { stop_after: _stop, no_stop: _none, buffer_passes: _b, ...rest } = key;
  return noStop
    ? { ...rest, no_stop: true }
    : {
        ...rest,
        stop_after: stop.length === 1 ? stop[0] : stop,
        buffer_passes: buffer,
      };
}
