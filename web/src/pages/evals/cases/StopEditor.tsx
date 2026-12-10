import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { BAD, CaseDetail, Editor, GOOD, imageUrl } from "./types";
import { Panel, AutoSave, Saver, Split, Stepper, useKeys } from "./parts";
import { Zoom } from "./Zoom";
import { Line, Ruler, lineMetres } from "./Ruler";
import * as fmt from "@/lib/format";
import { Dot } from "../ui";

export const nm = (value?: number | null) =>
  value == null ? "-" : `${Math.round(value)} nm`;

/** Polishing: one pass large, the passes below in order, opening on the last
 * pass the run polished. The key is where stopping is right, one pass or a
 * span, or no stop in these passes. The call on the last pass (stop before,
 * stop now, run another) sets that key. */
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
  const lastAt = Math.max(names.length - 1, 0);
  const [at, setAt] = useState(lastAt);
  // the ruler: on or off, and one line per beam, kept from pass to pass
  const [measuring, setMeasuring] = useState(false);
  const [lines, setLines] = useState<{ sem?: Line | null; fib?: Line | null }>(
    {},
  );
  const reset = () => {
    setStop(e.stop_after);
    setBuffer(e.buffer_passes);
    setNoStop(e.no_stop);
  };
  useEffect(reset, [e]);
  useEffect(() => {
    setAt(Math.max(e.passes.length - 1, 0));
    setLines({});
  }, [e]);
  const measure = (on: boolean) => {
    setMeasuring(on);
    if (!on) setLines({});
  };
  const step = (by: number) =>
    setAt((i) => Math.min(Math.max(i + by, 0), names.length - 1));
  useKeys({
    arrowleft: () => step(-1),
    arrowright: () => step(1),
    m: () => measure(!measuring),
    escape: () => measure(false),
  });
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
  const lastName = names[lastAt];
  const stopAt = (i: number) => {
    setStop([names[i]]);
    setNoStop(false);
    setAt(i);
  };
  // the call on the last pass, read back from the key
  const call = noStop
    ? "run_another"
    : stop.length === 1 && stop[0] === lastName
      ? "stop_now"
      : stop.length && names.indexOf(stop[stop.length - 1]) < lastAt
        ? "stop_before"
        : null;
  const calls = [
    {
      value: "stop_before",
      label: "Stop before",
      title:
        "The last pass went too far: the stop is an earlier pass (the one before it; pick another with Stop here)",
      set: () => stopAt(Math.max(lastAt - 1, 0)),
    },
    {
      value: "stop_now",
      label: "Stop now",
      title: "Stopping after the last pass is right",
      set: () => stopAt(lastAt),
    },
    {
      value: "run_another",
      label: "Run another",
      title:
        "It stopped too soon: no stop in these passes, so stopping after any of them is early",
      set: () => setNoStop(true),
    },
  ];
  return (
    <Split
      main={
        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2 text-[12px] text-muted-foreground">
            <Button
              variant={measuring ? "primary" : "default"}
              title="Measure (M): drag on an image to draw a ruler; Esc to stop"
              disabled={!beams.some((b) => pass.scale?.[b])}
              onClick={() => measure(!measuring)}
            >
              Measure
            </Button>
            {measuring &&
              (beams.some((b) => lines[b])
                ? beams
                    .filter((b) => lines[b] && pass.scale?.[b])
                    .map((b) => (
                      <span key={b}>
                        {b.toUpperCase()}{" "}
                        <span className="text-foreground">
                          {fmt.length(lineMetres(lines[b]!, pass.scale[b]!))}
                        </span>
                      </span>
                    ))
                : "Drag on an image to measure; Shift- or right-drag moves the view.")}
          </div>
          <div
            className="grid gap-2"
            style={{
              gridTemplateColumns: `repeat(${beams.length}, minmax(0, 1fr))`,
            }}
          >
            {beams.map((b) => (
              <Zoom
                key={b}
                className="rounded bg-black"
                dragMoves={!measuring}
                scale={
                  pass.scale?.[b]
                    ? {
                        widthPx: pass.scale[b]!.size[0],
                        metresPerPx: pass.scale[b]!.pixel_m[0],
                      }
                    : null
                }
              >
                <img
                  src={imageUrl(d.id, pass.images[b]!)}
                  alt={`${pass.name} ${b}`}
                  className="block w-full"
                  draggable={false}
                />
                {pass.scale?.[b] && (
                  <Ruler
                    scale={pass.scale[b]!}
                    line={lines[b] ?? null}
                    setLine={(l) => setLines((ls) => ({ ...ls, [b]: l }))}
                    on={measuring}
                  />
                )}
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
          <div className="flex flex-col gap-1.5">
            <div>
              After the last pass, {lastName}
              {at !== lastAt && (
                <>
                  {" "}
                  <button
                    className="cursor-pointer border-0 bg-transparent p-0 text-primary underline"
                    onClick={() => setAt(lastAt)}
                  >
                    (show it)
                  </button>
                </>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {calls.map((c) => (
                <Button
                  key={c.value}
                  title={c.title}
                  variant={call === c.value ? "primary" : "default"}
                  onClick={c.set}
                >
                  {c.label}
                </Button>
              ))}
            </div>
          </div>
          <Button
            className="self-start"
            title="Make the pass shown the stop"
            variant={
              !noStop && stop.length === 1 && stop[0] === pass.name
                ? "primary"
                : "default"
            }
            onClick={() => stopAt(at)}
          >
            Stop here
          </Button>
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
