import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { BAD, CaseDetail, Editor, GOOD, LastPass, imageUrl } from "./types";
import { Panel, AutoSave, Saver, Split, Stepper, useKeys } from "./parts";
import { Zoom } from "./Zoom";
import { Line, Ruler, lineMetres } from "./Ruler";
import * as fmt from "@/lib/format";
import { Dot } from "../ui";

export const nm = (value?: number | null) =>
  value == null ? "-" : `${Math.round(value)} nm`;

const LAST_PASS: { value: LastPass; label: string; title: string }[] = [
  {
    value: "stop_before",
    label: "Stop before",
    title: "The last pass went too far: it should have stopped earlier",
  },
  {
    value: "stop_now",
    label: "Stop now",
    title: "Stopping after the last pass is right",
  },
  {
    value: "run_another",
    label: "Run another",
    title: "It stopped too soon: polish at least one more pass",
  },
];

/** Polishing: one pass large, the passes below in order, opening on the last
 * pass the run polished. The reviewer says whether to stop before it, stop
 * now, or run another; earlier passes are there to look back at. */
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
  const [last, setLast] = useState(e.last_pass);
  const [at, setAt] = useState(Math.max(names.length - 1, 0));
  // the ruler: on or off, and one line per beam, kept from pass to pass
  const [measuring, setMeasuring] = useState(false);
  const [lines, setLines] = useState<{ sem?: Line | null; fib?: Line | null }>(
    {},
  );
  const reset = () => {
    setStop(e.stop_after);
    setBuffer(e.buffer_passes);
    setLast(e.last_pass);
  };
  useEffect(reset, [e]);
  useEffect(() => {
    setAt(Math.max(names.length - 1, 0));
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
    last !== e.last_pass;
  const lastName = names[names.length - 1];
  // where stopping is right, before the buffer: from the call on the last
  // pass (the pass before it, it, or one past the end), else the stop_after
  const ends = last
    ? [names.length - 1 + LAST_PASS.findIndex((o) => o.value === last) - 1]
    : stop.map((s) => names.indexOf(s)).filter((i) => i >= 0);
  const keyed = ends
    .filter((i) => i >= 0 && i < names.length)
    .map((i) => names[i]);
  const from = Math.min(...ends) - buffer;
  const to = Math.max(...ends) + buffer;
  // the passes that count as right: the stop and the buffer either side
  const right = ends.length
    ? names.slice(Math.max(0, from), Math.max(0, to + 1))
    : [];
  const carryOn = ends.length > 0 && to >= names.length;
  const spanText = !ends.length
    ? "not set"
    : [
        right.length
          ? `stop after ${right.length > 1 ? `${right[0]} – ${right[right.length - 1]}` : right[0]}`
          : "",
        carryOn ? "carry on through every pass" : "",
      ]
        .filter(Boolean)
        .join(" or ") || "stop before any pass";
  const beams = (["sem", "fib"] as const).filter((b) => pass.images[b]);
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
                : "Drag on an image to measure; Shift- or right-drag moves it.")}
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
              const isStop = keyed.includes(p.name);
              const near = !isStop && right.includes(p.name);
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
                    {isStop && <Dot colour={GOOD} title="the key's stop" />}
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
              {at !== names.length - 1 && (
                <>
                  {" "}
                  <button
                    className="cursor-pointer border-0 bg-transparent p-0 text-primary underline"
                    onClick={() => setAt(names.length - 1)}
                  >
                    (show it)
                  </button>
                </>
              )}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {LAST_PASS.map((o) => (
                <Button
                  key={o.value}
                  title={o.title}
                  variant={last === o.value ? "primary" : "default"}
                  onClick={() => setLast(last === o.value ? null : o.value)}
                >
                  {o.label}
                </Button>
              ))}
            </div>
          </div>
          <div className="text-muted-foreground">
            {ends.length ? (
              <>
                Key:{" "}
                <span style={{ color: GOOD }}>
                  {last === "run_another"
                    ? "carry on through every pass"
                    : keyed.length
                      ? `stop after ${keyed.join(" – ")}`
                      : "stop before any pass"}
                </span>
                {!last && " (from the draft; make the call to key it)"}
              </>
            ) : (
              "Make the call on the last pass to key this case."
            )}
          </div>
          <AutoSave
            next={
              changed && ends.length
                ? {
                    ...d.key,
                    // the call keys the case; a stop_after then would only
                    // say something it doesn't
                    stop_after: last
                      ? undefined
                      : stop.length === 1
                        ? stop[0]
                        : stop,
                    buffer_passes: buffer,
                    last_pass: last ?? undefined,
                  }
                : null
            }
            saver={saver}
            discard={reset}
          />
        </>
      }
      scoring={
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
            The agent passes when it says to {spanText}. Stopping sooner fails
            as early, later (or not at all) as late.
          </p>
        </div>
      }
      info={info}
    />
  );
}
