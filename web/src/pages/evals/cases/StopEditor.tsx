import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { BAD, CaseDetail, Editor, GOOD, LastPass, imageUrl } from "./types";
import { Panel, AutoSave, Saver, Split, Stepper, useKeys } from "./parts";
import { Zoom } from "./Zoom";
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
  const reset = () => {
    setStop(e.stop_after);
    setBuffer(e.buffer_passes);
    setLast(e.last_pass);
  };
  useEffect(reset, [e]);
  useEffect(() => setAt(Math.max(names.length - 1, 0)), [e]);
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
    last !== e.last_pass;
  const lastName = names[names.length - 1];
  // the passes that count as right: the stop and the buffer either side
  const ends = stop.map((s) => names.indexOf(s)).filter((i) => i >= 0);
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
              const keyed = stop.includes(p.name);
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
            Key stop after{" "}
            <span style={{ color: GOOD }}>
              {stop.length ? stop.join(" – ") : "nothing"}
            </span>
            . The last-pass call is collected, not scored yet.
          </div>
          <AutoSave
            next={
              changed
                ? {
                    ...d.key,
                    stop_after: stop.length === 1 ? stop[0] : stop,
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
            The agent passes when the first pass it says stop at is in{" "}
            {spanText}. Stopping before it fails as early, after it fails as
            late.
          </p>
        </div>
      }
      info={info}
    />
  );
}
