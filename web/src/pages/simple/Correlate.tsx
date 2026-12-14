// Correlate a lamella's FM stack to its FIB image: pick the same fiducials in
// both, the target in the FM, fit, look, and move the lamella's point there.
import { useMutation, useQuery } from "@tanstack/react-query";
import { type MouseEvent, useEffect } from "react";
import { Button } from "@/components/ui/button";
import { ErrorLine, Reading } from "@/components/ui/status";
import { api } from "@/lib/api";
import { encodePath } from "@/lib/files";
import { lamellaPath, useSimpleActs } from "@/lib/simple";
import type { FileRead } from "@/lib/types";
import { cn } from "@/lib/utils";

interface Start {
  fib: string | null;
  fm: string | null;
  run: string | null;
  fib_points: number[][];
  fm_points: number[][];
  poi_points: number[][];
  rms_error_px: number | null;
}

export interface Fit {
  rms_error_nm: number | null;
  rms_error_px: number;
  poi: { image_px: [number, number] }[];
  verdict: { tier: string; headline: string } | null;
  run_path: string | null;
}

export interface Picks {
  fib: number[][];
  fm: number[][];
  poi: number[][];
}

const query = (path: string, kwargs: unknown) =>
  api<{ result?: unknown; point?: unknown }>(`/services/correlation/queries/${path}`, {
    method: "POST",
    body: JSON.stringify({ kwargs }),
  });

/** A saved image as a preview, with its full size, for picking in its pixels. */
function useImage(path: string | null) {
  return useQuery({
    queryKey: ["app/experiment/files", path, "correlate"],
    queryFn: () => api<FileRead>(`/app/experiment/files/${encodePath(path!)}?width=1024`),
    enabled: !!path,
    staleTime: Infinity,
  });
}

/** One image, its points drawn on it; a click picks in its full pixels. */
function PickView({
  read,
  label,
  points,
  crosses,
  onPick,
}: {
  read: ReturnType<typeof useImage>;
  label: string;
  points: number[][];
  crosses: number[][];
  onPick: (x: number, y: number) => void;
}) {
  const preview = read.data?.preview;
  if (read.isLoading) return <Reading />;
  if (read.error) return <ErrorLine error={read.error} />;
  if (!preview)
    return (
      <div className="flex aspect-[3/2] items-center justify-center bg-panel text-[13px] text-muted-foreground">
        No {label} image
      </div>
    );
  const W = preview.full_width ?? preview.width;
  const H = preview.full_height ?? preview.height;
  const r = W / 120;
  const click = (event: MouseEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    onPick(((event.clientX - box.left) / box.width) * W, ((event.clientY - box.top) / box.height) * H);
  };
  return (
    <figure className="m-0 flex min-w-0 flex-col gap-1">
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full cursor-crosshair bg-black" onClick={click}>
        <image href={`data:image/jpeg;base64,${preview.image_b64_jpeg}`} width={W} height={H} />
        {points.map(([x, y], i) => (
          <g key={i}>
            <circle cx={x} cy={y} r={r} fill="none" className="stroke-primary" strokeWidth={r / 4} />
            <text x={x + r * 1.3} y={y - r * 1.3} fontSize={r * 2} className="fill-primary">
              {i + 1}
            </text>
          </g>
        ))}
        {crosses.map(([x, y], i) => (
          <path
            key={`t${i}`}
            d={`M${x - r * 1.5} ${y}H${x + r * 1.5}M${x} ${y - r * 1.5}V${y + r * 1.5}`}
            className="stroke-[var(--fibsem-semantic-warning-color)]"
            strokeWidth={r / 3}
          />
        ))}
      </svg>
      <figcaption className="text-[12px] text-muted-foreground">{label}</figcaption>
    </figure>
  );
}

/** The two images to pick on, left of the panel. */
export function CorrelateViews({
  start,
  picks,
  setPicks,
  target,
  setTarget,
  fit,
}: {
  start: Start;
  picks: Picks;
  setPicks: (picks: Picks) => void;
  target: boolean;
  setTarget: (on: boolean) => void;
  fit: Fit | null;
}) {
  const fib = useImage(start.fib);
  const fm = useImage(start.fm);
  const sharpest = fm.data?.summary?.fm?.channels[0]?.sharpest_plane ?? 0;
  // An FM pick fits onto the spot under it, its depth included; kept as picked when the fit fails.
  const pickFm = async (x: number, y: number) => {
    let point = [x, y, sharpest];
    try {
      const fitted = (await query("refine_point", { image_path: start.fm, x, y, beam: "fm" })).point as
        { status: string; x: number; y: number; z: number } | undefined;
      if (fitted?.status === "ok") point = [fitted.x, fitted.y, fitted.z];
    } catch {
      // the pick as made
    }
    setPicks(target ? { ...picks, poi: [point] } : { ...picks, fm: [...picks.fm, point] });
    setTarget(false);
  };
  return (
    <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
      <PickView
        read={fib}
        label="FIB"
        points={picks.fib}
        crosses={fit ? fit.poi.map((p) => p.image_px) : []}
        onPick={(x, y) => !target && setPicks({ ...picks, fib: [...picks.fib, [x, y]] })}
      />
      <PickView read={fm} label="FM" points={picks.fm} crosses={picks.poi} onPick={pickFm} />
    </div>
  );
}

export function useCorrelation(name: string | null) {
  return useQuery({
    queryKey: ["app/simple", "correlation", name],
    queryFn: () => api<Start>(`${lamellaPath(name!)}/correlation`),
    enabled: !!name,
  });
}

/** The Correlate tab: what is picked, Correlate, and Apply. */
export function CorrelateTab({
  name,
  start,
  picks,
  setPicks,
  target,
  setTarget,
  fit,
  setFit,
}: {
  name: string;
  start: Start;
  picks: Picks;
  setPicks: (picks: Picks) => void;
  target: boolean;
  setTarget: (on: boolean) => void;
  fit: Fit | null;
  setFit: (fit: Fit | null) => void;
}) {
  const { decide } = useSimpleActs();
  // The lamella's folder, as the correlation service takes it.
  const lamella = name;
  const burns = useMutation({
    mutationFn: async () =>
      (await query("spot_burns", { lamella_path: lamella, fib_image_path: start.fib })).result as {
        fib_px: number[][] | null;
        reason: string;
      },
    onSuccess: (found) => found.fib_px && setPicks({ ...picks, fib: found.fib_px }),
  });
  const correlate = useMutation({
    mutationFn: async () =>
      (
        await query("correlate", {
          fib_image_path: start.fib,
          fm_image_path: start.fm,
          fib_points: picks.fib,
          fm_points: picks.fm,
          poi_points: picks.poi,
          lamella_path: lamella,
        })
      ).result as Fit,
    onSuccess: setFit,
  });
  const apply = useMutation({
    mutationFn: () =>
      api(`/app/experiment/items/${encodeURIComponent(name)}/correlation`, {
        method: "POST",
        body: JSON.stringify({ run_path: fit!.run_path }),
      }),
    // The lamella moved, so what was approved is not what will be milled.
    onSuccess: () => decide.mutate({ name, decision: "clear" }),
  });
  useEffect(() => setFit(null), [picks, setFit]);
  if (!start.fm) return <p className="m-0 text-muted-foreground">This lamella has no FM stack.</p>;
  const pairs = Math.min(picks.fib.length, picks.fm.length);
  const ready = pairs >= 4 && picks.fib.length === picks.fm.length && picks.poi.length > 0;
  return (
    <div className="flex flex-col gap-3">
      <p className="m-0 text-muted-foreground">
        Click the same fiducials in both images, in the same order. Then place the target in the FM.
      </p>
      <p className="m-0">
        Fiducials: FIB {picks.fib.length} · FM {picks.fm.length} · target {picks.poi.length ? "placed" : "none"}
      </p>
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => burns.mutate()} disabled={burns.isPending}>
          Spot burns
        </Button>
        <Button className={cn(target && "border-primary")} onClick={() => setTarget(!target)}>
          {target ? "Placing target…" : "Target"}
        </Button>
        <Button variant="ghost" onClick={() => setPicks({ fib: [], fm: [], poi: [] })}>
          Clear
        </Button>
      </div>
      {burns.data && !burns.data.fib_px && (
        <p className="m-0 text-muted-foreground">{burns.data.reason || "No spot burns."}</p>
      )}
      {fit && (
        <p className="m-0">
          Error {fit.rms_error_nm != null ? `${fit.rms_error_nm.toFixed(0)} nm` : `${fit.rms_error_px.toFixed(1)} px`}
          {fit.verdict ? ` · ${fit.verdict.headline}` : ""}
        </p>
      )}
      {[burns.error, correlate.error, apply.error].map((e, i) => e && <ErrorLine key={i} error={e} />)}
      <div className="flex gap-2">
        <Button className="flex-1" disabled={!ready || correlate.isPending} onClick={() => correlate.mutate()}>
          Correlate
        </Button>
        <Button
          variant="primary"
          className="flex-1"
          disabled={!fit?.run_path || apply.isPending}
          onClick={() => apply.mutate()}
        >
          {apply.isSuccess ? "Applied" : "Apply"}
        </Button>
      </div>
    </div>
  );
}
