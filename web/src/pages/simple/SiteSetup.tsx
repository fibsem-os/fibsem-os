import { useQuery } from "@tanstack/react-query";
import { type PointerEvent, type ReactNode, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorLine, Reading } from "@/components/ui/status";
import { imageUrl } from "@/lib/api";
import {
  type Handle,
  type Outlines,
  previewSite,
  type LamellaSettings,
  type SimpleState,
  useSimpleActs,
  useSite,
} from "@/lib/simple";
import { CorrelateTab, CorrelateViews, type Fit, type Picks, useCorrelation } from "./Correlate";
import { LamellaList } from "./LamellaList";
import { Panel } from "./Panel";
import { SettingsForm } from "./SettingsForm";

// How often a drag asks the server for the settings it would make.
const PREVIEW_EVERY_MS = 120;

type Drag = {
  handle: Handle | null;
  x0: number;
  y0: number;
  start: LamellaSettings;
  dx: number;
  dy: number;
  values: Partial<LamellaSettings>;
};

/** The new value of the field *handle* changes, dragged *dx*, *dy* image pixels. */
function dragged(
  handle: Handle,
  start: LamellaSettings,
  dx: number,
  dy: number,
  pixel: number,
): Partial<LamellaSettings> {
  const along = handle.name === "left" || handle.name === "right" ? dx : -dy;
  const value = (start[handle.field] as number) + handle.sign * handle.rate * along * pixel;
  return { [handle.field]: value };
}

/** The lamella's stages on its FIB image: drag inside to move it, a handle to size it. */
function Canvas({
  src,
  outlines,
  settings,
  onDone,
  disabled,
  name,
}: {
  src: string;
  outlines: Outlines;
  settings: LamellaSettings;
  onDone: (values: Partial<LamellaSettings>, dx: number, dy: number) => void;
  disabled: boolean;
  name: string;
}) {
  const svg = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [preview, setPreview] = useState<Outlines | null>(null);
  const asked = useRef(0);
  useEffect(() => setPreview(null), [outlines]);
  const shown = preview ?? outlines;

  // Image pixels from a pointer event.
  const at = (event: PointerEvent) => {
    const box = svg.current!.getBoundingClientRect();
    return [
      ((event.clientX - box.left) / box.width) * outlines.width,
      ((event.clientY - box.top) / box.height) * outlines.height,
    ];
  };
  const down = (handle: Handle | null) => (event: PointerEvent) => {
    if (disabled) return;
    event.stopPropagation();
    (event.target as Element).setPointerCapture(event.pointerId);
    const [x0, y0] = at(event);
    setDrag({ handle, x0, y0, start: settings, dx: 0, dy: 0, values: {} });
  };
  const move = (event: PointerEvent) => {
    if (!drag) return;
    const [x, y] = at(event);
    const dx = x - drag.x0;
    const dy = y - drag.y0;
    const values = drag.handle ? dragged(drag.handle, drag.start, dx, dy, outlines.pixel_size) : {};
    setDrag({ ...drag, dx, dy, values });
    const now = Date.now();
    if (drag.handle && now - asked.current > PREVIEW_EVERY_MS) {
      asked.current = now;
      previewSite(name, values).then(
        (site) => site.outlines && setPreview(site.outlines),
        () => {},
      );
    }
  };
  const up = () => {
    if (!drag) return;
    const moved = !drag.handle && (drag.dx || drag.dy);
    if (drag.handle) onDone(drag.values, 0, 0);
    else if (moved) onDone({}, drag.dx * outlines.pixel_size, -drag.dy * outlines.pixel_size);
    setDrag(null);
  };
  const shift = drag && !drag.handle ? `translate(${drag.dx} ${drag.dy})` : undefined;
  const r = outlines.width / 160;
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${outlines.width} ${outlines.height}`}
      className="block w-full touch-none select-none bg-black"
      onPointerMove={move}
      onPointerUp={up}
    >
      <image href={src} width={outlines.width} height={outlines.height} />
      <g transform={shift} className={disabled ? "" : "cursor-move"} onPointerDown={down(null)}>
        {shown.stages.map((stage) =>
          stage.polygons.map((polygon, i) => (
            <polygon
              key={`${stage.name}-${i}`}
              points={polygon.map((p) => p.join(",")).join(" ")}
              fill={stage.colour}
              fillOpacity={0.25}
              stroke={stage.colour}
              strokeWidth={r / 3}
            />
          )),
        )}
        {!disabled &&
          shown.handles.map((handle) => (
            <rect
              key={handle.name}
              x={handle.at[0] - r}
              y={handle.at[1] - r}
              width={2 * r}
              height={2 * r}
              className="fill-white stroke-black"
              strokeWidth={r / 4}
              style={{ cursor: handle.name === "left" || handle.name === "right" ? "ew-resize" : "ns-resize" }}
              onPointerDown={down(handle)}
            />
          ))}
      </g>
    </svg>
  );
}

function Legend({ outlines }: { outlines: Outlines }) {
  return (
    <div className="flex flex-wrap gap-x-3 gap-y-1 text-[12px] text-muted-foreground">
      {outlines.stages.map((stage) => (
        <span key={stage.name} className="flex items-center gap-1">
          <span className="inline-block size-2.5 rounded-sm" style={{ background: stage.colour }} />
          {stage.name}
        </span>
      ))}
    </div>
  );
}

/** Check each placement: move or size the lamella, then approve or skip it. */
export function SiteSetup({ state, next }: { state: SimpleState; next: () => void }) {
  const placed = state.lamellae.filter((l) => l.stage !== "new" || l.placement.word === "Placing…");
  const [picked, pick] = useState<string | null>(null);
  const name = picked ?? placed.find((l) => l.placement.word === "To check")?.name ?? placed[0]?.name ?? null;
  const lamella = state.lamellae.find((l) => l.name === name);
  const site = useSite(lamella && lamella.stage !== "new" ? name : null);
  const image = useQuery({
    queryKey: ["app/simple", "image", name, site.data?.image],
    queryFn: () =>
      imageUrl(`/app/experiment/items/${encodeURIComponent(name!)}/outputs/${encodeURIComponent(site.data!.image!)}`),
    enabled: !!site.data?.image,
  });
  const { decide, settings, start } = useSimpleActs();
  const approved = state.lamellae.filter((l) => l.approved && l.stage === "placed").length;
  const busy = lamella ? lamella.placement.tone === "active" : false;
  const s = site.data?.settings;
  const [tab, setTab] = useState("sites");
  const correlation = useCorrelation(lamella && lamella.stage !== "new" ? name : null);
  const [picks, setPicks] = useState<Picks>({ fib: [], fm: [], poi: [] });
  const [target, setTarget] = useState(false);
  const [fit, setFit] = useState<Fit | null>(null);
  // The points the lamella's last correlation kept, when it opens.
  const kept = correlation.data;
  useEffect(() => {
    setPicks({ fib: kept?.fib_points ?? [], fm: kept?.fm_points ?? [], poi: kept?.poi_points ?? [] });
    setTarget(false);
  }, [kept]);
  const correlating = tab === "correlate" && !!kept?.fm;
  return (
    <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col gap-2 overflow-auto p-3">
        {!lamella && <p className="m-0 text-[13px] text-muted-foreground">Place lamellae at Site Selection first.</p>}
        {lamella && lamella.stage === "new" && (
          <p className="m-0 text-[13px] text-muted-foreground">{lamella.name} is not placed yet.</p>
        )}
        {site.isLoading && <Reading />}
        {site.error && <ErrorLine error={site.error} />}
        {site.data && !site.data.outlines && <p className="m-0 text-[13px] text-muted-foreground">No FIB image yet.</p>}
        {correlating && kept && (
          <CorrelateViews
            start={kept}
            picks={picks}
            setPicks={setPicks}
            target={target}
            setTarget={setTarget}
            fit={fit}
          />
        )}
        {!correlating && site.data?.outlines && image.data && (
          <>
            <Canvas
              src={image.data}
              outlines={site.data.outlines}
              settings={site.data.settings}
              name={name!}
              disabled={busy || settings.isPending}
              onDone={(values, dx, dy) => settings.mutate({ name: name!, values, dx, dy })}
            />
            <Legend outlines={site.data.outlines} />
          </>
        )}
        {settings.error && <ErrorLine error={settings.error} />}
      </div>
      <Panel
        tabs={[
          [
            "sites",
            "Sites",
            <LamellaList lamellae={state.lamellae} chip={(l) => l.placement} picked={name} pick={pick} />,
          ],
          [
            "lamella",
            "Lamella",
            s && lamella ? (
              <SettingsForm
                settings={s}
                disabled={busy || settings.isPending || lamella.stage !== "placed"}
                onSave={(values) => settings.mutate({ name: lamella.name, values })}
              />
            ) : null,
          ],
          ...(kept?.fm && name
            ? ([
                [
                  "correlate",
                  "Correlate",
                  <CorrelateTab
                    name={name}
                    start={kept}
                    picks={picks}
                    setPicks={setPicks}
                    target={target}
                    setTarget={setTarget}
                    fit={fit}
                    setFit={setFit}
                  />,
                ],
              ] as [string, string, ReactNode][])
            : []),
        ]}
        value={tab}
        onChange={setTab}
        actions={
          <>
            {lamella && lamella.stage === "placed" && (
              <div className="flex gap-2">
                <Button
                  variant={lamella.approved ? "default" : "primary"}
                  className="flex-1"
                  disabled={decide.isPending}
                  onClick={() =>
                    decide.mutate({ name: lamella.name, decision: lamella.approved ? "clear" : "approve" })
                  }
                >
                  {lamella.approved ? "Approved" : "Approve"}
                </Button>
                <Button
                  className="flex-1"
                  disabled={decide.isPending}
                  onClick={() => decide.mutate({ name: lamella.name, decision: lamella.skipped ? "clear" : "skip" })}
                >
                  {lamella.skipped ? "Skipped" : "Skip"}
                </Button>
              </div>
            )}
            {decide.error && <ErrorLine error={decide.error} />}
            {start.error && <ErrorLine error={start.error} />}
            <Button
              variant="primary"
              disabled={!approved || state.running || start.isPending}
              onClick={() => start.mutate("through", { onSuccess: next })}
            >
              Mill {approved || ""} approved
            </Button>
          </>
        }
      />
    </div>
  );
}
