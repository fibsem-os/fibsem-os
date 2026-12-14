import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { MouseEvent } from "react";
import { ScaleBar } from "@/components/image-info";
import { Button } from "@/components/ui/button";
import { ErrorLine } from "@/components/ui/status";
import { api } from "@/lib/api";
import { type SimpleState, useSimpleActs } from "@/lib/simple";
import type { DisplayImages, ImagePayload } from "@/lib/types";
import { LamellaList } from "./LamellaList";
import { type Beam, useControls } from "./microscope";
import { Panel } from "./Panel";
import { ProtocolTab } from "./ProtocolTab";
import { SettingsForm } from "./SettingsForm";

/** One beam's last image; a double-click moves there. */
function View({
  image,
  label,
  onMove,
}: {
  image: ImagePayload | null;
  label: string;
  onMove: (dx: number, dy: number) => void;
}) {
  if (!image)
    return (
      <div className="flex aspect-[3/2] w-full items-center justify-center rounded-sm bg-panel text-[13px] text-muted-foreground">
        No {label} image yet
      </div>
    );
  const hfw = image.hfw;
  const move = (event: MouseEvent<HTMLImageElement>) => {
    if (hfw == null) return;
    const box = event.currentTarget.getBoundingClientRect();
    const fx = (event.clientX - box.left) / box.width - 0.5;
    const fy = (event.clientY - box.top) / box.height - 0.5;
    onMove(fx * hfw, -fy * hfw * (image.height / image.width));
  };
  return (
    <figure className="m-0 flex min-w-0 flex-col gap-1">
      <div className="relative bg-black" style={{ aspectRatio: `${image.width / image.height}` }}>
        <img
          src={`data:image/jpeg;base64,${image.image_b64_jpeg}`}
          alt={label}
          onDoubleClick={move}
          className="absolute inset-0 block h-full w-full cursor-crosshair"
        />
        <ScaleBar info={image.info} />
      </div>
      <figcaption className="text-[12px] text-muted-foreground">{label}</figcaption>
    </figure>
  );
}

/** Find the sites: look, move, and add a lamella where the stage is. The
 * images fill the page; the controls are in tabs on the right. */
export function SiteSelection({ state, next }: { state: SimpleState; next: () => void }) {
  const client = useQueryClient();
  const images = useQuery({
    queryKey: ["app/experiment/images"],
    queryFn: () => api<DisplayImages>("/app/experiment/images"),
  });
  const controls = useControls();
  const { start, defaults } = useSimpleActs();
  const add = useMutation({
    mutationFn: () => api("/app/experiment/items", { method: "POST", body: "{}" }),
    onSettled: () => client.invalidateQueries({ queryKey: ["app/simple"] }),
  });
  const waiting = state.lamellae.filter((l) => l.stage === "new" && !l.skipped).length;
  const busy = controls.busy !== null || state.running;
  const moveIn = (beam: Beam) => (dx: number, dy: number) => !busy && controls.moveTo(beam, dx, dy);
  return (
    <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col gap-2 overflow-auto p-3">
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          <View image={images.data?.sem ?? null} label="SEM" onMove={moveIn("ELECTRON")} />
          <View image={images.data?.fib ?? null} label="FIB" onMove={moveIn("ION")} />
        </div>
        <span className="text-[12px] text-muted-foreground">
          {controls.busy ? `${controls.busy}…` : "Double-click an image to move there."}
        </span>
        {controls.error && <ErrorLine error={controls.error} />}
      </div>
      <Panel
        tabs={[
          [
            "sites",
            "Sites",
            <>
              <Button onClick={() => add.mutate()} disabled={busy || add.isPending}>
                Add lamella here
              </Button>
              {add.error && <ErrorLine error={add.error} />}
              <LamellaList lamellae={state.lamellae} chip={(l) => l.placement} />
            </>,
          ],
          [
            "imaging",
            "Imaging",
            <>
              <div className="grid grid-cols-3 gap-2">
                <Button onClick={() => controls.takeImage("ELECTRON")} disabled={busy}>
                  SEM
                </Button>
                <Button onClick={() => controls.takeImage("ION")} disabled={busy}>
                  FIB
                </Button>
                <Button onClick={controls.takeImages} disabled={busy}>
                  Both
                </Button>
              </div>
              <Button onClick={controls.autoFocus} disabled={busy}>
                Auto focus
              </Button>
              <Button onClick={controls.autoContrast} disabled={busy}>
                Auto contrast
              </Button>
            </>,
          ],
          [
            "protocol",
            "Protocol",
            <>
              <ProtocolTab disabled={busy} />
              {state.settings && (
                <section className="flex flex-col gap-2 border-t border-border pt-3">
                  <h3 className="m-0 text-[12px] font-semibold text-muted-foreground">New lamellae</h3>
                  <SettingsForm
                    settings={state.settings}
                    disabled={busy || defaults.isPending}
                    onSave={(values) => defaults.mutate(values)}
                  />
                  {defaults.error && <ErrorLine error={defaults.error} />}
                </section>
              )}
            </>,
          ],
        ]}
        actions={
          <>
            {start.error && <ErrorLine error={start.error} />}
            <Button
              variant="primary"
              disabled={!waiting || busy || start.isPending}
              onClick={() => start.mutate("place", { onSuccess: next })}
            >
              Place {waiting || ""} lamella{waiting === 1 ? "" : "e"}
            </Button>
          </>
        }
      />
    </div>
  );
}
