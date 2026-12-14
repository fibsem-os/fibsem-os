// The few microscope controls simple mode's steps need: take images, focus,
// contrast, and move to what was clicked.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";

export type Beam = "ELECTRON" | "ION";

const command = (service: string, name: string, kwargs: Record<string, unknown>) =>
  api(`/microscope/services/${service}/commands/${name}`, {
    method: "POST",
    // An image answers as a preview, not as the file.
    body: JSON.stringify({ kwargs, answer: "preview" }),
  });

/** Each control, one at a time: *busy* names the one running. */
export function useControls() {
  const client = useQueryClient();
  const run = useMutation({
    mutationFn: async ({ steps }: { label: string; steps: (() => Promise<unknown>)[] }) => {
      for (const step of steps) await step();
    },
    onSettled: () => client.invalidateQueries({ queryKey: ["app/experiment/images"] }),
  });
  const go = (label: string, ...steps: (() => Promise<unknown>)[]) => run.mutate({ label, steps });
  const acquire = (beam: Beam) => () => command("imaging", "acquire", { beam_type: beam });
  return {
    busy: run.isPending ? run.variables?.label : null,
    error: run.error,
    takeImages: () => go("Taking images", acquire("ELECTRON"), acquire("ION")),
    takeImage: (beam: Beam) => go(beam === "ELECTRON" ? "Taking SEM image" : "Taking FIB image", acquire(beam)),
    autoFocus: () =>
      go("Focusing", () => command("imaging", "auto_focus", { beam_type: "ELECTRON" }), acquire("ELECTRON")),
    autoContrast: () =>
      go(
        "Adjusting contrast",
        () => command("imaging", "autocontrast", { beam_type: "ELECTRON" }),
        () => command("imaging", "autocontrast", { beam_type: "ION" }),
        acquire("ELECTRON"),
        acquire("ION"),
      ),
    /** Bring the point *dx*, *dy* metres from the image centre (y up) to the centre. */
    moveTo: (beam: Beam, dx: number, dy: number) =>
      go(
        "Moving",
        () => command("stage_movement", "stable_move", { dx, dy, beam_type: beam }),
        acquire("ELECTRON"),
        acquire("ION"),
      ),
  };
}
