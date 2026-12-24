import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorLine } from "@/components/ui/status";
import { api, imageUrl } from "@/lib/api";
import { type SimpleLamella, type SimpleState, useSimpleActs } from "@/lib/simple";
import { LamellaList } from "./LamellaList";
import { Panel } from "./Panel";

export interface Outputs {
  tasks: { name: string; status: string; files: Record<string, string[]> }[];
}

const itemPath = (name: string) => `/app/experiment/items/${encodeURIComponent(name)}`;

/** The last SEM and FIB images of the newest of *tasks* the lamella has. */
export function LastImages({ name, tasks }: { name: string; tasks: string[] }) {
  const outputs = useQuery({
    queryKey: ["app/experiment/items", name, "outputs"],
    queryFn: () => api<Outputs>(`${itemPath(name)}/outputs`),
  });
  const task = [...(outputs.data?.tasks ?? [])]
    .reverse()
    .find((t) => tasks.includes(t.name) && t.files.final_sem?.length);
  const last = (key: string) => task?.files[key]?.slice(-1)[0] ?? null;
  const pair = [
    ["SEM", last("final_sem")],
    ["FIB", last("final_fib")],
  ] as const;
  if (!task) return <p className="m-0 text-[13px] text-muted-foreground">No images from this step yet.</p>;
  return (
    <div className="flex flex-col gap-1.5">
      <div className="grid grid-cols-2 gap-3">
        {pair.map(([label, file]) =>
          file ? (
            <figure key={label} className="m-0 flex flex-col gap-1">
              <Picture name={name} file={file} label={label} />
              <figcaption className="text-[12px] text-muted-foreground">{label}</figcaption>
            </figure>
          ) : null,
        )}
      </div>
      <span className="text-[12px] text-muted-foreground">After {task.name}</span>
    </div>
  );
}

export function Picture({ name, file, label }: { name: string; file: string; label: string }) {
  const src = useQuery({
    queryKey: ["app/experiment/items", name, "image", file],
    queryFn: () => imageUrl(`${itemPath(name)}/outputs/${encodeURIComponent(file)}?width=960`),
    staleTime: Infinity,
  });
  return src.data ? (
    <img src={src.data} alt={`${label} ${name}`} className="block w-full bg-black" />
  ) : (
    <div className="aspect-[3/2] bg-black" />
  );
}

/** Mill or Polish: what each lamella is doing, its last images, and the
 * ones that need the person. */
export function RunStep({ state, phase }: { state: SimpleState; phase: "mill" | "polish" }) {
  const chip = (l: SimpleLamella) => (phase === "mill" ? l.mill : l.polish);
  const lamellae = state.lamellae.filter((l) => !l.skipped && l.stage !== "new");
  const [picked, pick] = useState<string | null>(null);
  const running = lamellae.find((l) => chip(l).tone === "active");
  const name = picked ?? running?.name ?? lamellae[0]?.name ?? null;
  const lamella = lamellae.find((l) => l.name === name);
  const { start, decide } = useSimpleActs();
  const stuck = lamellae.filter((l) => chip(l).word === "Needs you");
  // Ready for this step: approved and placed to mill, milled to polish.
  const waiting = lamellae.filter((l) =>
    phase === "mill" ? l.approved && l.stage === "placed" : l.stage === "milled",
  );
  return (
    <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col gap-3 overflow-auto p-3">
        {!lamella && <p className="m-0 text-[13px] text-muted-foreground">Approve placements at Site Setup first.</p>}
        {lamella && chip(lamella).word === "Needs you" && (
          <div className="flex items-center gap-3 rounded-md border border-[var(--fibsem-semantic-warning-color)] px-3 py-2 text-[13px]">
            <span className="min-w-0 flex-1">
              {lamella.name}: {chip(lamella).line}.
            </span>
            <Button onClick={() => decide.mutate({ name: lamella.name, decision: "skip" })} disabled={decide.isPending}>
              Leave it out
            </Button>
          </div>
        )}
        {lamella && <LastImages name={lamella.name} tasks={state.phases[phase] ?? []} />}
      </div>
      <Panel
        tabs={[["sites", "Sites", <LamellaList lamellae={lamellae} chip={chip} picked={name} pick={pick} />]]}
        actions={
          <>
            <p className="m-0 text-muted-foreground">
              {state.running
                ? "Running. Approvals at Site Setup join this run."
                : stuck.length
                  ? `${stuck.length} stopped before finishing.`
                  : waiting.length
                    ? `${waiting.length} waiting.`
                    : "Nothing waiting."}
            </p>
            {start.error && <ErrorLine error={start.error} />}
            <Button
              variant="primary"
              disabled={state.running || start.isPending || !(stuck.length || waiting.length)}
              onClick={() => start.mutate("through")}
            >
              {stuck.length ? "Try again" : phase === "mill" ? "Mill and polish" : "Polish"}
            </Button>
          </>
        }
      />
    </div>
  );
}
