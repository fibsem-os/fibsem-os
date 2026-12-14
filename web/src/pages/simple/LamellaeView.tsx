import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Reading } from "@/components/ui/status";
import { api } from "@/lib/api";
import type { SimpleState } from "@/lib/simple";
import { LamellaList } from "./LamellaList";
import { Panel } from "./Panel";
import { type Outputs, Picture } from "./RunStep";

/** Each lamella's SEM and FIB images after each task, newest first. */
function TaskImages({ name }: { name: string }) {
  const outputs = useQuery({
    queryKey: ["app/experiment/items", name, "outputs"],
    queryFn: () => api<Outputs>(`/app/experiment/items/${encodeURIComponent(name)}/outputs`),
  });
  if (outputs.isPending) return <Reading />;
  const tasks = [...(outputs.data?.tasks ?? [])]
    .reverse()
    .filter((t) => t.files.final_sem?.length || t.files.final_fib?.length);
  if (!tasks.length) return <p className="m-0 text-[13px] text-muted-foreground">No images yet.</p>;
  return (
    <div className="flex flex-col gap-4">
      {tasks.map((task) => (
        <section key={task.name} className="flex flex-col gap-1.5">
          <h3 className="m-0 text-[13px] font-semibold">{task.name}</h3>
          <div className="grid grid-cols-2 gap-3">
            {(["final_sem", "final_fib"] as const).map((key) => {
              const file = task.files[key]?.slice(-1)[0];
              return file ? (
                <Picture key={key} name={name} file={file} label={key === "final_sem" ? "SEM" : "FIB"} />
              ) : (
                <div key={key} />
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}

/** Every lamella, how far it got, and its images after each task. */
export function LamellaeView({ state }: { state: SimpleState }) {
  const [picked, pick] = useState<string | null>(null);
  const name = picked ?? state.lamellae[0]?.name ?? null;
  return (
    <div className="flex min-h-0 flex-1">
      <div className="flex min-w-0 flex-1 flex-col gap-3 overflow-auto p-3">
        {name ? <TaskImages name={name} /> : <p className="m-0 text-[13px] text-muted-foreground">No lamellae yet.</p>}
      </div>
      <Panel
        tabs={[
          [
            "lamellae",
            "Lamellae",
            <LamellaList lamellae={state.lamellae} chip={(l) => l.review} picked={name} pick={pick} />,
          ],
        ]}
      />
    </div>
  );
}
