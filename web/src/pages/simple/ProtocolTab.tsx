import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowUp } from "lucide-react";
import { ErrorLine } from "@/components/ui/status";
import { api } from "@/lib/api";
import type { components } from "@/lib/schema";

interface Listed {
  protocols: { name: string; path: string; default: boolean }[];
}

interface Protocol {
  name: string;
  tasks: components["schemas"]["ProtocolTask"][];
}

const post = (path: string, body: unknown) => api(path, { method: "POST", body: JSON.stringify(body) });

/** Which protocol runs, and its tasks in order. */
export function ProtocolTab({ disabled }: { disabled: boolean }) {
  const client = useQueryClient();
  const listed = useQuery({
    queryKey: ["app/experiment/protocols"],
    queryFn: () => api<Listed>("/app/experiment/protocols"),
  });
  const protocol = useQuery({
    queryKey: ["app/experiment/protocol"],
    queryFn: () => api<Protocol>("/app/experiment/protocol"),
  });
  const after = { onSettled: () => client.invalidateQueries() };
  const load = useMutation({
    mutationFn: (name: string) => post("/app/experiment/protocol/load", { protocol: name }),
    ...after,
  });
  const order = useMutation({
    mutationFn: (names: string[]) => post("/app/experiment/protocol/tasks/reorder", { order: names }),
    ...after,
  });
  const tasks = protocol.data?.tasks ?? [];
  const move = (i: number, by: number) => {
    const names = tasks.map((t) => t.name);
    [names[i], names[i + by]] = [names[i + by], names[i]];
    order.mutate(names);
  };
  const busy = disabled || load.isPending || order.isPending;
  return (
    <div className="flex flex-col gap-3">
      <select
        value=""
        disabled={busy}
        onChange={(event) => event.target.value && load.mutate(event.target.value)}
        className="rounded border border-input bg-background px-1.5 py-1.5 text-[13px] text-foreground"
      >
        <option value="">{protocol.data?.name ?? "Protocol"}</option>
        {listed.data?.protocols.map((p) => (
          <option key={p.path} value={p.name}>
            {p.name.replace(/\.ya?ml$/, "")}
          </option>
        ))}
      </select>
      <ol className="m-0 flex list-none flex-col gap-0.5 p-0">
        {tasks.map((task, i) => (
          <li key={task.name} className="flex items-center gap-1 px-1 py-1">
            <span className="min-w-0 flex-1 truncate">{task.name}</span>
            <button
              aria-label={`Move ${task.name} up`}
              disabled={busy || i === 0}
              onClick={() => move(i, -1)}
              className="cursor-pointer border-0 bg-transparent p-0.5 text-muted-foreground hover:text-foreground disabled:opacity-30"
            >
              <ArrowUp size={14} />
            </button>
            <button
              aria-label={`Move ${task.name} down`}
              disabled={busy || i === tasks.length - 1}
              onClick={() => move(i, 1)}
              className="cursor-pointer border-0 bg-transparent p-0.5 text-muted-foreground hover:text-foreground disabled:opacity-30"
            >
              <ArrowDown size={14} />
            </button>
          </li>
        ))}
      </ol>
      {(load.error || order.error) && <ErrorLine error={load.error ?? order.error} />}
    </div>
  );
}
