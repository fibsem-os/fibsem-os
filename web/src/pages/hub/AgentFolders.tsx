import { type QueryClient, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorLine } from "@/components/ui/status";
import { ownApi } from "@/lib/api";
import type { TranscriptLine } from "@/lib/types";
import { cn } from "@/lib/utils";
import { FIELD } from "@/pages/gateway/AgentCard";
import { type AgentSettings, givenFolders } from "@/pages/hub/Given";
import { useHubAgents } from "@/pages/hub/Sidebar";

const same = (a: string, b: string) => a.replace(/[\\/]+$/, "") === b.replace(/[\\/]+$/, "");

/** A running agent with no instrument on this hub computer, the Hub's data
 * folders, and adding one: it starts again with it once it waits on a person,
 * the conversation carried on (`fibsem.hub.agents.add_folder`). */
function useFolders(session: string) {
  const agents = useHubAgents();
  const row = agents.data?.agents.find((a) => a.session_id === session && a.state !== "ended");
  const settings = useQuery({
    queryKey: ["hub/agent-settings", "own"],
    queryFn: () => ownApi<AgentSettings>("/hub/agent-settings"),
    staleTime: 10_000,
  });
  const client = useQueryClient();
  const at = `/hub/agents/${encodeURIComponent(session)}/folders`;
  const add = useMutation({
    mutationFn: (folder: string) => ownApi(at, { method: "POST", body: JSON.stringify({ folder }) }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["hub/agents"] }),
  });
  const plain = row && row.instrument === null ? row : undefined;
  return { row: plain, listed: settings.data?.data_folders ?? [], add };
}

/** What the agent last said in its chat, as the Agent page has read it. */
function lastSaid(client: QueryClient): string {
  let last: TranscriptLine | undefined;
  for (const [, read] of client.getQueriesData<{ entries: TranscriptLine[] }>({ queryKey: ["app/agent/transcript"] }))
    for (const line of read?.entries ?? [])
      if (line.kind === "said" && line.run === undefined && (!last || (line.seq ?? 0) > (last.seq ?? 0))) last = line;
  return last?.text ?? "";
}

/** The agent's data folders, and one more of the Hub's to add: the one its
 * last message names, if any, already picked. */
export function AgentFolders({ session }: { session: string }) {
  const { row, listed, add } = useFolders(session);
  const client = useQueryClient();
  const [picked, setPicked] = useState<string | null>(null);
  if (!row) return null;
  const has = givenFolders(row.settings);
  const more = listed.filter((f) => !has.some((h) => same(h.path, f)));
  const said = lastSaid(client);
  const named = more.find((f) => said.includes(f.replace(/[\\/]+$/, "")));
  const chosen = picked ?? named ?? "";
  return (
    <div className="flex flex-col gap-1.5 border-b border-border pb-2.5 text-[13px]">
      {has.map((f) => (
        <span key={f.path} className="flex items-center gap-2">
          <span className="min-w-0 flex-1 break-all font-mono text-xs">{f.path}</span>
          {!f.write && <span className="text-xs text-muted-foreground">read only</span>}
        </span>
      ))}
      {row.adding_folder ? (
        <span className="text-muted-foreground" title="It starts again with it once it waits on you.">
          Adding <span className="font-mono text-xs">{row.adding_folder}</span>…
        </span>
      ) : (
        more.length > 0 && (
          <span className="flex items-center gap-2">
            <select
              aria-label="Folder to add"
              value={chosen}
              onChange={(e) => setPicked(e.target.value)}
              className={cn(FIELD, "min-w-0 flex-1")}
            >
              <option value="">Add a folder…</option>
              {more.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
            <Button
              disabled={!chosen || add.isPending}
              onClick={() => add.mutate(chosen, { onSuccess: () => setPicked(null) })}
            >
              Add
            </Button>
          </span>
        )
      )}
      {add.error && <ErrorLine error={add.error} />}
    </div>
  );
}
