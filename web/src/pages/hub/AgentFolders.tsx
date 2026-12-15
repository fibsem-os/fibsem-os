import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorLine } from "@/components/ui/status";
import { ownApi } from "@/lib/api";
import { cn } from "@/lib/utils";
import { FIELD } from "@/pages/gateway/AgentCard";
import { type AgentSettings, givenFolders } from "@/pages/hub/Given";
import { useHubAgents } from "@/pages/hub/Sidebar";

const same = (a: string, b: string) => a.replace(/[\\/]+$/, "") === b.replace(/[\\/]+$/, "");

/** The data folders a running agent on this hub computer has, and one more of
 * the Hub's list to give it: it starts again with it once it waits on a
 * person, the conversation carried on (`fibsem.hub.agents.add_folder`). The
 * folder it asked for comes first, to give or turn down. */
export function AgentFolders({ session }: { session: string }) {
  const agents = useHubAgents();
  const row = agents.data?.agents.find((a) => a.session_id === session && a.state !== "ended");
  const settings = useQuery({
    queryKey: ["hub/agent-settings", "own"],
    queryFn: () => ownApi<AgentSettings>("/hub/agent-settings"),
    staleTime: 10_000,
  });
  const client = useQueryClient();
  const at = `/hub/agents/${encodeURIComponent(session)}`;
  const done = () => client.invalidateQueries({ queryKey: ["hub/agents"] });
  const add = useMutation({
    mutationFn: (folder: string) => ownApi(`${at}/folders`, { method: "POST", body: JSON.stringify({ folder }) }),
    onSuccess: done,
  });
  const refuse = useMutation({
    mutationFn: () => ownApi(`${at}/folder-request`, { method: "DELETE" }),
    onSuccess: done,
  });
  const [picked, setPicked] = useState("");
  if (!row || row.instrument !== null) return null;
  const has = givenFolders(row.settings);
  const listed = settings.data?.data_folders ?? [];
  const more = listed.filter((f) => !has.some((h) => same(h.path, f)));
  const asked = row.asks_folder;
  const askedListed = asked ? listed.find((f) => same(f, asked.path)) : undefined;
  const busy = add.isPending || refuse.isPending || !!row.adding_folder;
  return (
    <div className="flex flex-col gap-1.5 border-b border-border pb-2.5 text-[13px]">
      {asked && !row.adding_folder && (
        <div className="flex flex-col gap-1.5 rounded-md border border-border p-2">
          <span>
            The agent asks for <span className="font-mono text-xs">{asked.path}</span>
            {asked.why ? `: ${asked.why}` : ""}
          </span>
          {!askedListed && (
            <span className="text-muted-foreground">
              Not one of the Hub's data folders: an admin adds it in Settings first.
            </span>
          )}
          <span className="flex justify-end gap-2">
            <Button variant="ghost" disabled={busy} onClick={() => refuse.mutate()}>
              Turn down
            </Button>
            <Button disabled={busy || !askedListed} onClick={() => askedListed && add.mutate(askedListed)}>
              Give it
            </Button>
          </span>
        </div>
      )}
      <span className="text-muted-foreground">Data folders</span>
      {has.length === 0 && <span className="text-muted-foreground">None.</span>}
      {has.map((f) => (
        <span key={f.path} className="flex items-center gap-2">
          <span className="min-w-0 flex-1 break-all font-mono text-xs">{f.path}</span>
          <span className="text-xs text-muted-foreground">{f.write ? "reads and writes" : "reads"}</span>
        </span>
      ))}
      {row.adding_folder ? (
        <span className="text-muted-foreground">
          Adding <span className="font-mono text-xs">{row.adding_folder}</span>: it starts again with it once it waits
          on you.
        </span>
      ) : (
        more.length > 0 && (
          <span className="flex items-center gap-2">
            <select
              aria-label="Folder to add"
              value={picked}
              onChange={(e) => setPicked(e.target.value)}
              className={cn(FIELD, "min-w-0 flex-1")}
            >
              <option value="">Add one of the Hub's folders…</option>
              {more.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
            <Button disabled={!picked || busy} onClick={() => add.mutate(picked, { onSuccess: () => setPicked("") })}>
              Add
            </Button>
          </span>
        )
      )}
      {(add.error || refuse.error) && <ErrorLine error={add.error ?? refuse.error} />}
    </div>
  );
}
