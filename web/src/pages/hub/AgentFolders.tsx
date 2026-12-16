import { type QueryClient, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Folder, Plus } from "lucide-react";
import { MENU_ITEM, MenuAt } from "@/components/ui/menu";
import { ErrorLine } from "@/components/ui/status";
import { ownApi } from "@/lib/api";
import type { TranscriptLine } from "@/lib/types";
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

const leaf = (path: string) =>
  path
    .replace(/[\\/]+$/, "")
    .split(/[\\/]/)
    .pop() || path;
const row = "flex items-center gap-1.5 py-1 pl-2 pr-2 text-[13px]";

/** The agent's data folders, and one more of the Hub's to add: the one its
 * last message names, if any, first in the menu. */
export function AgentFolders({ session }: { session: string }) {
  const { row: agent, listed, add } = useFolders(session);
  const client = useQueryClient();
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  if (!agent) return null;
  const has = givenFolders(agent.settings);
  const more = listed.filter((f) => !has.some((h) => same(h.path, f)));
  const said = lastSaid(client);
  const named = more.find((f) => said.includes(f.replace(/[\\/]+$/, "")));
  const order = named ? [named, ...more.filter((f) => f !== named)] : more;
  return (
    <div className="flex flex-col border-b border-border pb-1.5">
      {has.map((f) => (
        <span key={f.path} className={row} title={f.path}>
          <Folder size={13} className="shrink-0 text-muted-foreground" />
          <span className="min-w-0 flex-1 truncate">{leaf(f.path)}</span>
          {!f.write && <span className="shrink-0 text-xs text-muted-foreground">read only</span>}
        </span>
      ))}
      {agent.adding_folder ? (
        <span className={`${row} text-muted-foreground`} title="It starts again with it once it waits on you.">
          <Folder size={13} className="shrink-0" />
          <span className="min-w-0 flex-1 truncate">{leaf(agent.adding_folder)}</span>
          <span className="shrink-0 text-xs">adding…</span>
        </span>
      ) : (
        order.length > 0 && (
          <button
            className={`${row} cursor-pointer rounded border-0 bg-transparent text-left text-muted-foreground hover:bg-accent hover:text-foreground`}
            disabled={add.isPending}
            onClick={(e) => setMenu({ x: e.clientX, y: e.clientY })}
          >
            <Plus size={13} className="shrink-0" />
            Add folder
          </button>
        )
      )}
      {menu && (
        <MenuAt at={menu} onClose={() => setMenu(null)} height={32 * order.length + 8}>
          {order.map((f) => (
            <button
              key={f}
              role="menuitem"
              title={f}
              className={`${MENU_ITEM} flex items-center gap-2`}
              onClick={() => {
                setMenu(null);
                add.mutate(f);
              }}
            >
              <span className="min-w-0 flex-1 truncate">{leaf(f)}</span>
              {f === named && <span className="shrink-0 text-xs text-muted-foreground">asked</span>}
            </button>
          ))}
        </MenuAt>
      )}
      {add.error && <ErrorLine error={add.error} />}
    </div>
  );
}
