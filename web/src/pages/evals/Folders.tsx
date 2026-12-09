import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Folder, FolderOpen, X } from "lucide-react";
import { useState } from "react";
import { Popup } from "@/components/ui/popup";
import { cn } from "@/lib/utils";
import { call } from "./ui";

// The folders the eval server reads. One list: each folder is searched for
// eval runs, cases, lab runs, agent sessions and experiments alike, and the list says what it found. The
// list is a file the server reads again on every request (`evals folders
// list` shows it), so a folder added here shows on every tab at once, no
// restart. Folders given to `serve` on its command line are for that server
// only: shown, not removable. A path is typed or pasted; the page cannot
// browse the disk.

interface Row {
  path: string;
  saved: boolean;
  found: boolean;
  runs: number;
  cases: number;
  lab: number;
  sessions: number;
  experiments: number;
}

interface Listing {
  file: string;
  folders: Row[];
}

const count = (n: number, one: string, many = `${one}s`) =>
  n ? `${n} ${n === 1 ? one : many}` : "";

function holds(row: Row): string {
  if (!row.found) return "not found";
  return (
    [
      count(row.runs, "run"),
      count(row.cases, "case"),
      count(row.lab, "lab run"),
      count(row.sessions, "session"),
      count(row.experiments, "experiment"),
    ]
      .filter(Boolean)
      .join(" · ") || "nothing yet"
  );
}

export function FoldersButton() {
  return (
    <Popup
      label="Folders"
      align="right"
      side="below"
      className="top-[calc(100%+4px)] bottom-auto w-[380px] p-0"
      trigger={(isOpen, toggle) => (
        <button
          onClick={toggle}
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          className={cn(
            "flex cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[13px] hover:bg-accent",
            isOpen ? "text-foreground" : "text-muted-foreground",
          )}
        >
          <FolderOpen size={15} />
          Folders
        </button>
      )}
    >
      {() => <FoldersPanel />}
    </Popup>
  );
}

function FoldersPanel() {
  const client = useQueryClient();
  const list = useQuery({
    queryKey: ["evals-folders"],
    queryFn: () => call<Listing>("/evals/folders"),
  });
  const change = useMutation({
    mutationFn: ({ to, path }: { to: "add" | "remove"; path: string }) =>
      call<Listing>(`/evals/folders/${to}`, { path }),
    onSuccess: (next) => {
      client.setQueryData(["evals-folders"], next);
      // every tab reads the folders: read them all again
      client.invalidateQueries({
        predicate: (q) => q.queryKey[0] !== "evals-folders",
      });
    },
  });
  if (list.isError)
    return <p className="m-0 p-3 text-[13px] text-destructive">{String(list.error)}</p>;
  if (!list.data)
    return <p className="m-0 p-3 text-[13px] text-muted-foreground">Reading…</p>;
  const rows = list.data.folders;
  return (
    <div className="flex flex-col text-[13px]">
      {rows.length === 0 && (
        <p className="m-0 px-3 pt-3 text-muted-foreground">
          No folders yet. Add one with runs, cases, lab runs, sessions or experiments in it.
        </p>
      )}
      {rows.length > 0 && (
        <ul className="m-0 flex list-none flex-col p-1.5">
          {rows.map((row) => (
            <li
              key={row.path}
              className="group flex items-center gap-2.5 rounded px-2 py-1.5 hover:bg-accent"
            >
              <Folder size={15} className="shrink-0 text-muted-foreground" />
              <div className="flex min-w-0 flex-1 flex-col" title={row.path}>
                <span
                  className={cn(
                    "truncate font-medium",
                    !row.found && "text-muted-foreground line-through",
                  )}
                >
                  {row.path.split("/").pop()}
                </span>
                <span className="truncate text-[11px] text-muted-foreground">
                  {holds(row)}
                  {!row.saved && " · this server only"}
                </span>
              </div>
              {row.saved && (
                <button
                  title="Remove from the list (nothing on disk changes)"
                  aria-label={`Remove ${row.path}`}
                  disabled={change.isPending}
                  onClick={() => change.mutate({ to: "remove", path: row.path })}
                  className="flex shrink-0 cursor-pointer rounded border-0 bg-transparent p-1 text-muted-foreground opacity-0 group-hover:opacity-100 hover:text-foreground focus:opacity-100"
                >
                  <X size={14} />
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
      <div className="flex flex-col gap-1.5 border-t border-border p-3">
        <AddFolder
          busy={change.isPending}
          add={(path) => change.mutate({ to: "add", path })}
        />
        {change.error && (
          <p className="m-0 text-[12px] text-destructive">{change.error.message}</p>
        )}
      </div>
    </div>
  );
}

function AddFolder({ busy, add }: { busy: boolean; add: (path: string) => void }) {
  const [path, setPath] = useState("");
  const submit = () => {
    if (!path.trim()) return;
    add(path.trim());
    setPath("");
  };
  return (
    <div className="flex items-center gap-1.5">
      <input
        value={path}
        onChange={(e) => setPath(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && submit()}
        placeholder="Add a folder by its path"
        aria-label="Folder path"
        className="min-w-0 flex-1 rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground placeholder:text-muted-foreground"
      />
      <button
        onClick={submit}
        disabled={busy || !path.trim()}
        className="shrink-0 cursor-pointer rounded border-0 bg-primary px-2.5 py-1 text-[12px] text-primary-foreground disabled:cursor-default disabled:opacity-40"
      >
        Add
      </button>
    </div>
  );
}
