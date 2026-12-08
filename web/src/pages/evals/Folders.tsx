import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderOpen, X } from "lucide-react";
import { useState } from "react";
import { Popup } from "@/components/ui/popup";
import { cn } from "@/lib/utils";
import { call } from "./ui";

// The folders the eval server reads: runs, cases and lab runs. The list is a
// file the server reads again on every request (`evals folders list` shows
// it), so a folder added here shows on every tab at once, no restart. Folders
// given to `serve` on its command line are for that server only: shown here,
// not removable. A path is typed or pasted; the page cannot browse the disk.

const KINDS = ["runs", "cases", "lab"] as const;
type Kind = (typeof KINDS)[number];

const TITLE: Record<Kind, string> = {
  runs: "Runs",
  cases: "Cases",
  lab: "Lab runs",
};

interface Row {
  path: string;
  saved: boolean;
  found: boolean;
}

type Listing = { file: string } & Record<Kind, Row[]>;

export function FoldersButton() {
  return (
    <Popup
      label="Folders"
      align="right"
      side="below"
      className="top-[calc(100%+4px)] bottom-auto w-[440px]"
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
    mutationFn: ({ to, kind, path }: { to: string; kind: Kind; path: string }) =>
      call<Listing>(`/evals/folders/${to}`, { kind, path }),
    onSuccess: (next) => {
      client.setQueryData(["evals-folders"], next);
      // every tab reads the folders: read them all again
      client.invalidateQueries({
        predicate: (q) => q.queryKey[0] !== "evals-folders",
      });
    },
  });
  if (list.isError)
    return <p className="m-0 text-[13px] text-destructive">{String(list.error)}</p>;
  if (!list.data)
    return <p className="m-0 text-[13px] text-muted-foreground">Reading…</p>;
  const d = list.data;
  return (
    <div className="flex flex-col gap-3 text-[13px]">
      {KINDS.map((kind) => (
        <section key={kind} className="flex flex-col gap-1">
          <div className="text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
            {TITLE[kind]}
          </div>
          {d[kind].length === 0 && (
            <div className="text-[12px] text-muted-foreground">None.</div>
          )}
          {d[kind].map((row) => (
            <div key={row.path} className="flex items-center gap-2">
              <span
                title={row.path}
                className={cn(
                  "min-w-0 flex-1 truncate font-mono text-[12px]",
                  !row.found && "text-muted-foreground line-through",
                )}
              >
                {row.path}
              </span>
              {!row.saved && (
                <span className="shrink-0 text-[11px] text-muted-foreground">
                  this server only
                </span>
              )}
              {row.saved && (
                <button
                  title="Remove from the list (nothing on disk changes)"
                  aria-label={`Remove ${row.path}`}
                  disabled={change.isPending}
                  onClick={() => change.mutate({ to: "remove", kind, path: row.path })}
                  className="flex shrink-0 cursor-pointer rounded border-0 bg-transparent p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground"
                >
                  <X size={14} />
                </button>
              )}
            </div>
          ))}
          <AddFolder
            busy={change.isPending}
            add={(path) => change.mutate({ to: "add", kind, path })}
          />
        </section>
      ))}
      {change.error && (
        <p className="m-0 text-[12px] text-destructive">{String(change.error.message)}</p>
      )}
      <p className="m-0 text-[11px] text-muted-foreground">
        Saved in <span className="font-mono">{d.file}</span>
      </p>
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
        placeholder="Add a folder: type or paste its path"
        className="min-w-0 flex-1 rounded border border-input bg-accent px-2 py-1 font-mono text-[12px] text-foreground"
      />
      <button
        onClick={submit}
        disabled={busy || !path.trim()}
        className="shrink-0 cursor-pointer rounded border border-border bg-transparent px-2 py-1 text-[12px] text-foreground hover:bg-accent disabled:cursor-default disabled:opacity-50"
      >
        Add
      </button>
    </div>
  );
}
