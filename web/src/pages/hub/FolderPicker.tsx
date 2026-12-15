import { useQuery } from "@tanstack/react-query";
import { ChevronRight } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { ErrorLine, Reading } from "@/components/ui/status";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";

/** One folder in the picker's list (`fibsem.hub.agent_settings.browse`). */
interface Row {
  name: string;
  path: string;
  /** Why it isn't opened: it holds keys or settings. */
  closed: string | null;
  /** Why it can't be a data folder. */
  refused: string | null;
}

interface Folders {
  path: string;
  parent: string | null;
  refused: string | null;
  folders: Row[];
  shortcuts: { label: string; path: string }[];
}

// The next Add folder… opens where the last one left off.
let lastOpened: string | null = null;

/** Add folder…: a folder picker served by the Hub, since a browser can't hand it
 * a path. Folders only; one at a time. */
export function FolderPicker({
  listed,
  disabled,
  onAdd,
}: {
  listed: string[];
  disabled?: boolean;
  onAdd: (folder: string) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <Button disabled={disabled} onClick={() => setOpen(true)}>
        Add folder…
      </Button>
      {open && (
        <DialogContent title="Add a data folder" className="w-[min(560px,calc(100vw-32px))]">
          <Picker
            listed={listed}
            onCancel={() => setOpen(false)}
            onAdd={(folder) => {
              onAdd(folder);
              setOpen(false);
            }}
          />
        </DialogContent>
      )}
    </Dialog>
  );
}

function Picker({
  listed,
  onCancel,
  onAdd,
}: {
  listed: string[];
  onCancel: () => void;
  onAdd: (folder: string) => void;
}) {
  const [path, setPath] = useState<string | null>(lastOpened);
  const [picked, setPicked] = useState<Row | null>(null);
  const folders = useQuery({
    queryKey: ["hub/folders", path],
    queryFn: () => api<Folders>(`/hub/folders${path ? `?path=${encodeURIComponent(path)}` : ""}`),
  });
  const go = (to: string) => {
    lastOpened = to;
    setPath(to);
    setPicked(null);
  };
  const f = folders.data;
  // With no row picked, the folder shown is the one Add takes.
  const chosen = picked ?? (f ? { name: "", path: f.path, closed: null, refused: f.refused } : null);
  const already = !!chosen && listed.includes(chosen.path);
  return (
    <div className="flex min-h-0 flex-col text-[13px]">
      {f && (
        <div className="flex flex-wrap gap-1.5 px-4 pt-3 pb-2.5">
          {f.shortcuts.map((one) => (
            <button
              key={one.label}
              onClick={() => go(one.path)}
              className="cursor-pointer rounded-full border border-border px-2.5 py-0.5 text-muted-foreground hover:bg-accent hover:text-foreground"
            >
              {one.label}
            </button>
          ))}
        </div>
      )}
      <div className="flex items-center gap-2 border-y border-border px-4 py-1.5">
        {f?.parent && (
          <Button variant="ghost" aria-label="Up" onClick={() => go(f.parent!)}>
            ..
          </Button>
        )}
        <span className="min-w-0 flex-1 truncate font-mono text-xs">{f?.path ?? path ?? "~"}</span>
      </div>
      <div className="h-[300px] overflow-y-auto">
        {folders.isLoading && <Reading className="px-4 py-2" />}
        {folders.error && <ErrorLine error={folders.error} className="px-4 py-2" />}
        {f && f.folders.length === 0 && <p className="m-0 px-4 py-2 text-muted-foreground">No folders here.</p>}
        {f?.folders.map((row) => (
          <div
            key={row.path}
            onClick={() => !row.closed && setPicked(row)}
            onDoubleClick={() => !row.closed && go(row.path)}
            className={cn(
              "flex items-center gap-2 px-4 py-1.5",
              row.closed ? "text-muted-foreground opacity-60" : "cursor-pointer hover:bg-accent",
              picked?.path === row.path && "bg-accent",
            )}
          >
            <span className="min-w-0 flex-1 truncate">{row.name}</span>
            {row.closed ? (
              <span title={row.closed}>not allowed</span>
            ) : (
              <>
                {listed.includes(row.path) && <span className="text-muted-foreground">already added</span>}
                <button
                  aria-label={`Open ${row.name}`}
                  onClick={(event) => {
                    event.stopPropagation();
                    go(row.path);
                  }}
                  className="cursor-pointer rounded p-0.5 text-muted-foreground hover:text-foreground"
                >
                  <ChevronRight size={14} />
                </button>
              </>
            )}
          </div>
        ))}
      </div>
      <div className="flex items-center gap-2.5 border-t border-border px-4 py-3">
        <span
          className="min-w-0 flex-1 truncate font-mono text-xs text-muted-foreground"
          title={chosen?.refused ?? undefined}
        >
          {chosen?.path}
        </span>
        <Button onClick={onCancel}>Cancel</Button>
        <Button
          variant="primary"
          disabled={!chosen || !!chosen.refused || already}
          title={already ? "Already added" : (chosen?.refused ?? undefined)}
          onClick={() => chosen && onAdd(chosen.path)}
        >
          Add
        </Button>
      </div>
    </div>
  );
}
