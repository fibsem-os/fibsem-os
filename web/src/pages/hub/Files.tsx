import { useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, Download, File, Folder } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { ownApi, ownFile } from "@/lib/api";
import * as fmt from "@/lib/format";
import { Markdown } from "@/lib/markdown";
import { cn } from "@/lib/utils";

/** A file in an agent's work folder (`fibsem.hub.files`). */
interface FileRow {
  /** From the work folder, with forward slashes. */
  path: string;
  size: number;
  modified: number;
}

interface Listing {
  files: FileRow[];
  more: boolean;
}

interface Node {
  name: string;
  /** The folder's own path, which is its key. */
  path: string;
  folders: Node[];
  files: FileRow[];
}

function tree(files: FileRow[]): Node {
  const root: Node = { name: "", path: "", folders: [], files: [] };
  for (const file of files) {
    const parts = file.path.split("/");
    let at = root;
    for (const part of parts.slice(0, -1)) {
      let next = at.folders.find((f) => f.name === part);
      if (!next) {
        next = { name: part, path: at.path ? `${at.path}/${part}` : part, folders: [], files: [] };
        at.folders.push(next);
      }
      at = next;
    }
    at.files.push(file);
  }
  return root;
}

const IMAGES: Record<string, string> = {
  png: "image/png",
  jpg: "image/jpeg",
  jpeg: "image/jpeg",
  gif: "image/gif",
  webp: "image/webp",
  bmp: "image/bmp",
  svg: "image/svg+xml",
};
// Over this, a file is offered to save, not read into the page.
const PREVIEW_MAX = 2 * 1024 * 1024;
const name = (path: string) => path.slice(path.lastIndexOf("/") + 1);
const ext = (path: string) => (name(path).includes(".") ? name(path).split(".").pop()!.toLowerCase() : "");
const rawPath = (session: string, path: string) =>
  `/hub/sessions/${encodeURIComponent(session)}/files/raw?path=${encodeURIComponent(path)}`;

async function save(session: string, path: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await ownFile(rawPath(session, path)));
  a.download = name(path);
  a.click();
  URL.revokeObjectURL(a.href);
}

type Shown = { image: string } | { text: string } | { none: string };

/** One file, read for the preview: a picture, its text, or why neither. */
function useShown(session: string, file: FileRow): { data?: Shown; error: Error | null } {
  const image = IMAGES[ext(file.path)];
  const found = useQuery({
    queryKey: ["hub/file", session, file.path, file.modified],
    queryFn: async (): Promise<Shown> => {
      if (file.size > PREVIEW_MAX) return { none: "Too large to show here." };
      const blob = await ownFile(rawPath(session, file.path));
      if (image) return { image: URL.createObjectURL(new Blob([blob], { type: image })) };
      const text = await blob.text();
      return text.includes("\u0000") ? { none: "Not a text file or a picture." } : { text };
    },
    staleTime: Infinity,
    gcTime: 0,
  });
  const url = found.data && "image" in found.data ? found.data.image : null;
  useEffect(() => () => void (url && URL.revokeObjectURL(url)), [url]);
  return { data: found.data, error: found.error };
}

function Preview({ session, file }: { session: string; file: FileRow }) {
  const shown = useShown(session, file);
  const kind = ext(file.path);
  let body = <p className="m-0 text-[13px] text-muted-foreground">Reading…</p>;
  if (shown.error) body = <p className="m-0 text-[13px] text-destructive">{shown.error.message}</p>;
  else if (shown.data && "none" in shown.data)
    body = <p className="m-0 text-[13px] text-muted-foreground">{shown.data.none}</p>;
  else if (shown.data && "image" in shown.data)
    body = <img src={shown.data.image} alt={name(file.path)} className="mx-auto block max-h-[66vh] max-w-full" />;
  else if (shown.data && kind === "md")
    body = (
      <div className="text-[13px]">
        <Markdown text={shown.data.text} doc />
      </div>
    );
  else if (shown.data) {
    let text = shown.data.text;
    if (kind === "json")
      try {
        text = JSON.stringify(JSON.parse(text), null, 2);
      } catch {
        // Shown as it is.
      }
    body = <pre className="m-0 font-mono text-xs break-words whitespace-pre-wrap">{text}</pre>;
  }
  return (
    <>
      <div className="min-h-0 flex-1 overflow-auto px-4 py-3.5">{body}</div>
      <div className="flex items-center gap-2.5 border-t border-border px-4 py-2.5 text-xs text-muted-foreground">
        <span className="min-w-0 flex-1 truncate">
          {file.path} · {fmt.bytes(file.size)} · {fmt.when(file.modified)}
        </span>
        <Button onClick={() => void save(session, file.path)}>
          <Download size={14} />
          Download
        </Button>
      </div>
    </>
  );
}

function Branch({
  node,
  depth,
  closed,
  toggle,
  open,
}: {
  node: Node;
  depth: number;
  closed: Set<string>;
  toggle: (path: string) => void;
  open: (file: FileRow) => void;
}) {
  const row = "flex w-full cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent py-1 pr-2 text-left text-[13px] hover:bg-accent";
  const indent = { paddingLeft: 8 + depth * 14 };
  return (
    <>
      {node.folders.map((folder) => {
        const shut = closed.has(folder.path);
        return (
          <div key={folder.path}>
            <button className={row} style={indent} aria-expanded={!shut} onClick={() => toggle(folder.path)}>
              {shut ? <ChevronRight size={13} /> : <ChevronDown size={13} />}
              <Folder size={13} className="shrink-0 text-muted-foreground" />
              <span className="truncate">{folder.name}</span>
            </button>
            {!shut && <Branch node={folder} depth={depth + 1} closed={closed} toggle={toggle} open={open} />}
          </div>
        );
      })}
      {node.files.map((file) => (
        <button key={file.path} className={row} style={indent} onClick={() => open(file)}>
          <span className="w-[13px] shrink-0" />
          <File size={13} className="shrink-0 text-muted-foreground" />
          <span className="min-w-0 flex-1 truncate">{name(file.path)}</span>
          <span className="shrink-0 text-xs text-muted-foreground">{fmt.bytes(file.size)}</span>
        </button>
      ))}
    </>
  );
}

/** What an agent on the hub computer has in its own work folder: a tree of its
 * files, each opened in a preview. Looking only: nothing is changed here. */
export function FilesTab({ session }: { session: string }) {
  const listing = useQuery({
    queryKey: ["hub/files", session],
    queryFn: () => ownApi<Listing>(`/hub/sessions/${encodeURIComponent(session)}/files`),
    refetchInterval: 5000,
  });
  const [closed, setClosed] = useState<Set<string>>(new Set());
  const [shown, setShown] = useState<FileRow | null>(null);
  const root = useMemo(() => tree(listing.data?.files ?? []), [listing.data]);
  const toggle = (path: string) =>
    setClosed((was) => {
      const next = new Set(was);
      if (!next.delete(path)) next.add(path);
      return next;
    });
  return (
    <div className="flex flex-col gap-0.5">
      {listing.error && <p className="m-0 text-[13px] text-destructive">{(listing.error as Error).message}</p>}
      {listing.data && listing.data.files.length === 0 && (
        <p className="m-0 text-[13px] text-muted-foreground">No files in the agent's folder yet.</p>
      )}
      <Branch node={root} depth={0} closed={closed} toggle={toggle} open={setShown} />
      {listing.data?.more && (
        <p className={cn("m-0 pt-1 text-xs text-muted-foreground")}>
          Only the first {listing.data.files.length} files are listed.
        </p>
      )}
      <Dialog open={shown !== null} onOpenChange={(open) => !open && setShown(null)}>
        {shown && (
          <DialogContent title={name(shown.path)}>
            <Preview session={session} file={shown} />
          </DialogContent>
        )}
      </Dialog>
    </div>
  );
}
