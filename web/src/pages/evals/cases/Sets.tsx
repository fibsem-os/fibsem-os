import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Layers } from "lucide-react";
import { useState } from "react";
import { Popup } from "@/components/ui/popup";
import { ErrorLine, Reading } from "@/components/ui/status";
import { cn } from "@/lib/utils";
import { SELECT, call } from "../ui";

// Pinned case sets: a named list of ready cases, each with its key as it was
// when it joined, so `evals run --set NAME` runs exactly those cases and
// keys. A set is a NAME.set.yaml file at the top of a listed folder. From a
// case, the Sets button puts it in a set or takes it out; a case whose key
// changed since it joined is flagged, and adding it again pins today's key.

export interface SetCase {
  id: string;
  problem: string;
}

export interface CaseSet {
  name: string;
  path: string;
  cases: SetCase[];
  problems: number;
}

export interface SetListing {
  sets: CaseSet[];
  folders: string[];
}

export const SETS_KEY = ["evals-sets"];

export function useSets() {
  return useQuery({
    queryKey: SETS_KEY,
    queryFn: () => call<SetListing>("/evals/sets"),
  });
}

/** The Sets button on a case: which sets hold it, add or take it out. */
export function SetsButton({ id, ready }: { id: string; ready: boolean }) {
  const sets = useSets();
  const holding = (sets.data?.sets ?? []).filter((s) =>
    s.cases.some((c) => c.id === id),
  );
  return (
    <Popup
      label="Sets"
      align="right"
      side="below"
      className="top-[calc(100%+4px)] bottom-auto w-[300px] p-0"
      trigger={(isOpen, toggle) => (
        <button
          onClick={toggle}
          aria-haspopup="dialog"
          aria-expanded={isOpen}
          title="The pinned case sets this case is in"
          className={cn(
            "flex cursor-pointer items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[13px] hover:bg-accent",
            isOpen ? "text-foreground" : "text-muted-foreground",
          )}
        >
          <Layers size={15} />
          {holding.length ? `In ${holding.length} set${holding.length > 1 ? "s" : ""}` : "Sets"}
        </button>
      )}
    >
      {() => <SetsPanel id={id} ready={ready} />}
    </Popup>
  );
}

function SetsPanel({ id, ready }: { id: string; ready: boolean }) {
  const client = useQueryClient();
  const sets = useSets();
  const change = useMutation({
    mutationFn: ({ path, body }: { path: string; body: object }) =>
      call<SetListing>(path, body),
    onSuccess: (next) => client.setQueryData(SETS_KEY, next),
  });
  if (sets.isError) return <ErrorLine error={sets.error} className="p-3" />;
  if (!sets.data) return <Reading className="p-3" />;
  const toggle = (s: CaseSet, inIt: boolean) =>
    change.mutate({
      path: `/evals/sets/${encodeURIComponent(s.name)}/${inIt ? "remove" : "add"}`,
      body: { case: id },
    });
  return (
    <div className="flex flex-col text-[13px]">
      {!ready && (
        <p className="m-0 px-3 pt-3 text-[12px] text-muted-foreground">
          Only a ready case can join a set.
        </p>
      )}
      {sets.data.sets.length === 0 && (
        <p className="m-0 px-3 pt-3 text-muted-foreground">No sets yet.</p>
      )}
      {sets.data.sets.length > 0 && (
        <ul className="m-0 flex list-none flex-col p-1.5">
          {sets.data.sets.map((s) => {
            const entry = s.cases.find((c) => c.id === id);
            const inIt = !!entry;
            return (
              <li key={s.path} className="flex flex-col">
                <button
                  disabled={change.isPending || (!inIt && !ready)}
                  onClick={() => toggle(s, inIt)}
                  title={s.path}
                  className="flex cursor-pointer items-center gap-2 rounded border-0 bg-transparent px-2 py-1.5 text-left text-foreground hover:bg-accent disabled:cursor-default disabled:opacity-50"
                >
                  <span
                    className={cn(
                      "flex size-4 shrink-0 items-center justify-center rounded border border-input",
                      inIt && "border-primary bg-primary text-primary-foreground",
                    )}
                  >
                    {inIt && <Check size={12} />}
                  </span>
                  <span className="min-w-0 flex-1 truncate">{s.name}</span>
                  <span className="shrink-0 text-[11px] text-muted-foreground">
                    {s.cases.length}
                  </span>
                </button>
                {entry?.problem && (
                  <div className="flex items-center gap-2 pr-2 pb-1 pl-8 text-[12px]">
                    <span className="text-destructive">{entry.problem}</span>
                    {ready && (
                      <button
                        disabled={change.isPending}
                        onClick={() =>
                          change.mutate({
                            path: `/evals/sets/${encodeURIComponent(s.name)}/add`,
                            body: { case: id },
                          })
                        }
                        className="cursor-pointer border-0 bg-transparent p-0 text-[12px] text-link hover:underline"
                      >
                        Pin today's key
                      </button>
                    )}
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
      <div className="flex flex-col gap-1.5 border-t border-border p-3">
        <NewSet
          folders={sets.data.folders}
          busy={change.isPending}
          make={(name, folder) =>
            change.mutate({ path: "/evals/sets/new", body: { name, folder } })
          }
        />
        {change.error && (
          <p className="m-0 text-[12px] text-destructive">
            {change.error.message}
          </p>
        )}
      </div>
    </div>
  );
}

function NewSet({
  folders,
  busy,
  make,
}: {
  folders: string[];
  busy: boolean;
  make: (name: string, folder: string) => void;
}) {
  const [name, setName] = useState("");
  // a listed folder named "sets" is where sets go, when there is one
  const [folder, setFolder] = useState(
    folders.find((f) => f.split("/").pop() === "sets") ?? folders[0] ?? "",
  );
  const submit = () => {
    if (!name.trim() || !folder) return;
    make(name.trim(), folder);
    setName("");
  };
  return (
    <>
      <div className="flex items-center gap-1.5">
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && submit()}
          placeholder="New set, e.g. paper-v1"
          aria-label="New set's name"
          className="min-w-0 flex-1 rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground placeholder:text-muted-foreground"
        />
        <button
          onClick={submit}
          disabled={busy || !name.trim() || !folder}
          className="shrink-0 cursor-pointer rounded border-0 bg-primary px-2.5 py-1 text-[12px] text-primary-foreground disabled:cursor-default disabled:opacity-40"
        >
          Make
        </button>
      </div>
      {folders.length > 1 && (
        <label className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
          in
          <select
            value={folder}
            onChange={(e) => setFolder(e.target.value)}
            className={cn(SELECT, "min-w-0 flex-1 text-[12px]")}
          >
            {folders.map((f) => (
              <option key={f} value={f}>
                {f}
              </option>
            ))}
          </select>
        </label>
      )}
    </>
  );
}
