import { Side } from "../Side";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Layers, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Popup } from "@/components/ui/popup";
import { ErrorLine, Reading } from "@/components/ui/status";
import { WARN_COLOR } from "@/lib/tokens";
import { cn } from "@/lib/utils";
import { SELECT, call } from "../ui";
import { CaseRow, taskName } from "./types";
import { StatusIcon } from "./CaseList";

// Pinned case sets: a named list of ready cases, each with its key as it was
// when it joined, so `evals run --set NAME` runs exactly those cases and
// keys. A set is a NAME.set.yaml file in a listed folder (the one named
// `sets`, unless another is chosen). A case is put in a set from the case
// (the Sets button); the Sets tab lists every set and its cases. A case whose
// key changed since it joined is marked, and pinning it again takes today's
// key.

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

function useSetChange() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: ({ path, body }: { path: string; body: object }) =>
      call<SetListing>(path, body),
    onSuccess: (next) => client.setQueryData(SETS_KEY, next),
  });
}

const setPath = (name: string, to: "add" | "remove") =>
  `/evals/sets/${encodeURIComponent(name)}/${to}`;

/** A small amber dot and why a set's case can't run as pinned. */
function Problem({ text }: { text: string }) {
  return (
    <span className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
      <span
        className="size-1.5 shrink-0 rounded-full"
        style={{ background: WARN_COLOR }}
      />
      {text}
    </span>
  );
}

// --- on a case ----------------------------------------------------------------

/** The Sets button on a case: which sets hold it, put it in or take it out. */
export function SetsButton({ id, ready }: { id: string; ready: boolean }) {
  const sets = useSets();
  const holding = (sets.data?.sets ?? []).filter((s) =>
    s.cases.some((c) => c.id === id),
  ).length;
  return (
    <Popup
      label="Sets"
      align="right"
      side="below"
      className="top-[calc(100%+4px)] bottom-auto w-[260px] p-0"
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
          Sets{holding ? ` (${holding})` : ""}
        </button>
      )}
    >
      {() => <SetsPanel id={id} ready={ready} />}
    </Popup>
  );
}

function SetsPanel({ id, ready }: { id: string; ready: boolean }) {
  const sets = useSets();
  const change = useSetChange();
  if (sets.isError) return <ErrorLine error={sets.error} className="p-3" />;
  if (!sets.data) return <Reading className="p-3" />;
  return (
    <div className="flex flex-col text-[13px]">
      {!ready && (
        <p className="m-0 px-3 pt-3 text-[12px] text-muted-foreground">
          Mark the case ready to put it in a set.
        </p>
      )}
      {sets.data.sets.length > 0 && (
        <ul className="m-0 flex list-none flex-col p-1.5">
          {sets.data.sets.map((s) => {
            const entry = s.cases.find((c) => c.id === id);
            return (
              <li key={s.path}>
                <button
                  disabled={change.isPending || (!entry && !ready)}
                  onClick={() =>
                    change.mutate({
                      path: setPath(s.name, entry ? "remove" : "add"),
                      body: { case: id },
                    })
                  }
                  title={
                    entry ? "Take it out of this set" : "Put it in this set"
                  }
                  className="flex w-full cursor-pointer items-center gap-2 rounded border-0 bg-transparent px-2 py-1.5 text-left text-foreground hover:bg-accent disabled:cursor-default disabled:opacity-50"
                >
                  <span
                    className={cn(
                      "flex size-4 shrink-0 items-center justify-center rounded border border-input",
                      entry &&
                        "border-primary bg-primary text-primary-foreground",
                    )}
                  >
                    {entry && <Check size={12} />}
                  </span>
                  <span className="min-w-0 flex-1 truncate">{s.name}</span>
                  {entry?.problem && <Problem text={entry.problem} />}
                </button>
              </li>
            );
          })}
        </ul>
      )}
      <div className="flex flex-col gap-1.5 border-t border-border p-3">
        <NewSet folders={sets.data.folders} change={change} />
      </div>
    </div>
  );
}

function NewSet({
  folders,
  change,
}: {
  folders: string[];
  change: ReturnType<typeof useSetChange>;
}) {
  const [name, setName] = useState("");
  // sets go in the listed folder named "sets"; asked only when there is none
  const home = folders.find((f) => f.split("/").pop() === "sets");
  const [folder, setFolder] = useState(home ?? folders[0] ?? "");
  const submit = () => {
    if (!name.trim()) return;
    change.mutate({
      path: "/evals/sets/new",
      body: { name: name.trim(), folder: home ? "" : folder },
    });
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
          disabled={change.isPending || !name.trim()}
          className="shrink-0 cursor-pointer rounded border-0 bg-primary px-2.5 py-1 text-[12px] text-primary-foreground disabled:cursor-default disabled:opacity-40"
        >
          Make
        </button>
      </div>
      {!home && folders.length > 0 && (
        <label className="flex items-center gap-1.5 text-[12px] text-muted-foreground">
          in
          <select
            value={folder}
            onChange={(e) => setFolder(e.target.value)}
            className={cn(SELECT, "min-w-0 flex-1 text-[12px]")}
          >
            {folders.map((f) => (
              <option key={f} value={f} title={f}>
                {f.split("/").pop()}
              </option>
            ))}
          </select>
        </label>
      )}
      {change.error && (
        <p className="m-0 text-[12px] text-destructive">
          {change.error.message}
        </p>
      )}
    </>
  );
}

// --- the Sets tab -------------------------------------------------------------

/** Every set and its cases; a case opens on the Cases tab. */
export function SetsView({ open }: { open: (id: string) => void }) {
  const sets = useSets();
  const change = useSetChange();
  const rows = useQuery({
    queryKey: ["evals-casebook-list"],
    queryFn: () => call<{ cases: CaseRow[] }>("/evals/cases"),
  });
  const [picked, setPicked] = useState<string | null>(null);
  const all = sets.data?.sets ?? [];
  useEffect(() => {
    if (!picked && all.length) setPicked(all[0].name);
  }, [picked, all]);
  if (sets.isError) return <ErrorLine error={sets.error} className="p-4" />;
  if (!sets.data) return <Reading className="p-4" />;
  const shown = all.find((s) => s.name === picked);
  const byId = new Map((rows.data?.cases ?? []).map((r) => [r.id, r]));
  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      <Side className="flex flex-col gap-3 text-[13px]">
        {all.length === 0 && (
          <p className="m-0 px-2 text-[12px] text-muted-foreground">
            No sets yet. A set pins ready cases and their keys, so a run takes
            exactly those: <code>evals run CASES --set NAME</code>.
          </p>
        )}
        <nav className="flex flex-col gap-0.5">
          {all.map((s) => (
            <button
              key={s.path}
              onClick={() => setPicked(s.name)}
              title={s.path}
              className={cn(
                "flex cursor-pointer items-center gap-2 rounded border-0 px-2 py-1.5 text-left text-foreground",
                s.name === picked
                  ? "bg-accent"
                  : "bg-transparent hover:bg-accent",
              )}
            >
              <span className="min-w-0 flex-1 truncate">{s.name}</span>
              {s.problems > 0 && (
                <span
                  className="size-1.5 shrink-0 rounded-full"
                  style={{ background: WARN_COLOR }}
                  title={`${s.problems} can't run as pinned`}
                />
              )}
              <span className="text-[11px] text-muted-foreground">
                {s.cases.length}
              </span>
            </button>
          ))}
        </nav>
        <div className="flex flex-col gap-1.5 border-t border-border pt-3">
          <NewSet folders={sets.data.folders} change={change} />
        </div>
      </Side>
      <div className="min-w-0 max-w-3xl flex-1 overflow-y-auto p-4">
        {shown && (
          <div className="flex flex-col gap-3">
            <header className="flex flex-col gap-0.5">
              <h2 className="m-0 text-[15px] font-semibold">{shown.name}</h2>
              <span className="text-[12px] text-muted-foreground">
                {shown.cases.length} cases
                {shown.problems > 0 &&
                  ` · ${shown.problems} can't run until pinned again`}
                {" · "}
                <code>--set {shown.name}</code>
              </span>
            </header>
            {shown.cases.length === 0 && (
              <p className="m-0 text-[13px] text-muted-foreground">
                Empty. Open a ready case and put it in this set with its Sets
                button.
              </p>
            )}
            <ul className="m-0 flex list-none flex-col p-0 text-[13px]">
              {shown.cases.map((c) => {
                const row = byId.get(c.id);
                return (
                  <li
                    key={c.id}
                    className="group flex items-center gap-3 rounded px-2 py-1.5 hover:bg-accent"
                  >
                    <StatusIcon status={row?.status ?? ""} />
                    <button
                      onClick={() => open(row?.ref ?? c.id)}
                      disabled={!row}
                      className="min-w-0 cursor-pointer truncate border-0 bg-transparent p-0 text-left text-[13px] text-foreground hover:underline disabled:cursor-default"
                    >
                      {c.id}
                    </button>
                    <span className="shrink-0 text-[12px] text-muted-foreground">
                      {row ? taskName(row.task) : ""}
                    </span>
                    <span className="ml-auto flex shrink-0 items-center gap-2">
                      {c.problem && <Problem text={c.problem} />}
                      {c.problem && row?.status === "ready" && (
                        <button
                          disabled={change.isPending}
                          onClick={() =>
                            change.mutate({
                              path: setPath(shown.name, "add"),
                              body: { case: row.ref },
                            })
                          }
                          className="cursor-pointer border-0 bg-transparent p-0 text-[12px] text-link hover:underline"
                        >
                          Pin today's key
                        </button>
                      )}
                      <button
                        title="Take it out of the set"
                        aria-label={`Take ${c.id} out of ${shown.name}`}
                        disabled={change.isPending}
                        onClick={() =>
                          change.mutate({
                            path: setPath(shown.name, "remove"),
                            body: { case: c.id },
                          })
                        }
                        className="flex cursor-pointer rounded border-0 bg-transparent p-1 text-muted-foreground opacity-0 group-hover:opacity-100 hover:text-foreground focus:opacity-100"
                      >
                        <X size={14} />
                      </button>
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}
