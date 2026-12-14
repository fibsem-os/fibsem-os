import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ListFilter, Plus, Trash2, X } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Popup } from "@/components/ui/popup";
import { ErrorLine, Reading } from "@/components/ui/status";
import { day } from "@/lib/format";
import { WARN_COLOR } from "@/lib/tokens";
import { cn } from "@/lib/utils";
import { Side } from "./Side";
import { Section, Split } from "./cases/parts";
import { Dot, SELECT, SearchBox, call, percent } from "./ui";

// Ablations: a playbook with one part left out, to measure what that part is
// worth. Each is a NAME.ablation.yaml in a listed folder (the one named
// `ablations`), chosen with `evals matrix --ablations NAME,...`. The tab shows
// an ablation as its list of changes, edited in place, what the agent then
// gets, the file itself, and beside it the runs that used it. A saved edit
// changes the file's hash, so later runs are another setup.

interface Difference {
  field: string;
  before: unknown;
  after: unknown;
}

interface AblationRun {
  id: string;
  label: string;
  started: string | null;
  model: string;
  runs: number;
  hits: number;
  spent_usd: number;
  file_changed: boolean;
}

interface Ablation {
  name: string;
  path: string;
  description: string;
  playbook: string;
  hash: string;
  differences: Difference[];
  flat: string;
  problem: string | null;
  runs: AblationRun[];
}

interface Options {
  playbooks: string[];
  fields: string[];
  // each part's entries by name, in the playbook and what it extends
  holds: Record<string, string[]>;
  agents: string[];
  // each subagent's description
  about: Record<string, string>;
  // each session setting as the playbook loads it; absent is the default
  now: Record<string, unknown>;
  session: { mode: string[]; knowledge: string[]; numbers: string[] };
}

// a whole part left out, one entry of a part, or a session setting
type Change =
  | { kind: "field"; name: string }
  | { kind: "entry"; field: string; name: string }
  | { kind: "set"; name: string; value: string };

interface Draft {
  description: string;
  playbook: string;
  changes: Change[];
}

type FileData = Record<string, unknown>;

const KEY = ["evals-ablations"];

// A playbook part by what it is; the field's own name where none is given.
const PART_NAMES: Record<string, string> = {
  agents: "Subagents",
  skills: "Skills",
  optional: "Optional skills",
  tools: "Tools loaded at the start",
  mcp: "Lab servers",
  hooks: "Hooks",
  reminders: "Reminders",
  rules: "Rules",
  scores: "Scored results",
  second_look: "Second looks",
};

const ICON =
  "flex shrink-0 cursor-pointer items-center rounded border-0 bg-transparent p-1.5 hover:bg-accent hover:text-foreground";

function draftOf(data: FileData): Draft {
  const set = (data.set ?? {}) as { session?: Record<string, unknown> };
  const remove = data.remove ?? [];
  const removed: Change[] = Array.isArray(remove)
    ? remove.map((name): Change => ({ kind: "field", name: String(name) }))
    : Object.entries(remove as Record<string, unknown>).flatMap(
        ([field, names]): Change[] =>
          names === "all"
            ? [{ kind: "field", name: field }]
            : ((names as string[]) ?? []).map((name) => ({
                kind: "entry",
                field,
                name,
              })),
      );
  return {
    description: String(data.description ?? ""),
    playbook: String(data.playbook ?? "autolamella"),
    changes: [
      ...removed,
      ...Object.entries(set.session ?? {}).map(
        ([name, v]): Change => ({ kind: "set", name, value: String(v) }),
      ),
    ],
  };
}

/** The draft as the file's fields, the way the server saves it: ``remove``
 * a list of whole parts, or a mapping once single entries are left out. */
function dataOf(d: Draft, numbers: string[]): FileData {
  const whole = d.changes.flatMap((c) => (c.kind === "field" ? [c.name] : []));
  const entries = d.changes.flatMap((c) => (c.kind === "entry" ? [c] : []));
  const remove = entries.length
    ? {
        ...Object.fromEntries(
          [...new Set(entries.map((e) => e.field))].map((f) => [
            f,
            entries.filter((e) => e.field === f).map((e) => e.name),
          ]),
        ),
        ...Object.fromEntries(whole.map((f) => [f, "all"])),
      }
    : whole;
  const session = Object.fromEntries(
    d.changes.flatMap((c) =>
      c.kind === "set" && c.value !== ""
        ? [[c.name, numbers.includes(c.name) ? Number(c.value) : c.value]]
        : [],
    ),
  );
  return {
    ...(d.description && { description: d.description }),
    playbook: d.playbook,
    ...((Array.isArray(remove) ? remove.length : true) && { remove }),
    ...(Object.keys(session).length && { set: { session } }),
  };
}

/** A list entry of the loaded playbook by its name: a skill entry by its
 * skill, a reminder by when it is given, a second look by task/kind. */
const named = (v: unknown): string => {
  if (typeof v !== "object" || !v) return String(v);
  const o = v as Record<string, unknown>;
  if (o.skill ?? o.name ?? o.when) return String(o.skill ?? o.name ?? o.when);
  if (o.task) return `${o.task}/${o.kind ?? ""}`;
  return JSON.stringify(v);
};

const Heading = ({ children }: { children: ReactNode }) => (
  <h3 className="m-0 text-[11px] font-semibold tracking-wide text-muted-foreground uppercase">
    {children}
  </h3>
);

export function AblationsView() {
  const list = useQuery({
    queryKey: KEY,
    queryFn: () =>
      call<{ ablations: Ablation[]; folders: string[] }>("/evals/ablations"),
  });
  const [picked, setPicked] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);
  const [query, setQuery] = useState("");
  const [only, setOnly] = useState<{
    playbook: string | null;
    runs: string | null;
  }>({ playbook: null, runs: null });
  const all = list.data?.ablations ?? [];
  const playbooks = [...new Set(all.map((a) => a.playbook))];
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const shownList = all.filter(
    (a) =>
      (only.playbook === null || a.playbook === only.playbook) &&
      (only.runs === null || (only.runs === "run") === a.runs.length > 0) &&
      words.every((w) =>
        [a.name, a.description].join(" ").toLowerCase().includes(w),
      ),
  );
  const filtered = only.playbook !== null || only.runs !== null;
  const group = (
    title: string,
    values: (string | null)[],
    field: "playbook" | "runs",
    label: (v: string) => string,
  ) => (
    <>
      <div className="px-2 pt-1 pb-0.5 text-[11px] text-muted-foreground">
        {title}
      </div>
      {values.map((v) => (
        <button
          key={v ?? "all"}
          role="menuitemradio"
          aria-checked={only[field] === v}
          className={cn(
            "flex cursor-pointer items-center gap-2 rounded border-0 bg-transparent px-2 py-1.5 text-left text-[13px] text-foreground hover:bg-accent",
            only[field] === v && "bg-accent",
          )}
          onClick={() => setOnly({ ...only, [field]: v })}
        >
          {v === null ? "All" : label(v)}
        </button>
      ))}
    </>
  );
  useEffect(() => {
    if (!picked && all.length) setPicked(all[0].name);
  }, [picked, all]);
  if (list.isError) return <ErrorLine error={list.error} className="p-4" />;
  if (!list.data) return <Reading className="p-4" />;
  const shown = all.find((a) => a.name === picked) ?? null;
  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      <Side className="flex flex-col gap-1 text-[13px]">
        <div className="flex items-center gap-1 pb-2">
          <SearchBox
            value={query}
            set={setQuery}
            label="Search ablations"
            className="flex-1"
          />
          <Popup
            label="Filter"
            align="right"
            side="below"
            className="top-[calc(100%+4px)] bottom-auto w-48"
            trigger={(isOpen, toggle) => (
              <button
                className={cn(
                  ICON,
                  filtered ? "text-link" : "text-muted-foreground",
                )}
                title="Filter"
                aria-label="Filter"
                aria-haspopup="menu"
                aria-expanded={isOpen}
                onClick={toggle}
              >
                <ListFilter size={16} />
              </button>
            )}
          >
            {() => (
              <div role="menu" className="flex flex-col p-1">
                {group(
                  "Starts from",
                  [null, ...playbooks],
                  "playbook",
                  (v) => v,
                )}
                <div className="my-1 border-t border-border" />
                {group("Runs", [null, "run", "not run"], "runs", (v) =>
                  v === "run" ? "Has runs" : "Not run yet",
                )}
              </div>
            )}
          </Popup>
          <button
            onClick={() => setAdding(true)}
            title="New ablation"
            aria-label="New ablation"
            className={cn(ICON, "text-muted-foreground")}
          >
            <Plus size={16} />
          </button>
        </div>
        <NewAblation
          open={adding}
          made={(name) => {
            setAdding(false);
            setPicked(name);
          }}
          cancel={() => setAdding(false)}
        />
        <nav className="flex flex-col gap-0.5">
          {shownList.map((a) => (
            <button
              key={a.path}
              onClick={() => setPicked(a.name)}
              title={a.path}
              className={cn(
                "flex cursor-pointer items-center gap-2 rounded border-0 px-2 py-1.5 text-left text-foreground",
                a.name === picked
                  ? "bg-accent"
                  : "bg-transparent hover:bg-accent",
              )}
            >
              <span className="min-w-0 flex-1 truncate">{a.name}</span>
              {a.problem && <Dot colour={WARN_COLOR} title={a.problem} />}
              <span className="text-[11px] text-muted-foreground">
                {a.runs.length || ""}
              </span>
            </button>
          ))}
          {!shownList.length && (
            <p className="m-0 px-2 text-[12px] text-muted-foreground">
              No ablations match.
            </p>
          )}
        </nav>
      </Side>
      {shown && (
        <Page
          key={shown.path}
          ablation={shown}
          moved={setPicked}
        />
      )}
    </div>
  );
}

/** The small "New ablation" window: its name and the playbook it starts
 * from; the changes are added on its page. */
function NewAblation({
  open,
  made,
  cancel,
}: {
  open: boolean;
  made: (name: string) => void;
  cancel: () => void;
}) {
  const client = useQueryClient();
  const [name, setName] = useState("");
  const [playbook, setPlaybook] = useState("autolamella");
  const playbooks = useQuery({
    queryKey: ["evals-ablation-options", "autolamella"],
    enabled: open,
    queryFn: () =>
      call<Options>("/evals/ablations/options?playbook=autolamella"),
  });
  const make = useMutation({
    mutationFn: () =>
      call<{ name: string }>("/evals/ablations/save", {
        name: name.trim(),
        was: "",
        data: { playbook },
      }),
    onSuccess: async (r) => {
      await client.invalidateQueries({ queryKey: KEY });
      setName("");
      made(r.name);
    },
  });
  const submit = () => name.trim() && make.mutate();
  return (
    <Dialog open={open} onOpenChange={(o) => !o && cancel()}>
      {open && (
        <DialogContent
          title="New ablation"
          className="w-[min(420px,calc(100vw-32px))]"
        >
          <div className="flex flex-col gap-3 p-4 text-[13px]">
            <label className="flex flex-col gap-1">
              <span className="text-[12px] text-muted-foreground">Name</span>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && submit()}
                autoFocus
                placeholder="e.g. no-verifier"
                className="rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground placeholder:text-muted-foreground"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[12px] text-muted-foreground">
                Starts from
              </span>
              <select
                value={playbook}
                onChange={(e) => setPlaybook(e.target.value)}
                className={SELECT}
              >
                {(playbooks.data?.playbooks ?? [playbook]).map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
            {make.error && (
              <p className="m-0 text-[12px] text-destructive">
                {make.error.message}
              </p>
            )}
            <div className="flex justify-end gap-1.5 pt-1">
              <Button variant="ghost" onClick={cancel}>
                Cancel
              </Button>
              <Button
                variant="primary"
                onClick={submit}
                disabled={make.isPending || !name.trim()}
              >
                Make
              </Button>
            </div>
          </div>
        </DialogContent>
      )}
    </Dialog>
  );
}

/** One ablation: its changes edited in place, what the agent gets, the file,
 * and the runs that used it on the right. */
function Page({
  ablation: a,
  moved,
}: {
  ablation: Ablation;
  moved: (name: string | null) => void;
}) {
  const file = useQuery({
    queryKey: ["evals-ablation-file", a.path, a.hash],
    queryFn: () =>
      call<{ text: string; data: FileData }>(
        `/evals/ablations/${encodeURIComponent(a.name)}/file`,
      ),
  });
  return (
    <div className="flex min-w-0 flex-1 flex-col overflow-y-auto p-4">
      <Split
        main={
          file.data ? (
            <Editor
              ablation={a}
              text={file.data.text}
              data={file.data.data}
              moved={moved}
            />
          ) : file.isError ? (
            <ErrorLine error={file.error} />
          ) : (
            <Reading />
          )
        }
        side={<Runs ablation={a} />}
        info={(side) => side}
      />
    </div>
  );
}

function Editor({
  ablation: a,
  text,
  data,
  moved,
}: {
  ablation: Ablation;
  text: string;
  data: FileData;
  // the ablation now has this name, or none once deleted
  moved: (name: string | null) => void;
}) {
  const client = useQueryClient();
  const saved = draftOf(data);
  const [draft, setDraft] = useState(saved);
  const [name, setName] = useState(a.name);
  const [deleting, setDeleting] = useState(false);
  const [flat, setFlat] = useState(false);
  const options = useQuery({
    queryKey: ["evals-ablation-options", draft.playbook],
    queryFn: () =>
      call<Options>(
        `/evals/ablations/options?playbook=${encodeURIComponent(draft.playbook)}`,
      ),
  });
  const numbers = options.data?.session.numbers ?? [];
  const dirty =
    JSON.stringify(dataOf(draft, numbers)) !==
    JSON.stringify(dataOf(saved, numbers));
  // Every edit is saved as it is made: there is no Save to forget.
  const save = useMutation({
    mutationFn: (to: { draft: Draft; name: string }) =>
      call<{ name: string }>("/evals/ablations/save", {
        name: to.name,
        was: a.name,
        data: dataOf(to.draft, numbers),
      }),
    onSuccess: async (r) => {
      await client.invalidateQueries({ queryKey: KEY });
      if (r.name !== a.name) moved(r.name);
    },
  });
  useEffect(() => {
    if (!dirty || !options.data) return;
    const wait = setTimeout(() => save.mutate({ draft, name: a.name }), 600);
    return () => clearTimeout(wait);
  }, [draft]);
  const rename = () => {
    const to = name.trim();
    if (to && to !== a.name) save.mutate({ draft, name: to });
  };
  const remove = useMutation({
    mutationFn: () =>
      call<{ name: string }>(
        `/evals/ablations/${encodeURIComponent(a.name)}`,
        undefined,
        "DELETE",
      ),
    onSuccess: async () => {
      setDeleting(false);
      moved(null);
      await client.invalidateQueries({ queryKey: KEY });
    },
  });
  const change = (i: number, next: Change | null) =>
    setDraft({
      ...draft,
      changes: next
        ? draft.changes.map((c, j) => (j === i ? next : c))
        : draft.changes.filter((_, j) => j !== i),
    });
  return (
    <div className="flex max-w-3xl flex-col gap-6 text-[13px]">
      <header className="flex items-start gap-3">
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            onBlur={rename}
            onKeyDown={(e) => e.key === "Enter" && rename()}
            aria-label="Name"
            title={
              a.runs.length
                ? "Renaming: its runs keep the old name"
                : "Click to rename"
            }
            className="-mx-1 rounded border border-transparent bg-transparent px-1 py-0.5 text-[15px] font-semibold text-foreground hover:border-input focus:border-input focus:outline-none"
          />
          <input
            value={draft.description}
            onChange={(e) =>
              setDraft({ ...draft, description: e.target.value })
            }
            placeholder="What it leaves out, in a line"
            aria-label="Description"
            className="-mx-1 rounded border border-transparent bg-transparent px-1 py-0.5 text-[13px] text-foreground placeholder:text-muted-foreground hover:border-input focus:border-input focus:outline-none"
          />
          <span className="text-[12px] text-muted-foreground">
            <code>--ablations {a.name}</code> · file{" "}
            <span className="font-mono">{a.hash}</span>
          </span>
        </div>
        {save.isPending && (
          <span className="shrink-0 pt-1.5 text-[12px] text-muted-foreground">
            Saving…
          </span>
        )}
        {save.isError && (
          <Button
            variant="ghost"
            onClick={() => {
              save.reset();
              setDraft(saved);
              setName(a.name);
            }}
          >
            Undo
          </Button>
        )}
        <button
          onClick={() => setDeleting(true)}
          title="Delete"
          aria-label="Delete"
          className={cn(ICON, "text-muted-foreground")}
        >
          <Trash2 size={16} />
        </button>
      </header>
      {save.error && (
        <p className="m-0 -mt-4 text-[12px] text-destructive">
          {save.error.message}
        </p>
      )}
      <Dialog open={deleting} onOpenChange={setDeleting}>
        {deleting && (
          <DialogContent
            title={`Delete ${a.name}?`}
            className="w-[min(420px,calc(100vw-32px))]"
          >
            <div className="flex flex-col gap-3 p-4 text-[13px]">
              <p className="m-0">
                Its file is deleted.
                {a.runs.length > 0 &&
                  " The runs that used it keep their own copy."}
              </p>
              {remove.error && (
                <p className="m-0 text-[12px] text-destructive">
                  {remove.error.message}
                </p>
              )}
              <div className="flex justify-end gap-1.5">
                <Button variant="ghost" onClick={() => setDeleting(false)}>
                  Cancel
                </Button>
                <Button
                  variant="danger"
                  onClick={() => remove.mutate()}
                  disabled={remove.isPending}
                >
                  Delete
                </Button>
              </div>
            </div>
          </DialogContent>
        )}
      </Dialog>

      <section className="flex flex-col gap-2">
        <Heading>
          Changes to{" "}
          <select
            value={draft.playbook}
            onChange={(e) =>
              setDraft({ ...draft, playbook: e.target.value })
            }
            aria-label="The playbook it starts from"
            className={cn(
              SELECT,
              "ml-1 text-[12px] normal-case tracking-normal",
            )}
          >
            {(options.data?.playbooks ?? [draft.playbook]).map((p) => (
              <option key={p}>{p}</option>
            ))}
          </select>
        </Heading>
        <ul className="m-0 flex list-none flex-col p-0">
          {draft.changes.length === 0 && (
            <li className="px-2 py-1.5 text-muted-foreground">
              None: {draft.playbook} as it is, the baseline.
            </li>
          )}
          {draft.changes.map((c, i) => (
            <ChangeRow
              key={i}
              change={c}
              options={options.data}
              set={(next) => change(i, next)}
            />
          ))}
        </ul>
        {options.data && (
          <AddChange
            options={options.data}
            have={draft.changes}
            apply={(changes) => setDraft({ ...draft, changes })}
          />
        )}
      </section>

      <section className="flex flex-col gap-2">
        <Heading>What the agent loads, against plain {a.playbook}</Heading>
        {dirty ? (
          <p className="m-0 text-muted-foreground">
            {save.isError ? "Not saved: see above." : "Saving…"}
          </p>
        ) : a.problem ? (
          <p className="m-0 text-destructive">{a.problem}</p>
        ) : a.differences.length === 0 ? (
          <p className="m-0 text-muted-foreground">The same as {a.playbook}.</p>
        ) : (
          <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
            {a.differences.map((d) => (
              <DifferenceRow key={d.field} d={d} />
            ))}
          </ul>
        )}
      </section>

      <section className="flex flex-col gap-2">
        <div className="flex items-center">
          <Heading>The file</Heading>
          <Button
            variant="ghost"
            className="ml-auto px-2 py-0.5 text-[12px]"
            onClick={() => setFlat(true)}
          >
            Full playbook
          </Button>
        </div>
        <pre
          className="m-0 whitespace-pre-wrap break-words rounded border border-border bg-accent/40 px-3 py-2 font-mono text-[12px] leading-5 text-muted-foreground"
          title={a.path}
        >
          {text}
        </pre>
      </section>

      <Dialog open={flat} onOpenChange={setFlat}>
        {flat && (
          <DialogContent
            title={`${a.name}: the playbook as the agent loads it`}
            className="w-[min(900px,calc(100vw-32px))]"
          >
            <pre className="m-0 min-h-0 overflow-auto whitespace-pre-wrap p-4 font-mono text-[12px] leading-5">
              {a.flat}
            </pre>
          </DialogContent>
        )}
      </Dialog>
    </div>
  );
}

const ROW = "group flex items-center gap-3 rounded px-2 py-1.5 hover:bg-accent";

function ChangeRow({
  change: c,
  options,
  set,
}: {
  change: Change;
  options?: Options;
  set: (next: Change | null) => void;
}) {
  const choices =
    c.kind === "set" && (c.name === "mode" || c.name === "knowledge")
      ? options?.session[c.name]
      : null;
  return (
    <li className={ROW}>
      <span className="w-36 shrink-0 whitespace-nowrap text-muted-foreground">
        {c.kind === "set" ? "Sets session" : "Leaves out"}
      </span>
      {c.kind === "entry" ? (
        <span className="min-w-0 truncate" title={c.name}>
          {c.name}
          <span className="text-muted-foreground">
            {" "}
            from {(PART_NAMES[c.field] ?? c.field).toLowerCase()}
          </span>
        </span>
      ) : (
        <span>
          {c.kind === "field" ? (
            <>
              {PART_NAMES[c.name] ?? c.name}
              <span className="text-muted-foreground">, all of it</span>
            </>
          ) : (
            c.name
          )}
        </span>
      )}
      {c.kind === "set" &&
        (choices ? (
          <select
            value={c.value}
            onChange={(e) => set({ ...c, value: e.target.value })}
            aria-label={c.name}
            className={cn(SELECT, "text-[12px]")}
          >
            {choices.map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        ) : (
          <input
            value={c.value}
            onChange={(e) => set({ ...c, value: e.target.value })}
            inputMode="numeric"
            aria-label={c.name}
            placeholder="number"
            className="w-28 rounded border border-input bg-background px-2 py-0.5 text-[12px] text-foreground"
          />
        ))}
      <button
        onClick={() => set(null)}
        title="Drop this change"
        aria-label="Drop this change"
        className="ml-auto flex cursor-pointer rounded border-0 bg-transparent p-0.5 text-muted-foreground opacity-0 group-hover:opacity-100 hover:text-foreground"
      >
        <X size={14} />
      </button>
    </li>
  );
}

/** "Add a change": a window of three columns. The playbook's parts (its
 * subagents one of them); the part picked, its entries, each left out (or
 * kept again) with a click, or all of it at once; the session settings, each
 * set by its control. Done puts the result on the page, unsaved. */
function AddChange({
  options,
  have,
  apply,
}: {
  options: Options;
  have: Change[];
  apply: (changes: Change[]) => void;
}) {
  const [open, setOpen] = useState(false);
  const [next, setNext] = useState<Change[]>(have);
  const [picked, setPicked] = useState(options.fields[0] ?? "");
  const wholeOut = (field: string) =>
    next.some((c) => c.kind === "field" && c.name === field);
  const entryOut = (field: string, name: string) =>
    next.some(
      (c) => c.kind === "entry" && c.field === field && c.name === name,
    );
  const toggleWhole = (field: string) =>
    setNext(
      wholeOut(field)
        ? next.filter((c) => !(c.kind === "field" && c.name === field))
        : [
            // the whole part replaces its single entries
            ...next.filter((c) => !(c.kind === "entry" && c.field === field)),
            { kind: "field", name: field },
          ],
    );
  const toggleEntry = (field: string, name: string) =>
    setNext(
      entryOut(field, name)
        ? next.filter(
            (c) =>
              !(c.kind === "entry" && c.field === field && c.name === name),
          )
        : [...next, { kind: "entry", field, name }],
    );
  const value = (name: string) => {
    const found = next.find((c) => c.kind === "set" && c.name === name);
    return found?.kind === "set" ? found.value : "";
  };
  const setValue = (name: string, v: string) =>
    setNext([
      ...next.filter((c) => !(c.kind === "set" && c.name === name)),
      ...(v === "" ? [] : [{ kind: "set" as const, name, value: v }]),
    ]);
  const settings = ["mode", "knowledge", ...options.session.numbers];
  return (
    <>
      <Button
        variant="ghost"
        className="self-start"
        onClick={() => {
          setNext(have);
          setOpen(true);
        }}
      >
        <Plus size={14} /> Add a change
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        {open && (
          <DialogContent
            title="Changes to the playbook"
            className="w-[min(1100px,calc(100vw-32px))]"
          >
            <div className="grid min-h-0 flex-1 grid-cols-3 divide-x divide-border overflow-hidden text-[13px]">
              <Column title="Parts" hint="Pick a part to see what it holds">
                {options.fields.map((f) => {
                  const entries = options.holds[f] ?? [];
                  const some = entries.filter((e) => entryOut(f, e)).length;
                  return (
                    <button
                      key={f}
                      onClick={() => setPicked(f)}
                      className={cn(
                        "flex cursor-pointer items-center gap-2 rounded border-0 px-2 py-1.5 text-left text-foreground",
                        f === picked
                          ? "bg-accent"
                          : "bg-transparent hover:bg-accent",
                      )}
                    >
                      <span className="min-w-0 flex-1 truncate">
                        {PART_NAMES[f] ?? f}
                      </span>
                      <span
                        className="shrink-0 text-[11px] tabular-nums text-muted-foreground"
                        title="kept of all it holds"
                      >
                        {wholeOut(f) ? 0 : entries.length - some}/
                        {entries.length}
                      </span>
                    </button>
                  );
                })}
              </Column>
              <Column
                title={PART_NAMES[picked] ?? picked}
                hint="Click an entry to leave it out; again to keep it"
              >
                {picked && (
                  <Entries
                    entries={options.holds[picked] ?? []}
                    about={picked === "agents" ? options.about : undefined}
                    whole={wholeOut(picked)}
                    out={(name) => entryOut(picked, name)}
                    toggleWhole={() => toggleWhole(picked)}
                    toggle={(name) => toggleEntry(picked, name)}
                  />
                )}
              </Column>
              <Column
                title="Session settings"
                hint="Empty keeps the playbook's own"
              >
                {settings.map((name) => {
                  const choices =
                    name === "mode" || name === "knowledge"
                      ? options.session[name]
                      : null;
                  return (
                    <label
                      key={name}
                      className={cn(
                        "flex items-center gap-2 rounded px-2 py-1",
                        value(name) && "bg-accent",
                      )}
                    >
                      <span className="min-w-0 flex-1 truncate">{name}</span>
                      {choices ? (
                        <select
                          value={value(name)}
                          onChange={(e) => setValue(name, e.target.value)}
                          className={cn(SELECT, "w-32 text-[12px]")}
                        >
                          <option value="">
                            {String(options.now[name] ?? "default")}
                          </option>
                          {choices.map((v) => (
                            <option key={v}>{v}</option>
                          ))}
                        </select>
                      ) : (
                        <input
                          value={value(name)}
                          onChange={(e) => setValue(name, e.target.value)}
                          inputMode="numeric"
                          placeholder={String(options.now[name] ?? "default")}
                          title="Empty keeps the playbook's own"
                          className="w-32 rounded border border-input bg-background px-2 py-0.5 text-[12px] text-foreground placeholder:text-muted-foreground"
                        />
                      )}
                    </label>
                  );
                })}
              </Column>
            </div>
            <div className="flex items-center gap-1.5 border-t border-border px-4 py-3">
              <span className="text-[12px] text-muted-foreground">
                {next.length} {next.length === 1 ? "change" : "changes"}
              </span>
              <Button
                variant="ghost"
                className="ml-auto"
                onClick={() => setOpen(false)}
              >
                Cancel
              </Button>
              <Button
                variant="primary"
                onClick={() => {
                  apply(next);
                  setOpen(false);
                }}
              >
                Done
              </Button>
            </div>
          </DialogContent>
        )}
      </Dialog>
    </>
  );
}

function Column({
  title,
  hint,
  children,
}: {
  title: string;
  hint: string;
  children: ReactNode;
}) {
  return (
    <section className="flex min-h-0 flex-col gap-1 overflow-y-auto p-3">
      <Heading>{title}</Heading>
      <p className="m-0 pb-1 text-[11px] text-muted-foreground">{hint}</p>
      {children}
    </section>
  );
}

/** A part's entries, each left out or kept with a click, under a switch
 * for all of it. Subagents show their descriptions. */
function Entries({
  entries,
  about,
  whole,
  out,
  toggleWhole,
  toggle,
}: {
  entries: string[];
  about?: Record<string, string>;
  whole: boolean;
  out: (name: string) => boolean;
  toggleWhole: () => void;
  toggle: (name: string) => void;
}) {
  return (
    <>
      <Button
        variant={whole ? "default" : "ghost"}
        className="mb-1 self-start"
        onClick={toggleWhole}
      >
        {whole ? "Keep all of it" : "Leave all of it out"}
      </Button>
      {entries.map((name) => {
        const isOut = whole || out(name);
        return (
          <button
            key={name}
            disabled={whole}
            onClick={() => toggle(name)}
            aria-pressed={isOut}
            title={
              isOut ? "Left out: click to keep it" : "Click to leave it out"
            }
            className={cn(
              "flex cursor-pointer flex-col gap-0.5 rounded border-0 px-2 py-1.5 text-left disabled:cursor-default",
              isOut ? "bg-accent" : "bg-transparent hover:bg-accent",
            )}
          >
            <span className="flex items-center gap-2">
              <span
                className={cn(
                  "min-w-0 flex-1",
                  isOut ? "text-muted-foreground" : "text-foreground",
                )}
              >
                {name}
              </span>
              {isOut && (
                <span className="shrink-0 text-[11px] text-muted-foreground">
                  left out
                </span>
              )}
            </span>
            {about?.[name] && (
              <span className="line-clamp-2 text-[12px] text-muted-foreground">
                {about[name]}
              </span>
            )}
          </button>
        );
      })}
    </>
  );
}

/** One field of the loaded playbook that differs: a list by what went, a
 * value by before and after. */
function DifferenceRow({ d }: { d: Difference }) {
  const lists = Array.isArray(d.before) || Array.isArray(d.after);
  let body: ReactNode;
  if (lists) {
    const before = ((d.before as unknown[]) ?? []).map(named);
    const after = ((d.after as unknown[]) ?? []).map(named);
    const gone = before.filter((n) => !after.includes(n));
    const came = after.filter((n) => !before.includes(n));
    body = (
      <span className="flex flex-wrap gap-1">
        {gone.map((n) => (
          <span
            key={`-${n}`}
            className="rounded bg-accent px-1.5 text-[12px]"
            title="Left out"
          >
            − {n}
          </span>
        ))}
        {came.map((n) => (
          <span key={`+${n}`} className="rounded bg-accent px-1.5 text-[12px]">
            + {n}
          </span>
        ))}
        {!gone.length && !came.length && (
          <span className="text-muted-foreground">entries changed</span>
        )}
      </span>
    );
  } else {
    body = (
      <span>
        <span className="text-muted-foreground">
          {String(d.before ?? "unset")}
        </span>
        {" → "}
        {String(d.after ?? "unset")}
      </span>
    );
  }
  return (
    <li className="flex items-baseline gap-3 px-2">
      <span className="w-40 shrink-0 text-muted-foreground">
        {PART_NAMES[d.field] ?? d.field}
      </span>
      {body}
    </li>
  );
}

/** The column on the right: the runs that used this ablation. */
function Runs({ ablation: a }: { ablation: Ablation }) {
  return (
    <Section title="Runs that used it">
      {a.runs.length === 0 && (
        <p className="m-0 text-muted-foreground">
          None yet: <code>evals matrix --ablations {a.name}</code>
        </p>
      )}
      {a.runs.map((r) => (
        <div key={`${r.id}-${r.model}`} className="flex flex-col">
          <span className="flex items-baseline gap-2">
            <span className="min-w-0 flex-1 truncate" title={r.label}>
              {r.label}
            </span>
            <span className="tabular-nums">
              {percent(r.runs ? r.hits / r.runs : null)}
            </span>
          </span>
          <span className="text-[11px] text-muted-foreground">
            {day(r.started)} · {r.model} · {r.hits}/{r.runs} · $
            {r.spent_usd.toFixed(2)}
          </span>
          {r.file_changed && (
            <span className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
              <Dot
                colour={WARN_COLOR}
                title="ran on an older version of the file"
              />
              older version of the file
            </span>
          )}
        </div>
      ))}
    </Section>
  );
}
