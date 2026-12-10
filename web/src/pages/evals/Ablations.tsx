import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ListFilter, Plus, X } from "lucide-react";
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
  agents: string[];
  session: { mode: string[]; knowledge: string[]; numbers: string[] };
}

type Change =
  | { kind: "field"; name: string }
  | { kind: "agent"; name: string }
  | { kind: "set"; name: string; value: string };

interface Draft {
  description: string;
  playbook: string;
  changes: Change[];
}

type FileData = Record<string, unknown>;

const KEY = ["evals-ablations"];

const ICON =
  "flex shrink-0 cursor-pointer items-center rounded border-0 bg-transparent p-1.5 hover:bg-accent hover:text-foreground";

function draftOf(data: FileData): Draft {
  const set = (data.set ?? {}) as { session?: Record<string, unknown> };
  return {
    description: String(data.description ?? ""),
    playbook: String(data.playbook ?? "autolamella"),
    changes: [
      ...((data.remove as string[]) ?? []).map(
        (name): Change => ({ kind: "field", name }),
      ),
      ...((data.remove_agents as string[]) ?? []).map(
        (name): Change => ({ kind: "agent", name }),
      ),
      ...Object.entries(set.session ?? {}).map(
        ([name, v]): Change => ({ kind: "set", name, value: String(v) }),
      ),
    ],
  };
}

/** The draft as the file's fields, the way the server saves it. */
function dataOf(d: Draft, numbers: string[]): FileData {
  const of = (kind: Change["kind"]) =>
    d.changes.filter((c) => c.kind === kind).map((c) => c.name);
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
    ...(of("field").length && { remove: of("field") }),
    ...(Object.keys(session).length && { set: { session } }),
    ...(of("agent").length && { remove_agents: of("agent") }),
  };
}

/** A list entry by its name: a skill entry by its skill. */
const named = (v: unknown) =>
  typeof v === "object" && v && "skill" in v
    ? String((v as { skill: string }).skill)
    : String(v);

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
      {shown && <Page key={`${shown.path}-${shown.hash}`} ablation={shown} />}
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
                className="rounded border border-input bg-background px-2 py-1 font-mono text-[13px] text-foreground placeholder:text-muted-foreground"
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
function Page({ ablation: a }: { ablation: Ablation }) {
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
            <Editor ablation={a} text={file.data.text} data={file.data.data} />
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
}: {
  ablation: Ablation;
  text: string;
  data: FileData;
}) {
  const client = useQueryClient();
  const saved = draftOf(data);
  const [draft, setDraft] = useState(saved);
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
  const save = useMutation({
    mutationFn: () =>
      call<{ name: string }>("/evals/ablations/save", {
        name: a.name,
        was: a.name,
        data: dataOf(draft, numbers),
      }),
    onSuccess: () => client.invalidateQueries({ queryKey: KEY }),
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
          <h2 className="m-0 text-[15px] font-semibold">{a.name}</h2>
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
        {dirty && (
          <div className="flex shrink-0 items-center gap-1.5">
            <Button
              variant="ghost"
              onClick={() => setDraft(saved)}
              disabled={save.isPending}
            >
              Discard
            </Button>
            <Button
              variant="primary"
              onClick={() => save.mutate()}
              disabled={save.isPending}
              title="Saving changes the file's hash: later runs are a new setup"
            >
              {save.isPending ? "Saving…" : "Save"}
            </Button>
          </div>
        )}
      </header>
      {save.error && (
        <p className="m-0 -mt-4 text-[12px] text-destructive">
          {save.error.message}
        </p>
      )}

      <section className="flex flex-col gap-2">
        <Heading>
          Changes to{" "}
          <select
            value={draft.playbook}
            onChange={(e) =>
              setDraft({ ...draft, playbook: e.target.value, changes: [] })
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
              have={draft.changes}
              set={(next) => change(i, next)}
            />
          ))}
        </ul>
        {options.data && (
          <AddChange
            options={options.data}
            have={draft.changes}
            add={(c) => setDraft({ ...draft, changes: [...draft.changes, c] })}
          />
        )}
      </section>

      <section className="flex flex-col gap-2">
        <Heading>What the agent gets</Heading>
        {dirty ? (
          <p className="m-0 text-muted-foreground">
            Save to see the playbook it builds.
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
  have,
  set,
}: {
  change: Change;
  options?: Options;
  have: Change[];
  set: (next: Change | null) => void;
}) {
  const names = options
    ? [c.name, ...free(options, have, c.kind)].filter(
        (n, i, all) => all.indexOf(n) === i,
      )
    : [c.name];
  const choices =
    c.kind === "set" && (c.name === "mode" || c.name === "knowledge")
      ? options?.session[c.name]
      : null;
  return (
    <li className={ROW}>
      <span className="w-36 shrink-0 whitespace-nowrap text-muted-foreground">
        {c.kind === "field"
          ? "Leaves out"
          : c.kind === "agent"
            ? "Leaves out subagent"
            : "Sets"}
      </span>
      <select
        value={c.name}
        onChange={(e) =>
          set(
            c.kind === "set"
              ? { ...c, name: e.target.value, value: start(e.target.value) }
              : { ...c, name: e.target.value },
          )
        }
        aria-label="What it changes"
        className={cn(SELECT, "font-mono text-[12px]")}
      >
        {names.map((n) => (
          <option key={n}>{n}</option>
        ))}
      </select>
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

/** What a change of *kind* could still name: the playbook's parts,
 * subagents or session settings not changed yet. */
function free(options: Options, have: Change[], kind: Change["kind"]) {
  const all =
    kind === "field"
      ? options.fields
      : kind === "agent"
        ? options.agents
        : ["mode", "knowledge", ...options.session.numbers];
  return all.filter((n) => !have.some((c) => c.kind === kind && c.name === n));
}

/** A new session setting's first value. */
const start = (name: string) =>
  name === "mode" ? "code" : name === "knowledge" ? "off" : "";

const KINDS: [Change["kind"], string, string][] = [
  ["field", "Leave out a part", "skills, tools, rules, reminders…"],
  ["agent", "Leave out a subagent", "the Verifier, the site finder…"],
  ["set", "Change a session setting", "mode, knowledge, limits"],
];

/** "Add a change": pick the kind; the new row then picks what it names. */
function AddChange({
  options,
  have,
  add,
}: {
  options: Options;
  have: Change[];
  add: (c: Change) => void;
}) {
  return (
    <Popup
      label="Add a change"
      side="below"
      trigger={(_, toggle) => (
        <Button variant="ghost" className="self-start" onClick={toggle}>
          <Plus size={14} /> Add a change
        </Button>
      )}
      className="w-64"
    >
      {(close) => (
        <div role="menu" className="flex flex-col p-1">
          {KINDS.map(([kind, title, hint]) => {
            const first = free(options, have, kind)[0];
            return (
              <button
                key={kind}
                role="menuitem"
                disabled={!first}
                onClick={() => {
                  add(
                    kind === "set"
                      ? { kind, name: first, value: start(first) }
                      : { kind, name: first },
                  );
                  close();
                }}
                className="flex cursor-pointer flex-col rounded border-0 bg-transparent px-2 py-1.5 text-left text-foreground hover:bg-accent disabled:cursor-default disabled:opacity-40"
              >
                <span className="text-[13px]">{title}</span>
                <span className="text-[11px] text-muted-foreground">
                  {hint}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </Popup>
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
            className="rounded bg-accent px-1.5 font-mono text-[12px] text-muted-foreground line-through"
          >
            {n}
          </span>
        ))}
        {came.map((n) => (
          <span
            key={`+${n}`}
            className="rounded bg-accent px-1.5 font-mono text-[12px]"
          >
            + {n}
          </span>
        ))}
        {!gone.length && !came.length && (
          <span className="text-muted-foreground">
            subagents inside its entries changed
          </span>
        )}
      </span>
    );
  } else {
    body = (
      <span className="font-mono text-[12px]">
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
      <span className="w-32 shrink-0 font-mono text-[12px] text-muted-foreground">
        {d.field}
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
