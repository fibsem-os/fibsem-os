import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, Pencil, Plus } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorLine, Reading } from "@/components/ui/status";
import { day } from "@/lib/format";
import { WARN_COLOR } from "@/lib/tokens";
import { cn } from "@/lib/utils";
import { Side } from "./Side";
import { Dot, SELECT, call, fraction, percent } from "./ui";

// Ablations: a playbook with one part left out, to measure what that part is
// worth. Each is a NAME.ablation.yaml in a listed folder (the one named
// `ablations`), chosen with `evals matrix --ablations NAME,...`. The tab lists
// them, shows each file, what it changes in the playbook the agent loads and
// the runs that used it, and edits the file. A saved edit changes the file's
// hash, so later runs are another setup.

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
  commit: string | null;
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
  change: string[];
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

interface Draft {
  name: string;
  description: string;
  playbook: string;
  remove: string[];
  session: Record<string, string>;
  remove_agents: string[];
}

const KEY = ["evals-ablations"];

/** The file's text, as `ablations.text_of` writes it. */
function fileText(d: Draft): string {
  const lines: string[] = [];
  if (d.description) lines.push(`description: ${d.description}`);
  lines.push(`playbook: ${d.playbook}`);
  if (d.remove.length) lines.push(`remove: [${d.remove.join(", ")}]`);
  const session = Object.entries(d.session).filter(([, v]) => v !== "");
  if (session.length) {
    lines.push("set:", "  session:");
    for (const [k, v] of session)
      lines.push(`    ${k}: ${k === "knowledge" ? `'${v}'` : v}`);
  }
  if (d.remove_agents.length)
    lines.push(`remove_agents: [${d.remove_agents.join(", ")}]`);
  return lines.join("\n") + "\n";
}

function draftOf(a: Ablation | null, file?: Record<string, unknown>): Draft {
  const set = (file?.set ?? {}) as { session?: Record<string, unknown> };
  return {
    name: a?.name ?? "",
    description: a?.description ?? "",
    playbook: a?.playbook ?? "autolamella",
    remove: (file?.remove as string[]) ?? [],
    session: Object.fromEntries(
      Object.entries(set.session ?? {}).map(([k, v]) => [k, String(v)]),
    ),
    remove_agents: (file?.remove_agents as string[]) ?? [],
  };
}

/** A value from the loaded playbook, short: a list by its names. */
function short(value: unknown): string {
  if (value == null) return "–";
  if (Array.isArray(value))
    return value.length
      ? value
          .map((v) =>
            typeof v === "object" && v && "skill" in v
              ? String((v as { skill: string }).skill)
              : String(v),
          )
          .join(", ")
      : "none";
  return String(value);
}

export function AblationsView() {
  const list = useQuery({
    queryKey: KEY,
    queryFn: () =>
      call<{ ablations: Ablation[]; folders: string[] }>("/evals/ablations"),
  });
  const [picked, setPicked] = useState<string | null>(null);
  const [editing, setEditing] = useState<"edit" | "new" | null>(null);
  const all = list.data?.ablations ?? [];
  useEffect(() => {
    if (!picked && all.length) setPicked(all[0].name);
  }, [picked, all]);
  if (list.isError) return <ErrorLine error={list.error} className="p-4" />;
  if (!list.data) return <Reading className="p-4" />;
  const shown = all.find((a) => a.name === picked) ?? null;
  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      <Side className="flex flex-col gap-3 text-[13px]">
        <nav className="flex flex-col gap-0.5">
          {all.map((a) => (
            <button
              key={a.path}
              onClick={() => {
                setPicked(a.name);
                setEditing(null);
              }}
              title={a.path}
              className={cn(
                "flex cursor-pointer items-center gap-2 rounded border-0 px-2 py-1.5 text-left text-foreground",
                a.name === picked && editing !== "new"
                  ? "bg-accent"
                  : "bg-transparent hover:bg-accent",
              )}
            >
              <span className="min-w-0 flex-1 truncate">{a.name}</span>
              {a.problem && <Dot colour={WARN_COLOR} title={a.problem} />}
              <span className="text-[11px] text-muted-foreground">
                {a.runs.length ? `${a.runs.length} runs` : ""}
              </span>
            </button>
          ))}
        </nav>
        <div className="border-t border-border pt-3">
          <Button variant="ghost" onClick={() => setEditing("new")}>
            <Plus size={14} /> New ablation
          </Button>
        </div>
      </Side>
      <div className="min-w-0 flex-1 overflow-y-auto p-4">
        {editing === "new" && (
          <Editor
            start={draftOf(null)}
            was=""
            done={(name) => {
              setEditing(null);
              if (name) setPicked(name);
            }}
          />
        )}
        {editing !== "new" && shown && (
          <Detail
            ablation={shown}
            editing={editing === "edit"}
            edit={() => setEditing("edit")}
            done={(name) => {
              setEditing(null);
              if (name) setPicked(name);
            }}
          />
        )}
      </div>
    </div>
  );
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="flex flex-col gap-1.5">
      <h3 className="m-0 text-[13px] font-semibold">{title}</h3>
      {children}
    </section>
  );
}

function Detail({
  ablation: a,
  editing,
  edit,
  done,
}: {
  ablation: Ablation;
  editing: boolean;
  edit: () => void;
  done: (name: string | null) => void;
}) {
  const [flatOpen, setFlatOpen] = useState(false);
  const file = useQuery({
    queryKey: ["evals-ablation-file", a.path, a.hash],
    queryFn: () => call<{ text: string; data: Record<string, unknown> }>(
      `/evals/ablations/${encodeURIComponent(a.name)}/file`,
    ),
  });
  if (editing && file.data)
    return (
      <Editor start={draftOf(a, file.data.data)} was={a.name} done={done} />
    );
  return (
    <div className="flex max-w-4xl flex-col gap-5">
      <header className="flex items-start gap-3">
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <h2 className="m-0 text-[15px] font-semibold">{a.name}</h2>
          {a.description && (
            <span className="text-[13px]">{a.description}</span>
          )}
          <span className="text-[12px] text-muted-foreground">
            on {a.playbook} · <code>--ablations {a.name}</code> · file{" "}
            <span className="font-mono">{a.hash}</span>
          </span>
        </div>
        <Button variant="ghost" onClick={edit}>
          <Pencil size={14} /> Edit
        </Button>
      </header>
      {a.problem && (
        <p className="m-0 flex items-center gap-2 text-[13px]">
          <Dot colour={WARN_COLOR} title="Can't be built" />
          {a.problem}
        </p>
      )}
      <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-5">
        <Section title="The file">
          <pre className="m-0 whitespace-pre-wrap break-words rounded border border-border bg-accent/40 p-3 font-mono text-[12px] leading-5">
            {file.data?.text ?? ""}
          </pre>
          <span className="text-[11px] text-muted-foreground">{a.path}</span>
        </Section>
        <Section title={`What it changes in ${a.playbook}`}>
          <ul className="m-0 flex list-none flex-col gap-0.5 p-0 text-[13px]">
            {a.change.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
          {a.differences.length > 0 && (
            <table className="mt-1 border-collapse text-[12px]">
              <thead>
                <tr className="text-left text-muted-foreground">
                  <th className="py-1 pr-3 font-normal">As the agent loads it</th>
                  <th className="py-1 pr-3 font-normal">{a.playbook}</th>
                  <th className="py-1 font-normal">This ablation</th>
                </tr>
              </thead>
              <tbody>
                {a.differences.map((d) => (
                  <tr key={d.field} className="border-t border-border align-top">
                    <td className="py-1 pr-3 font-mono">{d.field}</td>
                    <td className="py-1 pr-3 text-muted-foreground">
                      {short(d.before)}
                    </td>
                    <td className="py-1">{short(d.after)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Section>
      </div>
      <Section title="Runs that used it">
        {a.runs.length === 0 ? (
          <p className="m-0 text-[13px] text-muted-foreground">
            Not run yet: <code>evals matrix CASES --ablations {a.name}</code>
          </p>
        ) : (
          <table className="border-collapse text-[13px]">
            <thead>
              <tr className="text-left text-[12px] text-muted-foreground">
                <th className="py-1 pr-3 font-normal">Date</th>
                <th className="py-1 pr-3 font-normal">Run</th>
                <th className="py-1 pr-3 font-normal">Model</th>
                <th className="py-1 pr-3 font-normal">Commit</th>
                <th className="py-1 pr-3 text-right font-normal">Pass</th>
                <th className="py-1 pr-3 text-right font-normal">Cost</th>
                <th className="py-1 font-normal" />
              </tr>
            </thead>
            <tbody>
              {a.runs.map((r) => (
                <tr key={`${r.id}-${r.model}`} className="border-t border-border">
                  <td className="py-1.5 pr-3 tabular-nums">{day(r.started)}</td>
                  <td className="py-1.5 pr-3">{r.label}</td>
                  <td className="py-1.5 pr-3">{r.model}</td>
                  <td className="py-1.5 pr-3 font-mono text-[12px]">
                    {r.commit ?? "–"}
                  </td>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    {percent(r.runs ? r.hits / r.runs : null)}
                    <span className="ml-1 text-[11px] text-muted-foreground">
                      {fraction(r.hits, r.runs)}
                    </span>
                  </td>
                  <td className="py-1.5 pr-3 text-right tabular-nums">
                    ${r.spent_usd.toFixed(2)}
                  </td>
                  <td className="py-1.5 text-[11px] text-[var(--fibsem-warn-color)]">
                    {r.file_changed && "file changed since"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Section>
      <section className="flex flex-col gap-1.5">
        <button
          onClick={() => setFlatOpen(!flatOpen)}
          className="flex w-fit cursor-pointer items-center gap-1 border-0 bg-transparent p-0 text-[13px] font-semibold text-foreground"
        >
          {flatOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          The playbook as the agent loads it
        </button>
        {flatOpen && (
          <pre className="m-0 max-h-[480px] overflow-auto rounded border border-border bg-accent/40 p-3 font-mono text-[12px] leading-5">
            {a.flat}
          </pre>
        )}
      </section>
    </div>
  );
}

function Check({
  on,
  label,
  hint,
  set,
}: {
  on: boolean;
  label: string;
  hint?: string;
  set: (on: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-2 text-[13px]">
      <input type="checkbox" checked={on} onChange={(e) => set(e.target.checked)} />
      <span className="font-mono text-[12px]">{label}</span>
      {hint && <span className="text-[11px] text-muted-foreground">{hint}</span>}
    </label>
  );
}

const toggle = (list: string[], item: string, on: boolean) =>
  on ? [...list, item] : list.filter((x) => x !== item);

function Editor({
  start,
  was,
  done,
}: {
  start: Draft;
  was: string;
  done: (name: string | null) => void;
}) {
  const [d, setD] = useState<Draft>(start);
  const client = useQueryClient();
  const options = useQuery({
    queryKey: ["evals-ablation-options", d.playbook],
    queryFn: () =>
      call<Options>(
        `/evals/ablations/options?playbook=${encodeURIComponent(d.playbook)}`,
      ),
  });
  const save = useMutation({
    mutationFn: () => {
      const session = Object.fromEntries(
        Object.entries(d.session)
          .filter(([, v]) => v !== "")
          .map(([k, v]) => [k, /^\d+(\.\d+)?$/.test(v) ? Number(v) : v]),
      );
      return call<{ name: string }>("/evals/ablations/save", {
        name: d.name,
        was,
        data: {
          description: d.description,
          playbook: d.playbook,
          remove: d.remove,
          set: Object.keys(session).length ? { session } : {},
          remove_agents: d.remove_agents,
        },
      });
    },
    onSuccess: (saved) => {
      client.invalidateQueries({ queryKey: KEY });
      done(saved.name);
    },
  });
  const o = options.data;
  const setSession = (k: string, v: string) =>
    setD({ ...d, session: { ...d.session, [k]: v } });
  return (
    <div className="flex max-w-5xl flex-col gap-4">
      <header className="flex items-center gap-3">
        <h2 className="m-0 text-[15px] font-semibold">
          {was ? `Edit ${was}` : "New ablation"}
        </h2>
        <span className="ml-auto flex gap-2">
          <Button variant="ghost" onClick={() => done(null)}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={save.isPending || !d.name}
            onClick={() => save.mutate()}
          >
            Save
          </Button>
        </span>
      </header>
      <div className="grid grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] gap-6">
        <div className="flex flex-col gap-4 text-[13px]">
          <div className="grid grid-cols-[110px_minmax(0,1fr)] items-center gap-x-3 gap-y-2">
            <span className="text-muted-foreground">Name</span>
            <input
              value={d.name}
              onChange={(e) => setD({ ...d, name: e.target.value })}
              placeholder="e.g. no-skills"
              className="rounded border border-input bg-background px-2 py-1 font-mono text-[13px] text-foreground"
            />
            <span className="text-muted-foreground">Description</span>
            <input
              value={d.description}
              onChange={(e) => setD({ ...d, description: e.target.value })}
              placeholder="What it leaves out, in a line"
              className="rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground"
            />
            <span className="text-muted-foreground">Starts from</span>
            <select
              value={d.playbook}
              onChange={(e) =>
                setD({ ...d, playbook: e.target.value, remove: [], remove_agents: [] })
              }
              className={cn(SELECT, "w-fit")}
            >
              {(o?.playbooks ?? [d.playbook]).map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </div>
          {!o ? (
            <Reading />
          ) : (
            <>
              <Section title="Take out of the playbook">
                <div className="grid grid-cols-3 gap-x-4 gap-y-1">
                  {o.fields.map((f) => (
                    <Check
                      key={f}
                      label={f}
                      on={d.remove.includes(f)}
                      set={(on) => setD({ ...d, remove: toggle(d.remove, f, on) })}
                    />
                  ))}
                </div>
                <span className="text-[11px] text-muted-foreground">
                  From {d.playbook} and what it extends, never fibsem-agent.
                </span>
              </Section>
              <Section title="Take out subagents">
                <div className="grid grid-cols-2 gap-x-4 gap-y-1">
                  {o.agents.map((a) => (
                    <Check
                      key={a}
                      label={a}
                      on={d.remove_agents.includes(a)}
                      set={(on) =>
                        setD({ ...d, remove_agents: toggle(d.remove_agents, a, on) })
                      }
                    />
                  ))}
                </div>
              </Section>
              <Section title="Session settings">
                <div className="grid grid-cols-[150px_minmax(0,160px)] items-center gap-x-3 gap-y-1.5">
                  {(["mode", "knowledge"] as const).map((k) => (
                    <SessionChoice
                      key={k}
                      name={k}
                      choices={o.session[k]}
                      value={d.session[k] ?? ""}
                      set={(v) => setSession(k, v)}
                    />
                  ))}
                  {["context_ceiling", "compact_window", "max_turns"].map((k) => (
                    <SessionNumber
                      key={k}
                      name={k}
                      value={d.session[k] ?? ""}
                      set={(v) => setSession(k, v)}
                    />
                  ))}
                </div>
                <span className="text-[11px] text-muted-foreground">
                  Empty keeps the playbook's own.
                </span>
              </Section>
            </>
          )}
        </div>
        <Section title="The file">
          <pre className="m-0 whitespace-pre-wrap break-words rounded border border-border bg-accent/40 p-3 font-mono text-[12px] leading-5">
            {fileText(d)}
          </pre>
          {was && (
            <p className="m-0 flex items-center gap-2 text-[12px] text-muted-foreground">
              <Dot colour={WARN_COLOR} title="New hash" />
              Saving changes the file's hash: runs after this are a new setup,
              and a matrix already started on it won't carry on.
            </p>
          )}
          {save.error && (
            <p className="m-0 text-[12px] text-destructive">
              {save.error.message}
            </p>
          )}
        </Section>
      </div>
    </div>
  );
}

function SessionChoice({
  name,
  choices,
  value,
  set,
}: {
  name: string;
  choices: string[];
  value: string;
  set: (v: string) => void;
}) {
  return (
    <>
      <span className="font-mono text-[12px]">{name}</span>
      <select value={value} onChange={(e) => set(e.target.value)} className={SELECT}>
        <option value="">as the playbook</option>
        {choices.map((c) => (
          <option key={c} value={c}>
            {c}
          </option>
        ))}
      </select>
    </>
  );
}

function SessionNumber({
  name,
  value,
  set,
}: {
  name: string;
  value: string;
  set: (v: string) => void;
}) {
  return (
    <>
      <span className="font-mono text-[12px]">{name}</span>
      <input
        value={value}
        inputMode="numeric"
        onChange={(e) => set(e.target.value.replace(/[^\d]/g, ""))}
        placeholder="as the playbook"
        className="rounded border border-input bg-background px-2 py-1 text-[13px] text-foreground placeholder:text-muted-foreground"
      />
    </>
  );
}
