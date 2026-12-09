import {
  ChevronDown,
  CircleCheck,
  CircleDashed,
  ListFilter,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Popup } from "@/components/ui/popup";
import { cn } from "@/lib/utils";
import { CaseRow, GOOD, taskName } from "./types";
import { SearchBox } from "../ui";
import { useSets } from "./Sets";

// --- the list ---------------------------------------------------------------

/** A case's status as an icon: ready (checked), draft (dashed), or none. */
export function StatusIcon({ status }: { status: string }) {
  if (status === "ready")
    return (
      <span title="Ready" className="flex shrink-0">
        <CircleCheck size={14} color={GOOD} />
      </span>
    );
  if (status === "draft")
    return (
      <span title="Draft: not checked yet" className="flex shrink-0">
        <CircleDashed size={14} className="text-muted-foreground" />
      </span>
    );
  return <span className="w-[14px] shrink-0" />;
}

export function CaseList({
  rows,
  picked,
  pick,
}: {
  rows: CaseRow[];
  picked: string | null;
  pick: (id: string) => void;
}) {
  const [query, setQuery] = useState("");
  const [only, setOnly] = useState<{
    task: string | null;
    status: string | null;
    set: string | null;
  }>({ task: null, status: null, set: null });
  const sets = useSets().data?.sets ?? [];
  const inSet = (id: string) =>
    only.set === null ||
    !!sets.find((s) => s.name === only.set)?.cases.some((c) => c.id === id);
  const allTasks = [...new Set(rows.map((r) => r.task))];
  const statuses = [...new Set(rows.map((r) => r.status || "none"))];
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  const shown = rows.filter(
    (r) =>
      (only.task === null || r.task === only.task) &&
      (only.status === null || (r.status || "none") === only.status) &&
      inSet(r.id) &&
      words.every((w) =>
        [r.id, r.experiment, r.item, taskName(r.task)]
          .join(" ")
          .toLowerCase()
          .includes(w),
      ),
  );
  const roots = [...new Set(rows.map((r) => r.root))];
  const [folded, setFolded] = useState(savedFolds);
  const fold = (group: string) =>
    setFolded((was) => {
      const next = new Set(was);
      if (!next.delete(group)) next.add(group);
      keepFolds(next);
      return next;
    });
  // the cases in the order the list shows them, folded groups included
  const all = roots.flatMap((root) => {
    const inRoot = shown.filter((r) => r.root === root);
    return [...new Set(inRoot.map((r) => r.task))].flatMap((task) =>
      inRoot.filter((r) => r.task === task),
    );
  });
  // what the arrow keys step through: the groups not folded
  const order = all.filter((r) => !folded.has(groupOf(r))).map((r) => r.ref);
  const go = (ref: string) => {
    pick(ref);
    // after the list draws it (a folded group opens first)
    requestAnimationFrame(() =>
      document
        .querySelector(`[data-case="${CSS.escape(ref)}"]`)
        ?.scrollIntoView({ block: "nearest" }),
    );
  };
  useKey((key) => {
    if (key === "n") {
      // the next case still to review, after this one, round to the start
      const at = all.findIndex((r) => r.ref === picked);
      const after = [...all.slice(at + 1), ...all.slice(0, at + 1)];
      const next = after.find(toReview);
      if (next && next.ref !== picked) {
        if (folded.has(groupOf(next))) fold(groupOf(next));
        go(next.ref);
      }
      return true;
    }
    const by =
      key === "ArrowDown" || key === "j"
        ? 1
        : key === "ArrowUp" || key === "k"
          ? -1
          : 0;
    if (!by || !order.length) return false;
    const at = picked ? order.indexOf(picked) : -1;
    const next = order[Math.max(0, Math.min(order.length - 1, at + by))];
    if (next && next !== picked) go(next);
    return true;
  });
  const filtered =
    only.task !== null || only.status !== null || only.set !== null;
  const option = (on: boolean) =>
    cn(
      "flex cursor-pointer items-center gap-2 rounded border-0 bg-transparent px-2 py-1.5 text-left text-[13px] text-foreground hover:bg-accent",
      on && "bg-accent",
    );
  const group = (
    title: string,
    values: (string | null)[],
    field: "task" | "status" | "set",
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
          className={option(only[field] === v)}
          onClick={() => setOnly({ ...only, [field]: v })}
        >
          {v === null ? "All" : label(v)}
        </button>
      ))}
    </>
  );
  return (
    <nav className="flex flex-col gap-4">
      <div className="flex items-center gap-1">
        <SearchBox
          value={query}
          set={setQuery}
          label="Search cases"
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
                "flex shrink-0 cursor-pointer items-center rounded border-0 bg-transparent p-1.5 hover:bg-accent",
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
            <div role="menu" className="flex flex-col">
              {group("Task", [null, ...allTasks], "task", taskName)}
              <div className="my-1 border-t border-border" />
              {group("Status", [null, ...statuses], "status", (v) => v)}
              {sets.length > 0 && (
                <>
                  <div className="my-1 border-t border-border" />
                  {group(
                    "Set",
                    [null, ...sets.map((s) => s.name)],
                    "set",
                    (v) => v,
                  )}
                </>
              )}
            </div>
          )}
        </Popup>
      </div>
      {!shown.length && (
        <p className="m-0 px-2 text-[12px] text-muted-foreground">
          No cases match.
        </p>
      )}
      {shown.length > 0 && <Counts rows={shown} />}
      {shown.length > 1 && (
        <p className="m-0 px-2 text-[11px] text-muted-foreground">
          ↑ ↓ (or J K) move between cases, N goes to the next one to review, R
          marks one ready.
        </p>
      )}
      {roots.map((root) => {
        const inRoot = shown.filter((r) => r.root === root);
        if (!inRoot.length) return null;
        return (
          <div key={root} className="flex flex-col gap-4">
            {roots.length > 1 && (
              <div
                title={root}
                className="truncate border-b border-border px-2 pb-1 text-[12px] font-medium text-foreground"
              >
                {root.split("/").pop()}
              </div>
            )}
            <TaskGroups
              rows={inRoot}
              picked={picked}
              pick={pick}
              folded={folded}
              fold={fold}
            />
          </div>
        );
      })}
    </nav>
  );
}

function TaskGroups({
  rows,
  picked,
  pick,
  folded,
  fold,
}: {
  rows: CaseRow[];
  picked: string | null;
  pick: (ref: string) => void;
  folded: Set<string>;
  fold: (group: string) => void;
}) {
  const tasks = [...new Set(rows.map((r) => r.task))];
  return (
    <>
      {tasks.map((task) => {
        const group = groupOf(rows.find((r) => r.task === task)!);
        const shut = folded.has(group);
        return (
          <div key={task} className="flex flex-col gap-0.5">
            <button
              onClick={() => fold(group)}
              aria-expanded={!shut}
              title={shut ? "Show these cases" : "Fold these cases away"}
              className="flex cursor-pointer items-center gap-1 rounded border-0 bg-transparent px-2 pb-1 text-left text-[11px] text-muted-foreground hover:text-foreground"
            >
              <ChevronDown
                size={12}
                className={cn(
                  "shrink-0 transition-transform",
                  shut && "-rotate-90",
                )}
              />
              <span className="font-semibold tracking-wide uppercase">
                {taskName(task)}
              </span>
              <span
                className="ml-auto tabular-nums"
                title="ready of the cases shown"
              >
                {ready(rows.filter((r) => r.task === task))}/
                {rows.filter((r) => r.task === task).length} ready
              </span>
            </button>
            {!shut &&
              rows
                .filter((r) => r.task === task)
                .map((r) => (
                  <button
                    key={r.ref}
                    data-case={r.ref}
                    onClick={() => pick(r.ref)}
                    title={`${r.id}\n${r.root}`}
                    className={cn(
                      "flex cursor-pointer items-center gap-2 rounded border-0 px-2 py-1.5 text-left text-[13px] text-foreground",
                      r.ref === picked
                        ? "bg-accent"
                        : "bg-transparent hover:bg-accent",
                    )}
                  >
                    <StatusIcon status={r.status} />
                    <span className="truncate">{r.id}</span>
                    {r.key_status === "parked" && (
                      <span className="text-[11px] text-muted-foreground">
                        parked
                      </span>
                    )}
                    {r.problems > 0 && (
                      <span className="ml-auto text-[11px] text-destructive">
                        {r.problems}
                      </span>
                    )}
                  </button>
                ))}
          </div>
        );
      })}
    </>
  );
}

// --- shared pieces ----------------------------------------------------------

/** A case someone still has to look at: a draft, a key left to do, or a
 * check problem. */
const toReview = (r: CaseRow) =>
  r.key_status !== "parked" &&
  (r.status === "draft" || r.key_status === "unkeyed" || r.problems > 0);

// a task's group of cases in one folder, and the groups folded away, kept
// per browser
const groupOf = (r: CaseRow) => `${r.root}|${r.task}`;
const FOLDED_KEY = "fibsem.evals.cases.folded";

function savedFolds(): Set<string> {
  try {
    return new Set(JSON.parse(localStorage.getItem(FOLDED_KEY) || "[]"));
  } catch {
    return new Set();
  }
}

function keepFolds(folded: Set<string>) {
  try {
    localStorage.setItem(FOLDED_KEY, JSON.stringify([...folded]));
  } catch {
    // a browser that keeps nothing starts unfolded next time
  }
}

const ready = (rows: CaseRow[]) =>
  rows.filter((r) => r.status === "ready").length;

/** How many of the cases shown are ready, drafts, or have no status, and
 * how many are parked. */
function Counts({ rows }: { rows: CaseRow[] }) {
  const draft = rows.filter((r) => r.status === "draft").length;
  const none = rows.length - ready(rows) - draft;
  const parked = rows.filter((r) => r.key_status === "parked").length;
  return (
    <p className="m-0 flex flex-wrap gap-x-2 px-2 text-[12px] text-muted-foreground tabular-nums">
      <span>{rows.length} cases</span>
      <span className="text-foreground">{ready(rows)} ready</span>
      <span>{draft} draft</span>
      {none > 0 && (
        <span title="no status: made by make-sim">{none} no status</span>
      )}
      {parked > 0 && (
        <span title="set aside: runs leave them out">{parked} parked</span>
      )}
    </p>
  );
}

/** *handle* gets each key pressed on the page, unless the person is typing
 * in a field or holds a modifier; it returns true when it used the key. */
export function useKey(handle: (key: string) => boolean) {
  const latest = useRef(handle);
  latest.current = handle;
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented) return;
      const t = e.target as HTMLElement | null;
      if (
        t?.closest(
          "input, textarea, select, [contenteditable=true], [role=dialog], [role=menu]",
        )
      )
        return;
      if (latest.current(e.key)) e.preventDefault();
    };
    window.addEventListener("keydown", down);
    return () => window.removeEventListener("keydown", down);
  }, []);
}
