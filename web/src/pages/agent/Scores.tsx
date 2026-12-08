import { useQueryClient } from "@tanstack/react-query";
import { Filter } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Popup } from "@/components/ui/popup";
import { ImageViewer } from "@/components/images";
import { type MarkEditor, useMarkEditor } from "@/components/mark-for-agent";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { api } from "@/lib/api";
import * as fmt from "@/lib/format";
import { type Mark, listMarks, toMarks } from "@/lib/marks";
import type { ReviewItem, ReviewList, ScoreKind } from "@/lib/types";
import { cn } from "@/lib/utils";

// Scores: going through a run's scored results and answering them. The Agent
// page's Review tab opens it on the running session (its answers reach the
// agent); the evals page's Score tab on a past session from disk (its answers
// are kept only), where a result due with no item filed can be scored too.

/** An answer as given: one of the item's options, a note, and marks on one of its pictures. */
export type Given = {
  choice: string;
  note: string;
  evidence?: { image: string; marks: unknown; channels?: string[] };
};
/** Keeps an answer to *item*; refused with an Error that says why. */
export type Send = (item: ReviewItem, given: Given) => Promise<void>;

/** A result due with no item filed, as the evals page's Score tab gives it: the pictures it is scored on. */
export type Due = { kind: string; name: string; images: string[] };

/** The id of a stand-in item for a result due with no item filed. */
export const dueId = (kind: string, name: string) => `due:${kind}:${name}`;

/** The answer sent to the App Server, which tells the agent. */
export function useAgentSend(): Send {
  const client = useQueryClient();
  return async (item, given) => {
    try {
      await api(`/app/agent/review/${encodeURIComponent(item.id)}/answer`, {
        method: "POST",
        body: JSON.stringify(given),
      });
    } finally {
      await client.invalidateQueries({ queryKey: ["app/agent"] });
      await client.invalidateQueries({ queryKey: ["app/agent/recent"] });
    }
  };
}

// A grid's or lamella's name as the server compares it ("Lamella 01" is "lamella-01").
const same = (name?: string) => (name ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");

/** The agent's text, folded to a few lines when it is long. */
function Folded({ text }: { text: string }) {
  const [all, setAll] = useState(false);
  const long = text.length > 280;
  return (
    <div className="flex flex-col items-start gap-1">
      <p className={cn("m-0 leading-snug whitespace-pre-line", long && !all && "line-clamp-5")}>{text}</p>
      {long && (
        <button
          className="cursor-pointer border-0 bg-transparent p-0 text-[12px] text-muted-foreground underline hover:text-foreground"
          onClick={() => setAll(!all)}
        >
          {all ? "Less" : "More"}
        </button>
      )}
    </div>
  );
}

type Result = "pass" | "fail" | "open" | "missing" | "closed" | "redo" | "none";
const RESULT_WORD: Record<Result, string> = {
  pass: "Pass",
  fail: "Fail",
  open: "To score",
  missing: "No item · Fail",
  closed: "Closed · Fail",
  redo: "After help",
  none: "",
};

/** A line of the scoring list: a review item, or a scored result with no item. */
type Line = { id: string; item?: ReviewItem; kind: string; name: string; grid: string; result: Result };

type Group = "item" | "type";
type ShowScores = "all" | "fail" | "open";

/** Scores: one modal to go through the run's results (in a page with no
 * *onClose*). The list on the left, grouped by grid and lamella or by kind,
 * each line with its result; the picked item on the right, with its pictures,
 * text and answer. *items* are newest first. With *due*, a result due with no
 * item can be picked and scored on its pictures; with *after*, the run is
 * over: answers are kept, not told, and items that score nothing are only read. */
export function Scores({
  items,
  counts,
  byScore,
  kinds,
  send,
  due,
  after = false,
  onClose,
}: {
  items: ReviewItem[];
  counts: NonNullable<ReviewList["counts"]["scores"]>;
  byScore: NonNullable<ReviewList["counts"]["by_score"]>;
  kinds: ScoreKind[];
  send: Send;
  due?: Due[];
  after?: boolean;
  onClose?: () => void;
}) {
  // The kinds the playbook scores, in the run's order: their names, and which is per grid.
  const KINDS = kinds.map((k) => k.name);
  const kindName = (name: string) => kinds.find((k) => k.name === name)?.label ?? name;
  // The scores, in the run's order, each its parts' header in By score.
  const SCORES = [...new Set(kinds.map((k) => k.score))];
  const scoreOf = (name: string) => kinds.find((k) => k.name === name)?.score ?? "";
  const scoreName = (score: string) => score.charAt(0).toUpperCase() + score.slice(1);
  const perGrid = (name?: string) => !!kinds.find((k) => k.name === name)?.per_grid;
  const gridInAbout = (name?: string) => !!kinds.find((k) => k.name === name)?.grid_in_about;
  const [group, setGroup] = useState<Group>("item");
  const [show, setShow] = useState<ShowScores>("all");
  const oldest = [...items].reverse();
  const nameOf = (i: ReviewItem) => i.item_name ?? i.about ?? "";
  // What an item scores, as the server groups it; its first answer is the score.
  const key = (i: ReviewItem) => `${i.score}:${i.item_id ?? same(i.about)}`;
  const firstAnswer = new Map<string, string>();
  const anyOpen = new Set<string>();
  for (const i of oldest) {
    if (!i.score) continue;
    if (i.answer && !firstAnswer.has(key(i))) firstAnswer.set(key(i), i.id);
    if (!i.answer && !i.closed) anyOpen.add(key(i));
  }
  const resultOf = (i: ReviewItem): Result => {
    if (!i.score) return "none";
    if (i.answer) return firstAnswer.get(key(i)) !== i.id ? "redo" : i.answer.choice === "Accept" ? "pass" : "fail";
    if (!i.closed) return "open";
    return firstAnswer.has(key(i)) || anyOpen.has(key(i)) ? "none" : "closed";
  };
  // Each item's grid: the about of its item of a kind that names the grid there.
  const gridOf = new Map<string, string>();
  for (const i of oldest) if (gridInAbout(i.score) && i.about) gridOf.set(same(nameOf(i)), i.about);
  const lines: Line[] = oldest.map((i) => ({
    id: i.id,
    item: i,
    kind: i.score ?? "",
    name: perGrid(i.score) ? "" : nameOf(i),
    grid: perGrid(i.score) ? i.about : (gridOf.get(same(nameOf(i))) ?? ""),
    result: resultOf(i),
  }));
  // A result due with no item: a stand-in, scored on the pictures given for it.
  const dueItem = (kind: string, name: string): ReviewItem | undefined => {
    const found = due?.find((d) => d.kind === kind && d.name === name);
    if (!found) return undefined;
    return {
      id: dueId(kind, name),
      at: "",
      level: "done",
      state: "done",
      title: `${kindName(kind)}: no item filed`,
      text: "The agent filed nothing for this. Score it from its newest pictures.",
      about: name,
      images: found.images,
      marks: {},
      facts: [],
      options: ["Accept", "Reject"],
      score: kind,
      item_name: name,
    };
  };
  for (const kind of KINDS)
    for (const name of counts[kind]?.missing ?? [])
      lines.push({
        id: dueId(kind, name),
        item: dueItem(kind, name),
        kind,
        name,
        grid: gridOf.get(same(name)) ?? "",
        result: "missing",
      });
  const shown = lines.filter((l) =>
    show === "all"
      ? true
      : show === "open"
        ? l.result === "open"
        : l.result === "fail" || l.result === "missing" || l.result === "closed",
  );
  // Groups in the order first met: grid, then lamella; or score, then part, in the run's order.
  if (group === "type") {
    const rank = (k: string) =>
      k && KINDS.includes(k) ? SCORES.indexOf(scoreOf(k)) * KINDS.length + KINDS.indexOf(k) : SCORES.length * KINDS.length;
    shown.sort((a, b) => rank(a.kind) - rank(b.kind));
  }
  const sections = new Map<string, { title: string; sub: Map<string, Line[]> }>();
  for (const l of shown) {
    const [top, sub] =
      group === "item"
        ? [l.grid || "No grid named", l.name || (perGrid(l.kind) ? "Grid" : "Other")]
        : [l.kind ? scoreName(scoreOf(l.kind)) || kindName(l.kind) : "Not scored", l.kind ? kindName(l.kind) : ""];
    if (!sections.has(top)) sections.set(top, { title: top, sub: new Map() });
    const s = sections.get(top)!.sub;
    if (!s.has(sub)) s.set(sub, []);
    s.get(sub)!.push(l);
  }
  const [chosen, setPicked] = useState<string | null>(null);
  // The pick follows the filter: a line hidden by it gives way to the first one shown.
  const order = [...sections.values()].flatMap((s) => [...s.sub.values()].flat());
  const picked = order.some((l) => l.id === chosen) ? chosen : (order.find((l) => l.item)?.id ?? null);
  const current = order.find((l) => l.id === picked)?.item ?? null;
  // After an answer, the next line still to score.
  const next = () => {
    const at = order.findIndex((l) => l.id === picked);
    const then = [...order.slice(at + 1), ...order.slice(0, at)].find(
      (l) => (l.result === "open" || l.result === "missing") && l.item,
    );
    setPicked(then?.id ?? null);
  };
  // One line for the whole run: each score's grids or lamellae passed, a fail
  // in any part failing it there; each part's count is on its own header in By score.
  const totals = SCORES.map((score) => ({ score, ...(byScore[score] ?? { passed: 0, failed: 0, open: 0 }) }));
  const toScore = totals.reduce((n, t) => n + t.open, 0);
  const sum = (ls: Line[]) => {
    const scored = ls.filter((l) => l.kind && l.result !== "redo" && l.result !== "none");
    const fails = scored.filter((l) => l.result === "fail" || l.result === "missing" || l.result === "closed").length;
    const open = scored.filter((l) => l.result === "open").length;
    const passed = scored.filter((l) => l.result === "pass").length;
    return [passed + fails ? `${passed}/${passed + fails}` : "", open ? `${open} to score` : ""]
      .filter(Boolean)
      .join(" · ");
  };
  const [folded, setFolded] = useState<Set<string>>(new Set());
  const fold = (title: string) =>
    setFolded((f) => {
      const n = new Set(f);
      if (n.has(title)) n.delete(title);
      else n.add(title);
      return n;
    });
  const option = (on: boolean, name: string, pick: () => void) => (
    <button
      key={name}
      className={cn(
        "cursor-pointer border-0 bg-transparent px-3 py-1.5 text-left text-[13px] whitespace-nowrap hover:bg-muted",
        on && "font-semibold",
      )}
      onClick={pick}
    >
      {name}
    </button>
  );
  const onFail = (item: ReviewItem) => kinds.find((k) => k.name === item.score)?.on_fail;
  const body = (
    <>
        <div className="flex items-center gap-3 border-b border-border px-4 py-2 text-[12.5px] tabular-nums">
          <span className="flex-1">
            {totals
              .filter((t) => t.passed + t.failed > 0)
              .map((t) => `${scoreName(t.score)} ${t.passed}/${t.passed + t.failed}`)
              .join(" · ") || "Nothing scored yet"}
            {toScore > 0 && <span className="text-muted-foreground"> · {toScore} to score</span>}
          </span>
          <span className="text-muted-foreground">
            {group === "item" ? "By lamella" : "By score"}
            {show !== "all" && ` · ${show === "fail" ? "Fails" : "To score"}`}
          </span>
          <Popup
            label="Group and show"
            align="right"
            side="below"
            trigger={(on, toggle) => (
              <button
                className={cn(
                  "flex size-6 cursor-pointer items-center justify-center rounded border-0 bg-transparent text-muted-foreground hover:text-foreground",
                  (on || show !== "all" || group !== "item") && "text-foreground",
                )}
                aria-label="Group and show"
                onClick={toggle}
              >
                <Filter size={14} />
              </button>
            )}
          >
            {(close) => (
              <div className="flex flex-col py-1">
                <span className="px-3 pt-1 pb-0.5 text-[11.5px] text-muted-foreground">Group</span>
                {(
                  [
                    ["item", "By lamella"],
                    ["type", "By score"],
                  ] as [Group, string][]
                ).map(([v, name]) =>
                  option(group === v, name, () => {
                    setGroup(v);
                    close();
                  }),
                )}
                <span className="mt-1 border-t border-border px-3 pt-2 pb-0.5 text-[11.5px] text-muted-foreground">
                  Show
                </span>
                {(
                  [
                    ["all", "All"],
                    ["fail", "Fails"],
                    ["open", "To score"],
                  ] as [ShowScores, string][]
                ).map(([v, name]) =>
                  option(show === v, name, () => {
                    setShow(v);
                    close();
                  }),
                )}
              </div>
            )}
          </Popup>
        </div>
        <div className="flex min-h-0 flex-1">
          <div className="w-[360px] shrink-0 overflow-y-auto border-r border-border text-[13px]">
            {[...sections.values()].map((sec) => (
              <section key={sec.title}>
                <button
                  className="sticky top-0 flex w-full cursor-pointer items-baseline gap-2 border-0 bg-[var(--panel)] px-4 pt-3 pb-1 text-left"
                  aria-expanded={!folded.has(sec.title)}
                  onClick={() => fold(sec.title)}
                >
                  <span className="text-[11px] text-muted-foreground">{folded.has(sec.title) ? "▸" : "▾"}</span>
                  <span className="flex-1 font-semibold">{sec.title}</span>
                  <span className="text-[12px] text-muted-foreground tabular-nums">
                    {sum([...sec.sub.values()].flat())}
                  </span>
                </button>
                {!folded.has(sec.title) && [...sec.sub.entries()].map(([sub, ls]) => (
                  <div key={sub} className="pb-1">
                    {sub && <div className="px-4 pt-1.5 text-[12px] text-muted-foreground">{sub}</div>}
                    {ls.map((l) => (
                      <button
                        key={l.id}
                        disabled={!l.item}
                        className={cn(
                          "flex w-full items-baseline gap-2 border-0 bg-transparent px-4 py-1 text-left",
                          l.item ? "cursor-pointer hover:bg-muted/40" : "cursor-default",
                          l.id === picked && "bg-muted/60",
                        )}
                        onClick={() => setPicked(l.id)}
                      >
                        <span
                          className={cn(
                            "shrink-0 truncate text-[12px] text-muted-foreground",
                            group === "item" ? "w-[72px]" : "w-[110px]",
                          )}
                        >
                          {group === "item" ? (l.kind ? kindName(l.kind) : "") : l.name || l.grid}
                        </span>
                        <span className="min-w-0 flex-1 truncate">{l.item?.title ?? "No item filed"}</span>
                        <span
                          className={cn(
                            "shrink-0 text-[12px]",
                            l.result === "fail" || l.result === "missing" || l.result === "closed"
                              ? "text-destructive"
                              : l.result === "pass"
                                ? "text-foreground"
                                : "text-muted-foreground",
                          )}
                        >
                          {l.kind ? RESULT_WORD[l.result] : l.item?.answer ? l.item.answer.choice : "Not scored"}
                        </span>
                      </button>
                    ))}
                  </div>
                ))}
              </section>
            ))}
            {sections.size === 0 && <p className="m-0 px-4 py-3 text-muted-foreground">Nothing here.</p>}
          </div>
          <div className="min-w-0 flex-1 overflow-y-auto">
            {current ? (
              <Picked
                key={current.id}
                item={current}
                onDone={next}
                send={send}
                onFail={onFail(current)}
                after={after}
              />
            ) : (
              <p className="m-0 px-4 py-3 text-[13px] text-muted-foreground">Pick a line to see it and score it.</p>
            )}
          </div>
        </div>
    </>
  );
  if (!onClose) return <div className="flex min-h-0 flex-1 flex-col">{body}</div>;
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent title="Scores" className="h-[min(860px,calc(100vh-32px))] w-[min(1400px,calc(100vw-32px))]">
        {body}
      </DialogContent>
    </Dialog>
  );
}

/** The picked item in Scores: the image viewer drawn in place, previous and
 * next through its pictures and marking on them, with the answer beside; an
 * item with no pictures shows the answer alone. */
function Picked({
  item,
  onDone,
  ...answering
}: {
  item: ReviewItem;
  onDone: () => void;
  send: Send;
  onFail?: string;
  after: boolean;
}) {
  const paths = item.images;
  const editor = useMarkEditor(1, 1);
  return (
    <div className="flex flex-col gap-3">
      <h3 className="m-0 px-4 pt-3 text-[14px] font-semibold">{item.title}</h3>
      {paths.length ? (
        <ImageViewer
          inline
          paths={paths}
          at={0}
          onClose={() => {}}
          review={{
            title: item.title,
            markLabel: answering.after ? "Mark" : undefined,
            agentMarks: (path: string) => agentMarks(item, path),
            panel: ({ editor, path, channels }) => (
              <Answer
                key={item.id}
                item={item}
                editor={editor}
                path={path}
                channels={channels}
                onDone={onDone}
                {...answering}
              />
            ),
          }}
        />
      ) : (
        <div className="max-w-[560px] px-4">
          <Answer item={item} editor={editor} path="" channels={null} onDone={onDone} {...answering} />
        </div>
      )}
    </div>
  );
}

/** What an item's state says beside it. */
export const SAYS: Record<ReviewItem["state"], string> = {
  waiting: "waiting on you",
  to_check: "to check",
  answered: "",
  closed: "closed",
  done: "",
};

/** The agent's marks on the item's image at *path*, when it marked it. */
export function agentMarks(item: ReviewItem, path: string): Mark[] | undefined {
  const marks = item.marks?.[path];
  return marks ? listMarks(marks) : undefined;
}

/** The side panel of the viewer: what the agent says, its facts, and the answer:
 * one of its options, a note, and the marks drawn on the image shown. *onFail*
 * is what a fail of the kind it scores asks the operator to mark; *after*, the
 * run is over: only a scored item is answered. */
export function Answer({
  item,
  editor,
  path,
  channels,
  onDone,
  send,
  onFail,
  after = false,
}: {
  item: ReviewItem;
  editor: MarkEditor;
  path: string;
  channels: string[] | null;
  onDone: () => void;
  send: Send;
  onFail?: string;
  after?: boolean;
}) {
  const [choice, setChoice] = useState<string | null>(null);
  const [note, setNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);
  // An answer given may be changed: the new one counts, the one before is kept.
  const [changing, setChanging] = useState(false);
  const answerable = !after || !!item.score;
  const open =
    answerable && (item.state === "waiting" || item.state === "to_check" || item.state === "done" || changing);
  const give = async () => {
    if (!choice) return;
    setError(null);
    setSending(true);
    try {
      const marks = editor.marks.length
        ? { evidence: { image: path, marks: toMarks(editor.marks), ...(channels ? { channels } : {}) } }
        : {};
      await send(item, { choice, note: note.trim(), ...marks });
      editor.clear();
      setChanging(false);
      onDone();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSending(false);
    }
  };
  return (
    <section className="flex flex-col gap-3 text-[13px]">
      <span className="text-[12px] text-muted-foreground">
        {[item.about, item.score && `scores ${item.score}`, SAYS[item.state], fmt.clock(item.at)]
          .filter(Boolean)
          .join(" · ")}
      </span>
      {item.text && <Folded text={item.text} />}
      {item.facts.length > 0 && (
        <dl className="m-0 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[12.5px]">
          {item.facts.map((f) => (
            <div key={f.label} className="contents">
              <dt className="text-muted-foreground">{f.label}</dt>
              <dd className="m-0">{f.value}</dd>
            </div>
          ))}
        </dl>
      )}
      {item.answer && (
        <p className="m-0 flex items-baseline gap-2 border-t border-border pt-3">
          <span className="flex-1">
            You said <b className="font-semibold">{item.answer.choice}</b>
            {item.answer.note ? `: “${item.answer.note}”` : ""}
          </span>
          {!item.closed && !changing && answerable && (
            <button
              className="cursor-pointer border-0 bg-transparent p-0 text-[12px] text-muted-foreground underline hover:text-foreground"
              onClick={() => setChanging(true)}
            >
              Change
            </button>
          )}
        </p>
      )}
      {item.closed && <p className="m-0 text-muted-foreground">Closed by the agent: {item.closed.reason}</p>}
      {open && (
        <div className="flex flex-col gap-2 border-t border-border pt-3">
          <div className="flex flex-wrap gap-1.5">
            {item.options.map((o) => (
              <Button
                key={o}
                aria-pressed={choice === o}
                variant={choice === o ? "primary" : "default"}
                className="px-3"
                onClick={() => setChoice(choice === o ? null : o)}
              >
                {o}
              </Button>
            ))}
          </div>
          {item.score && (
            <p className="m-0 text-[12px] text-muted-foreground">
              {choice === "Reject" && onFail ? onFail : "Accept is a pass, Reject a fail."}
            </p>
          )}
          <textarea
            rows={3}
            aria-label={after ? "Note" : "Note for the agent"}
            placeholder={item.score ? "Why (optional)" : "Note for the agent (optional)"}
            className="resize-y rounded border border-input bg-background px-2 py-1.5 text-[13px]"
            value={note}
            onChange={(e) => setNote(e.target.value)}
          />
          {error && <p className="m-0 text-[12px] text-destructive">{error}</p>}
          <div className="flex items-center gap-2">
            <span className="flex-1 text-[12px] text-muted-foreground">
              {editor.marks.length ? `With ${editor.marks.length} mark${editor.marks.length > 1 ? "s" : ""}` : ""}
            </span>
            {changing && (
              <Button onClick={() => setChanging(false)} disabled={sending}>
                Cancel
              </Button>
            )}
            <Button variant="primary" disabled={!choice || sending} onClick={give}>
              {changing ? "Change" : after ? "Save" : "Send"}
            </Button>
          </div>
        </div>
      )}
    </section>
  );
}

