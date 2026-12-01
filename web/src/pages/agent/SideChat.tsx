import { Loader } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Markdown } from "@/lib/markdown";
import type { AgentState, RecentRow } from "@/lib/types";
import { useAct } from "./act";

// The question as the operator sends it, and the mark the answer comes with
// (fibsem.ai.agent.aside: PREFIX, LEAD): the tab shows both without them.
const ASK = "/btw ";
const QUESTION = /^\s*\/btw\s*/i;
const ANSWER = /^Side answer \(\/btw, not added to the agent's conversation\):\s*/;
const LIMIT = 2000;

const connected = (a: AgentState) => a.last_heard_s != null && a.last_heard_s < 120;

/** A side question still waiting for its answer, among *rows* (the side
 * chat's, oldest first): the newest question with nothing after it. */
export function asking(rows: RecentRow[]): boolean {
  const last = rows[rows.length - 1];
  return last != null && last.kind === "you";
}

/** The side chat: quick questions the agent's session answers from its
 * conversation as it stands, without stopping or seeing them (the operator's
 * ``/btw`` messages, marked ``aside``). *rows*: those messages and the answers,
 * oldest first. */
export function SideChat({ rows, agent }: { rows: RecentRow[]; agent: AgentState }) {
  const [draft, setDraft] = useState("");
  const { act, busy, error } = useAct();
  const live = connected(agent);
  const send = async () => {
    const text = draft.trim();
    if (!text) return;
    const answer = await act("/app/agent/messages", {
      method: "POST",
      body: JSON.stringify({ text: ASK + text }),
    });
    if (answer !== undefined) setDraft("");
  };
  return (
    <div className="flex min-h-full flex-col text-[13px]">
      <div className="flex flex-1 flex-col gap-3">
        {rows.length === 0 && (
          <p className="m-0 text-muted-foreground">
            Ask a quick question about the run. It is answered from the agent's conversation as it stands; the agent
            carries on and doesn't see the question. To tell the agent something, write in the chat.
          </p>
        )}
        {rows.map((row) =>
          row.kind === "you" ? (
            <div key={`${row.at}|${row.message_id}`} className="self-end rounded-md bg-card px-2.5 py-1.5 whitespace-pre-wrap break-words">
              {row.text.replace(QUESTION, "")}
            </div>
          ) : (
            // The main chat's softer reading style for the agent's words.
            <div
              key={`${row.at}|${row.text.slice(0, 40)}`}
              className="break-words leading-[1.6] text-[var(--fibsem-text-color)]"
            >
              <Markdown text={row.text.replace(ANSWER, "")} />
            </div>
          ),
        )}
        {asking(rows) && (
          <div className="flex items-center gap-1.5 text-muted-foreground">
            <Loader size={12} className="animate-spin" aria-hidden />
            {live ? "Answering…" : "Waiting for an agent to answer"}
          </div>
        )}
      </div>
      {/* Pinned to the bottom of the tab, over its bottom padding too, so
          the answers scroll out of sight behind it, not under it. */}
      <div className="sticky -bottom-4 -mx-6 mt-3 flex flex-col gap-1 border-t border-border bg-background px-6 pt-2.5 pb-4">
        {/* The main message box's shape: one bordered box, the button inside. */}
        <div className="flex flex-col rounded-md border border-input bg-card focus-within:border-primary">
          <textarea
            aria-label="Side question"
            rows={2}
            maxLength={LIMIT}
            placeholder="Ask on the side…"
            className="max-h-[120px] min-h-[44px] resize-none border-0 bg-transparent px-3 py-2 font-[inherit] text-[13px] text-foreground outline-none [field-sizing:content]"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send();
              }
            }}
          />
          <div className="flex items-center gap-2 px-2 pt-1 pb-2">
            <span className="min-w-0 truncate pl-1 text-[12px] text-muted-foreground">The agent doesn't see this</span>
            <div className="flex-1" />
            <Button variant="primary" disabled={busy || !draft.trim()} onClick={() => void send()}>
              Ask
            </Button>
          </div>
        </div>
        {error && <span className="text-[12px] text-destructive">{error}</span>}
      </div>
    </div>
  );
}
