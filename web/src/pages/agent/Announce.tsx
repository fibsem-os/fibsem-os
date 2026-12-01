import { useEffect, useRef, useState } from "react";
import { plain } from "@/lib/markdown";
import type { AgentRequest, RecentRow, Suggestion } from "@/lib/types";

const LONGEST = 300;
const TOGETHER_MS = 1000;

const cut = (text: string) => {
  const flat = plain(text).replace(/\s+/g, " ").trim();
  return flat.length > LONGEST ? `${flat.slice(0, LONGEST)}…` : flat;
};

/** What a screen reader says as the agent writes or asks: its newest message,
 * and each request or suggestion as it arrives. The rows there when the page
 * opened are history, so they are not read out. Hidden from sight: the chat
 * shows the same. */
export function Announce({
  rows,
  request,
  suggestion,
}: {
  rows: RecentRow[] | undefined;
  request: AgentRequest | null;
  suggestion: Suggestion | null;
}) {
  const [said, setSaid] = useState("");
  const heard = useRef<Set<string> | null>(null);
  const last = useRef(0);
  const say = (key: string, text: string) => {
    if (!heard.current || heard.current.has(key)) return;
    heard.current.add(key);
    // A message and a request that land together are read out together.
    const together = Date.now() - last.current < TOGETHER_MS;
    last.current = Date.now();
    setSaid((before) => (together && before ? `${before} ${text}` : text));
  };
  // Rows come oldest first.
  const newest = rows?.filter((r) => r.kind === "message").pop();
  useEffect(() => {
    if (rows && !heard.current) {
      heard.current = new Set(rows.map((r) => `row:${r.message_id || r.at}`));
      if (request) heard.current.add(`request:${request.request_id}`);
      if (suggestion) heard.current.add(`suggestion:${suggestion.proposal_id}`);
    }
  }, [rows, request, suggestion]);
  useEffect(() => {
    if (newest) say(`row:${newest.message_id || newest.at}`, `Agent: ${cut(newest.text)}`);
  }, [newest]);
  useEffect(() => {
    if (request)
      say(
        `request:${request.request_id}`,
        `Agent asks: ${request.actions.map((a) => a.what || a.tool).join(", ")}. Approve or refuse below.`,
      );
  }, [request]);
  useEffect(() => {
    if (suggestion) say(`suggestion:${suggestion.proposal_id}`, `Agent suggests: ${cut(suggestion.proposal)}`);
  }, [suggestion]);
  return (
    <div role="status" className="sr-only">
      {said}
    </div>
  );
}
