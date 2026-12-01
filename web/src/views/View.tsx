import { useApp } from "@modelcontextprotocol/ext-apps/react-with-deps";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { Decide } from "@/pages/agent/Cards";

// The MCP Apps view an image tool or proposal_list is drawn in
// (fibsem/ai/agent/mcp/views.py). It reads the tool's answer as the agent
// does: its first text block, JSON, and the images after it. A decision goes
// through the host as a proposal_decide call on the agent's own session, so
// the gateway checks it as it checks any of the agent's calls.

type Block = { type: string; text?: string; data?: string; mimeType?: string };
type Result = { content?: Block[]; isError?: boolean };
type Json = Record<string, unknown>;
type Caller = (name: string, args: Json) => Promise<Result>;

interface Proposal {
  item_id: string;
  item_name?: string;
  task_name: string;
  proposal_id: string;
  kind?: string;
  values?: Json;
  provenance?: { actions?: string[] };
  suggestion?: { reason?: string; outcome?: string; declined?: boolean } | null;
  reference_image?: { image_index?: number } | null;
}

function textOf(result: Result): string {
  return (result.content ?? [])
    .filter((b) => b.type === "text")
    .map((b) => b.text ?? "")
    .join("\n");
}

function read(result: Result): { data: Json | null; text: string; images: string[] } {
  const blocks = result.content ?? [];
  const first = blocks.find((b) => b.type === "text")?.text ?? "";
  let data: Json | null = null;
  try {
    const parsed = JSON.parse(first);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) data = parsed as Json;
  } catch {
    data = null;
  }
  const images = blocks
    .filter((b) => b.type === "image" && b.data)
    .map((b) => `data:${b.mimeType ?? "image/jpeg"};base64,${b.data}`);
  return { data, text: first, images };
}

/** The label under each image, by the place its image_index has in the
answer: a beam, the FM, a device by its name, else the item. */
function labels(data: Json | null, n: number): string[] {
  const named: string[] = [];
  const place = (entry: unknown, name: string) => {
    const index = (entry as Json | null)?.image_index;
    if (typeof index === "number") named[index] = name;
  };
  for (const key of ["sem", "fib", "fm"]) place(data?.[key], key.toUpperCase());
  for (const [name, entry] of Object.entries((data?.devices as Json | undefined) ?? {})) place(entry, name);
  const item = typeof data?.item_name === "string" ? data.item_name : "";
  return Array.from(
    { length: n },
    (_, i) => named[i] ?? (item ? `${item}${n > 1 ? ` (${i + 1})` : ""}` : `Image ${i + 1}`),
  );
}

function Images({ images, names }: { images: string[]; names: string[] }) {
  const [open, setOpen] = useState<number | null>(null);
  if (open !== null)
    return (
      <figure className="m-0 flex flex-col gap-1.5">
        <img src={images[open]} alt={names[open]} className="w-full cursor-zoom-out rounded" onClick={() => setOpen(null)} />
        <figcaption className="text-[12px] text-muted-foreground">{names[open]}</figcaption>
      </figure>
    );
  return (
    <div className="grid grid-cols-[repeat(auto-fit,minmax(220px,1fr))] gap-2">
      {images.map((src, i) => (
        <figure key={i} className="m-0 flex flex-col gap-1">
          <img src={src} alt={names[i]} className="w-full cursor-zoom-in rounded" onClick={() => setOpen(i)} />
          <figcaption className="text-[12px] text-muted-foreground">{names[i]}</figcaption>
        </figure>
      ))}
    </div>
  );
}

function micro(v: unknown): string {
  return typeof v === "number" ? `${(v * 1e6).toFixed(2)} µm` : String(v);
}

/** One line for each proposed value: a point in µm, anything bigger by its size. */
function valueLines(values: Json | undefined): string[] {
  return Object.entries(values ?? {}).map(([name, v]) => {
    if (v && typeof v === "object" && !Array.isArray(v)) {
      const o = v as Json;
      if (typeof o.x === "number" && typeof o.y === "number") return `${name}: x ${micro(o.x)}, y ${micro(o.y)}`;
      return `${name}: ${Object.keys(o).length} fields`;
    }
    return `${name}: ${Array.isArray(v) ? `${v.length} entries` : String(v)}`;
  });
}

function ProposalCard({ proposal, images, call }: { proposal: Proposal; images: string[]; call: Caller }) {
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState<{ ok: boolean; text: string } | null>(null);
  const actions = proposal.provenance?.actions ?? [];
  const index = proposal.reference_image?.image_index;
  const image = typeof index === "number" ? images[index] : undefined;
  const title = [proposal.item_name, proposal.task_name, proposal.kind].filter(Boolean).join(" · ");

  async function decide(outcome: "Confirmed" | "Rejected", extra: Json) {
    setBusy(true);
    try {
      const result = await call("proposal_decide", {
        item_id: proposal.item_id,
        task_name: proposal.task_name,
        proposal_id: proposal.proposal_id,
        outcome,
        ...extra,
      });
      setAnswer({ ok: !result.isError, text: textOf(result) });
    } catch (e) {
      setAnswer({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }
  // A loop's pass is confirmed with one of its actions and no values; any
  // other proposal with its values as proposed.
  const confirm = (action?: string) =>
    decide("Confirmed", action ? { action } : { values: proposal.values ?? {} });
  const decided = answer?.ok === true;

  return (
    <Card className="flex flex-col gap-2.5">
      <CardTitle>{title}</CardTitle>
      {image && <Images images={[image]} names={["Reference image"]} />}
      <ul className="m-0 list-none p-0 text-[13px] tabular-nums">
        {valueLines(proposal.values).map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      {proposal.suggestion && !proposal.suggestion.declined && (
        <div className="text-[13px]">
          <span className="text-muted-foreground">Agent suggests {proposal.suggestion.outcome ?? ""}: </span>
          {proposal.suggestion.reason}
        </div>
      )}
      {!decided && (
        <div className="flex flex-wrap gap-2">
          <Decide
            busy={busy}
            approveWord={actions[0] ? actions[0][0].toUpperCase() + actions[0].slice(1) : "Approve"}
            refuseWord="Reject"
            approve={() => confirm(actions[0])}
            refuse={(reason) => decide("Rejected", { reason: reason || "Rejected in the chat view" })}
          />
          {actions.slice(1).map((a) => (
            <Button key={a} disabled={busy} onClick={() => confirm(a)}>
              {a[0].toUpperCase() + a.slice(1)}
            </Button>
          ))}
        </div>
      )}
      {answer && (
        <div className={`text-[12px] break-words ${answer.ok ? "text-muted-foreground" : "text-destructive"}`}>
          {answer.ok ? "Decided." : answer.text}
        </div>
      )}
    </Card>
  );
}

export function View() {
  const [result, setResult] = useState<Result | null>(null);
  const { app, error } = useApp({
    appInfo: { name: "fibsem-view", version: "1.0.0" },
    capabilities: {},
    onAppCreated: (created) => {
      created.ontoolresult = (params) => setResult(params as Result);
    },
  });
  if (error) return <div className="p-3 text-[13px] text-destructive">{error.message}</div>;
  if (!result) return <div className="p-3 text-[13px] text-muted-foreground">Waiting for the answer…</div>;
  const { data, text, images } = read(result);
  if (result.isError) return <div className="p-3 text-[13px] text-destructive">{text}</div>;

  const call: Caller = async (name, args) => {
    if (!app) throw new Error("The view is not connected to the chat.");
    return (await app.callServerTool({ name, arguments: args })) as Result;
  };
  const proposals = Array.isArray(data?.proposals) ? (data.proposals as Proposal[]) : null;

  return (
    <main className="flex flex-col gap-3 p-3">
      {proposals ? (
        proposals.length ? (
          proposals.map((p) => <ProposalCard key={p.proposal_id} proposal={p} images={images} call={call} />)
        ) : (
          <div className="text-[13px] text-muted-foreground">Nothing is waiting for a decision.</div>
        )
      ) : images.length ? (
        <Images images={images} names={labels(data, images.length)} />
      ) : (
        <div className="text-[13px] text-muted-foreground">No image in this answer.</div>
      )}
    </main>
  );
}
