import { ChevronDown, File as FileIcon, Paperclip, Plus, Slash, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Facts } from "@/components/ui/card";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Popup } from "@/components/ui/popup";
import { api } from "@/lib/api";
import type { AgentLevel, AgentState } from "@/lib/types";
import { cn } from "@/lib/utils";
import { useAct } from "./act";
import { type AgentFolder, TAKEN, type Attachments } from "./attach";
import { AttachedChips } from "./Attachments";
import { Reading } from "@/components/ui/status";

// The server's MESSAGE_LIMIT: past it, pasted text goes as a document instead.
const LIMIT = 20000;

// Watch's mark is white.
export const LEVEL_COLOUR: Record<AgentLevel, string> = {
  off: "var(--fibsem-gray-secondary-color)",
  watch: "var(--fibsem-gray-text-color)",
  assist: "var(--fibsem-agent-mark-color)",
  drive: "var(--fibsem-purple-color)",
};

function Dot({ colour }: { colour: string }) {
  return <span className="inline-block size-2 shrink-0 rounded-full" style={{ background: colour }} />;
}

export function heard(seconds: number | null): string {
  if (seconds == null) return "not heard from yet";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min`;
  return `${Math.round(seconds / 3600)} h`;
}

// Heard from in the last two minutes: the agent reads a message on its next turn.
const connected = (a: AgentState) => a.last_heard_s != null && a.last_heard_s < 120;

const plain =
  "flex items-center gap-1.5 rounded border-0 bg-transparent px-2 py-1 text-[13px] text-foreground hover:bg-accent cursor-pointer disabled:cursor-default disabled:opacity-50";

/** A model as people say it, from the session's Model fact
 * ("claude-opus-5-5, effort high" reads "Claude Opus 5.5"); null when the
 * session names none. An id that isn't Claude's is shown as it is. */
export function modelName(fact: string | undefined): string | null {
  const id = (fact ?? "")
    .split(",")[0]
    .trim()
    .replace(/\[.*\]$/, "");
  if (!id) return null;
  const parts = id.split("-").filter((part) => !/^\d{8}$/.test(part));
  if (parts[0] !== "claude" || parts.length < 2) return id;
  const words = parts.slice(1).filter((part) => !/^\d+$/.test(part));
  const version = parts.slice(1).filter((part) => /^\d+$/.test(part));
  const named = words.map((word) => word[0].toUpperCase() + word.slice(1)).join(" ");
  return ["Claude", named, version.join(".")].filter(Boolean).join(" ");
}

function AgentInfo({ agent }: { agent: AgentState }) {
  const name = agent.client?.split("/")[0] || "Agent";
  const level = agent.levels.find((l) => l.level === agent.level);
  const model = modelName(agent.facts.find(([label]) => label === "Model")?.[1]);
  return (
    <Popup
      label="Agent"
      className="w-[min(340px,calc(100vw-48px))] p-3.5"
      trigger={(open, toggle) => (
        // A dot and its model while it is heard from; more only when it has gone quiet.
        <button
          className={plain}
          aria-expanded={open}
          aria-label={name}
          title={`${name} · last heard ${heard(agent.last_heard_s)} ago`}
          onClick={toggle}
        >
          <Dot colour={connected(agent) ? "var(--fibsem-ok-color)" : "var(--fibsem-gray-secondary-color)"} />
          {model && <span className="text-muted-foreground">{model}</span>}
          {!connected(agent) && (
            <span className="text-muted-foreground">
              {model ? "· not" : "Not"} heard for {heard(agent.last_heard_s)}
            </span>
          )}
        </button>
      )}
    >
      {() => (
        <div className="flex flex-col gap-3">
          <b>{name}</b>
          <Facts
            className="[&_dd]:text-left"
            rows={[
              ["Client", agent.client ?? "Not named"],
              ["Last heard", agent.last_heard_s == null ? "Not yet" : `${heard(agent.last_heard_s)} ago`],
              ...(agent.session ? [["Session", agent.session] as [string, string]] : []),
              ...agent.facts,
              ["Level", `${level?.name ?? "Unknown"}${agent.stopped ? ", stopped by you" : ""}`],
            ]}
          />
        </div>
      )}
    </Popup>
  );
}

function Connect() {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState<string | null | undefined>(undefined);
  const [copied, setCopied] = useState(false);
  const show = async () => {
    setOpen(true);
    setCopied(false);
    setText((await api<{ text: string | null }>("/app/agent/connect").catch(() => ({ text: null }))).text);
  };
  return (
    <>
      <button className={cn(plain, "text-link")} onClick={show}>
        Connect an agent…
      </button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent title="Connect an agent" className="w-[min(640px,calc(100vw-32px))]">
          <div className="flex flex-col gap-3 p-4 text-[13px]">
            {text === undefined ? (
              <Reading />
            ) : text ? (
              <>
                <p className="m-0">
                  Paste this into Claude Code on the microscope computer. It registers the fibsem MCP server, checks the
                  connection and tells you its level.
                </p>
                <pre className="m-0 max-h-[40vh] overflow-auto rounded bg-background p-3 text-[12px] whitespace-pre-wrap">
                  {text}
                </pre>
                <div className="flex justify-end">
                  <Button
                    variant="primary"
                    onClick={() => navigator.clipboard?.writeText(text).then(() => setCopied(true))}
                  >
                    {copied ? "Copied" : "Copy"}
                  </Button>
                </div>
              </>
            ) : (
              <p className="m-0">
                fibsem-mcp isn't installed on the microscope computer. Install it there with: pip install fibsem[mcp]
              </p>
            )}
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}

function Level({ agent, act }: { agent: AgentState; act: ReturnType<typeof useAct>["act"] }) {
  const current = agent.levels.find((l) => l.level === agent.level);
  return (
    <Popup
      label="Agent level"
      className="w-56"
      trigger={(open, toggle) => (
        <button
          className={plain}
          aria-haspopup="menu"
          aria-expanded={open}
          aria-label={`Agent level: ${current?.name ?? "unknown"}`}
          disabled={agent.level == null}
          onClick={toggle}
        >
          <Dot colour={agent.level ? LEVEL_COLOUR[agent.level] : "transparent"} />
          {current?.name ?? "Level"}
          <ChevronDown size={14} className="text-muted-foreground" />
        </button>
      )}
    >
      {(close) => (
        <div role="menu" className="flex flex-col">
          {agent.levels.map((l) => (
            <button
              key={l.level}
              role="menuitemradio"
              aria-checked={l.level === agent.level}
              className={cn(plain, "py-1.5", l.level === agent.level && "bg-accent")}
              onClick={() => {
                close();
                act("/app/agent/level", { method: "PUT", body: JSON.stringify({ level: l.level }) });
              }}
            >
              <Dot colour={LEVEL_COLOUR[l.level]} />
              <span className="flex-1 text-left">{l.name}</span>
              <span className="text-[12px] text-muted-foreground">{l.tip}</span>
            </button>
          ))}
        </div>
      )}
    </Popup>
  );
}

function Stop({ agent, act }: { agent: AgentState; act: ReturnType<typeof useAct>["act"] }) {
  return (
    <Popup
      label="Stop the agent"
      align="right"
      className="w-64 p-3"
      trigger={(open, toggle) => (
        <button
          className={cn(plain, "px-2 py-1.5")}
          aria-label="Stop agent"
          aria-expanded={open}
          disabled={agent.level == null}
          onClick={toggle}
        >
          <Square size={14} fill="currentColor" />
        </button>
      )}
    >
      {(close) => (
        <div className="flex flex-col gap-2.5">
          <div className="font-semibold">Stop the agent?</div>
          <div className="text-[13px] text-muted-foreground">It drops to Watch and stops acting.</div>
          <div className="flex justify-end gap-2">
            <Button onClick={close}>Cancel</Button>
            <Button
              className="border-[var(--fibsem-semantic-error-color)] bg-[var(--fibsem-semantic-error-color)] text-white hover:bg-[var(--fibsem-semantic-error-hover-color)]"
              onClick={() => {
                close();
                act("/app/agent/stop");
              }}
            >
              Stop
            </Button>
          </div>
        </div>
      )}
    </Popup>
  );
}

const ITEM =
  "flex w-full cursor-pointer items-center gap-2.5 rounded border-0 bg-transparent px-2.5 py-1.5 text-left text-[13px] text-foreground hover:bg-accent disabled:cursor-default disabled:opacity-50";

/** One of the agent's own files, picked to name in the message. */
function PickFile({
  folder,
  open,
  onOpenChange,
  onPick,
}: {
  folder: AgentFolder;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onPick: (path: string) => void;
}) {
  const [files, setFiles] = useState<{ path: string; size: number }[] | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [find, setFind] = useState("");
  useEffect(() => {
    if (!open) return;
    setFiles(null);
    setFailed(null);
    setFind("");
    folder.files().then(setFiles, (e: Error) => setFailed(e.message));
  }, [open, folder]);
  const shown = (files ?? []).filter((f) => f.path.toLowerCase().includes(find.trim().toLowerCase()));
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title="Select File" className="w-[min(520px,calc(100vw-32px))]">
        <div className="flex min-h-0 flex-col gap-2 p-3 text-[13px]">
          <input
            autoFocus
            value={find}
            onChange={(e) => setFind(e.target.value)}
            placeholder="Find a file"
            aria-label="Find a file"
            className="rounded border border-input bg-background px-2.5 py-1.5 text-[13px] text-foreground outline-none"
          />
          {failed && <p className="m-0 text-destructive">{failed}</p>}
          {files === null && !failed && <Reading />}
          {files && shown.length === 0 && <p className="m-0 text-muted-foreground">No files.</p>}
          <div className="flex max-h-[50vh] flex-col overflow-auto">
            {shown.map((f) => (
              <button
                key={f.path}
                className={ITEM}
                onClick={() => {
                  onPick(f.path);
                  onOpenChange(false);
                }}
              >
                <span className="min-w-0 flex-1 truncate">{f.path}</span>
              </button>
            ))}
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}

/** The message box's +: what can be added to a message. Attached files are
 * saved where the agent reads them (the open experiment, or with *folder*
 * the agent's own folder); the commands are the ones "/" lists; and with
 * *folder*, one of the agent's own files is named in the message. */
function Add({
  agent,
  attach,
  folder,
  onCommands,
  onFile,
}: {
  agent: AgentState;
  attach: Attachments;
  folder?: AgentFolder;
  onCommands: () => void;
  onFile: (path: string) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [picking, setPicking] = useState(false);
  const canAttach = !!agent.experiment || !!folder;
  return (
    <>
      <Popup
        label="Add to the message"
        className="w-60"
        trigger={(open, toggle) => (
          <button
            className={cn(plain, "px-1.5 text-muted-foreground")}
            aria-label="Add"
            aria-expanded={open}
            onClick={toggle}
          >
            <Plus size={16} />
          </button>
        )}
      >
        {(close) => (
          <div className="flex flex-col">
            <button
              className={ITEM}
              disabled={!canAttach}
              title={
                folder
                  ? "Saved in the agent's own folder"
                  : agent.experiment
                    ? "Saved in the experiment's notes folder"
                    : "Open an experiment to attach files"
              }
              onClick={() => {
                close();
                input.current?.click();
              }}
            >
              <Paperclip size={14} className="shrink-0 text-muted-foreground" />
              Attach files
            </button>
            {folder && (
              <button
                className={ITEM}
                onClick={() => {
                  close();
                  setPicking(true);
                }}
              >
                <FileIcon size={14} className="shrink-0 text-muted-foreground" />
                Select File
              </button>
            )}
            <button
              className={ITEM}
              onClick={() => {
                close();
                onCommands();
              }}
            >
              <Slash size={14} className="shrink-0 text-muted-foreground" />
              Commands
            </button>
          </div>
        )}
      </Popup>
      <input
        ref={input}
        type="file"
        multiple
        accept={TAKEN.join(",")}
        className="hidden"
        onChange={(e) => {
          attach.add(e.target.files ?? []);
          e.target.value = "";
        }}
      />
      {folder && <PickFile folder={folder} open={picking} onOpenChange={setPicking} onPick={onFile} />}
    </>
  );
}

/** Pasted text too long for a message, offered as a Markdown file in notes/. */
function AttachLong({
  text,
  experiment,
  attach,
  done,
}: {
  text: string;
  experiment: boolean;
  attach: Attachments;
  done: () => void;
}) {
  const add = () => {
    const at = new Date();
    const stamp = `${at.toLocaleDateString("sv")}-${at.toTimeString().slice(0, 5).replace(":", "")}`;
    attach.add([new File([text], `pasted-${stamp}.md`, { type: "text/markdown" })]);
    done();
  };
  return (
    <div
      role="alert"
      className="mx-2.5 mt-2 flex flex-wrap items-center gap-2 rounded-md bg-accent px-2.5 py-2 text-[13px]"
    >
      <span className="min-w-0 flex-1">
        Pasted text is over the {LIMIT.toLocaleString()} character limit ({text.length.toLocaleString()} characters).{" "}
        {experiment ? "Attach it as a document instead?" : "Open an experiment to attach it as a document."}
      </span>
      <Button onClick={done}>Cancel</Button>
      {experiment && (
        <Button variant="primary" onClick={add}>
          Attach as document
        </Button>
      )}
    </div>
  );
}

// The composer's commands, listed while the draft is "/" and the start of a name.
export const COMMANDS = [
  { name: "/now", say: "Interrupt the agent's turn so it reads this at once" },
  { name: "/btw", say: "Ask a quick side question; the agent carries on" },
  { name: "/status", say: "Ask where things stand, as a side question" },
  { name: "/note", say: "Keep a note on the record; it doesn't wake the agent" },
  { name: "/level", say: "Set the level: off, watch, assist or drive" },
];
/** Starts the composer with *text* and puts the focus in it, as the quick search does. */
export function compose(text: string) {
  dispatchEvent(new CustomEvent<string>(COMPOSE, { detail: text }));
}
const COMPOSE = "fibsem:compose";
// The command the page does itself rather than send.
const LEVEL = /^\s*\/level(?:\s+(\S*))?\s*$/i;

// How long "Sent" stays beside the Send button.
const SAID_MS = 4000;

export function Composer({
  agent,
  attach,
  onSent,
  level = true,
  folder,
}: {
  agent: AgentState;
  attach: Attachments;
  onSent: () => void;
  /** False for an agent with no instrument, which has no level to set. */
  level?: boolean;
  /** The agent's own folder: attached files go there, so no experiment is needed. */
  folder?: AgentFolder;
}) {
  const [draft, setDraft] = useState("");
  const [said, setSaid] = useState<string | null>(null);
  // A moment's confirmation only: the message itself then shows, marked "Not read
  // yet" until the agent reads it, so the note would only go stale here.
  useEffect(() => {
    if (!said) return;
    const timer = setTimeout(() => setSaid(null), SAID_MS);
    return () => clearTimeout(timer);
  }, [said]);
  // Pasted text that would take the message past LIMIT, waiting to be attached.
  const [long, setLong] = useState<string | null>(null);
  const { act, busy, error, setError } = useAct();
  // Saved files go as lines at the message's end ("Attached notes/plan.md (4.0 KB)").
  const text = [draft.trim(), attach.lines.join("\n")].filter(Boolean).join("\n\n");
  const send = async () => {
    if (!text || attach.uploading) return;
    setSaid(null);
    const level = LEVEL.exec(draft);
    if (level) {
      const name = (level[1] ?? "").toLowerCase();
      if (!name) {
        setError("Say the level: /level off, watch, assist or drive");
        return;
      }
      const set = await act("/app/agent/level", { method: "PUT", body: JSON.stringify({ level: name }) });
      if (set === undefined) return;
      setDraft("");
      setSaid(`Level set to ${name}`);
      return;
    }
    const answer = await act("/app/agent/messages", { method: "POST", body: JSON.stringify({ text }) });
    if (answer === undefined) return;
    setDraft("");
    attach.clear();
    onSent();
    // A /btw side question is answered here without interrupting the agent or joining its conversation.
    const side = /^\s*(\/btw\s+\S|\/status(\s|$))/i.test(text);
    // A /note is kept on the record and wakes the agent for nothing.
    const note = /^\s*\/note\s+\S/i.test(text);
    // A /now message cuts the agent's turn short; any other waits for the turn to end.
    const now = /^\s*\/now(\s|$)/i.test(text);
    setSaid(
      !connected(agent)
        ? "Sent · waiting for an agent"
        : note
          ? "Noted · the agent sees it with its next turn"
          : side
            ? "Sent · a side answer comes here; the agent carries on"
            : now
              ? "Sent · the agent stops its turn to read it"
              : "Sent · the agent reads it when its turn ends",
    );
  };
  // Shown while the draft is "/" and the start of a command's name.
  const commands = /^\/\w*$/.test(draft) ? COMMANDS.filter((c) => c.name.startsWith(draft.toLowerCase())) : [];
  const pick = (name: string) => {
    setDraft(`${name} `);
    document.getElementById("msg")?.focus();
  };
  useEffect(() => {
    const start = (e: Event) => {
      setDraft((e as CustomEvent<string>).detail);
      setSaid(null);
      setError(null);
      document.getElementById("msg")?.focus();
    };
    addEventListener(COMPOSE, start);
    return () => removeEventListener(COMPOSE, start);
  }, [setError]);
  return (
    <div className="relative flex flex-col rounded-md border border-input bg-card">
      {commands.length > 0 && (
        <div
          role="listbox"
          aria-label="Commands"
          className="absolute bottom-full left-0 mb-1 flex flex-col rounded-md border border-input bg-popover py-1 text-[13px] shadow-[0_4px_14px_rgba(0,0,0,0.4)]"
        >
          {commands.map((c) => (
            <button
              key={c.name}
              type="button"
              role="option"
              aria-selected={false}
              className="flex cursor-pointer gap-3 px-3 py-1.5 text-left hover:bg-accent"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => pick(c.name)}
            >
              <span className="font-mono text-foreground">{c.name}</span>
              <span className="text-muted-foreground">{c.say}</span>
            </button>
          ))}
        </div>
      )}
      <AttachedChips attach={attach} />
      {long != null && (
        <AttachLong
          text={long}
          experiment={!!agent.experiment || !!folder}
          attach={attach}
          done={() => setLong(null)}
        />
      )}
      <label htmlFor="msg" className="sr-only">
        Message
      </label>
      <textarea
        id="msg"
        rows={2}
        maxLength={LIMIT}
        placeholder="Message the agent · / for commands"
        value={draft}
        onChange={(e) => {
          setDraft(e.target.value);
          setSaid(null);
          setError(null);
        }}
        onPaste={(e) => {
          const pasted = e.clipboardData.getData("text");
          const el = e.currentTarget;
          if (draft.length - (el.selectionEnd - el.selectionStart) + pasted.length <= LIMIT) return;
          e.preventDefault();
          setLong(pasted);
        }}
        onKeyDown={(e) => {
          // Tab completes the first command listed.
          if (e.key === "Tab" && commands.length > 0) {
            e.preventDefault();
            pick(commands[0].name);
            return;
          }
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            send();
          }
        }}
        className="max-h-[150px] min-h-[52px] resize-none border-0 bg-transparent px-3 py-2.5 font-[inherit] text-foreground outline-none [field-sizing:content]"
      />
      <div className="flex flex-wrap items-center gap-2 px-2 pt-1.5 pb-2">
        <Add
          agent={agent}
          attach={attach}
          folder={folder}
          onCommands={() => pick("/")}
          onFile={(path) => {
            setDraft((was) => (was.trim() ? `${was.trimEnd()} ${path} ` : `${path} `));
            document.getElementById("msg")?.focus();
          }}
        />
        {agent.last_heard_s == null ? <Connect /> : <AgentInfo agent={agent} />}
        {level && <Level agent={agent} act={act} />}
        <span className={cn("min-w-0 truncate text-[12px]", error ? "text-destructive" : "text-muted-foreground")}>
          {error ?? said}
        </span>
        <div className="flex-1" />
        {/* From lg up, Stop is at the bottom of the side column. */}
        <span className="lg:hidden">
          <Stop agent={agent} act={act} />
        </span>
        <Button variant="primary" onClick={send} disabled={!text || attach.uploading || busy}>
          Send
        </Button>
      </div>
    </div>
  );
}
