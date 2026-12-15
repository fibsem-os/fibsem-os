import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { X } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Hint } from "@/components/ui/hint";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Field, FIELD } from "@/pages/gateway/AgentCard";
import { FolderPicker } from "@/pages/hub/FolderPicker";

/** What an agent on the hub computer is given beyond its own folder, as its
 * session's record has it (`fibsem.hub.agent_settings`). */
export interface Given {
  /** Its data folders, and whether it may also write each. */
  folders?: { path: string; write: boolean }[];
  /** One folder, as a start before several had it. */
  folder?: string;
  connectors?: string[];
  code?: boolean;
  network?: boolean;
  sites?: string[];
  /** Whether the folder is one the agent may also write. */
  write?: boolean;
}

/** The Hub's settings for it: the two lists, the usable connectors, whether
 * this hub computer has a sandbox, and what the start form offers. */
export interface AgentSettings {
  /** Whether the start form offers a data folder and connectors. */
  offered: boolean;
  /** Whether it offers code execution, and so network access. */
  code_offered: boolean;
  data_folders: string[];
  /** The data folders an agent may also write. */
  writable_folders: string[];
  allowed_sites: string[];
  connectors: string[];
  code_mode: boolean;
  at_this_pc: boolean;
}

const KEY = ["hub/agent-settings"];
export const useAgentSettings = () =>
  useQuery({ queryKey: KEY, queryFn: () => api<AgentSettings>("/hub/agent-settings"), staleTime: 10_000 });

/** The data folders *given* names, the start's one first. */
export function givenFolders(given: Given | null | undefined): { path: string; write: boolean }[] {
  if (!given) return [];
  return [...(given.folder ? [{ path: given.folder, write: !!given.write }] : []), ...(given.folders ?? [])];
}

/** *given* in a few words, for a row or a page's header. */
export function givenWords(given: Given | null | undefined): string[] {
  if (!given) return [];
  return [
    given.code && (given.network ? "runs code, sandboxed, with network" : "runs code, sandboxed"),
    ...givenFolders(given).map((f) => `${f.write ? "reads and writes" : "reads"} ${f.path}`),
    given.connectors?.length && `connectors: ${given.connectors.join(", ")}`,
  ].filter((words): words is string => !!words);
}

function Tick({
  on,
  onChange,
  disabled,
  children,
  hint,
  quiet,
}: {
  on: boolean;
  onChange: (on: boolean) => void;
  disabled?: boolean;
  children: string;
  hint?: string;
  /** The hint on hover over the tick itself, with no icon: in a form. */
  quiet?: boolean;
}) {
  return (
    <span className="flex items-center gap-1.5 text-[13px] text-foreground">
      <label
        title={quiet ? hint : undefined}
        className={cn("flex items-center gap-1.5", disabled ? "opacity-60" : "cursor-pointer")}
      >
        <input
          type="checkbox"
          className="m-0 accent-[var(--primary)]"
          checked={on}
          disabled={disabled}
          onChange={(event) => onChange(event.target.checked)}
        />
        {children}
      </label>
      {hint && !quiet && <Hint>{hint}</Hint>}
    </span>
  );
}

/** The start form's Folder, Connectors, Allow Code Execution and Allow Network Access, for an agent
 * that runs on the hub computer. Nothing until the hub computer has switched them on. */
export function GivenFields({ value, onChange }: { value: Given; onChange: (value: Given) => void }) {
  const settings = useAgentSettings();
  const s = settings.data;
  if (!s || !(s.offered || s.code_offered)) return null;
  const connectors = value.connectors ?? [];
  return (
    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
      {s.offered && (
        <Field
          label={
            <span title="One data folder on the hub computer the agent is given, from the folders listed in the Hub's Settings. It reads it, and writes there only if the Hub's Settings say that folder may be written. What it makes otherwise stays in its own work folder, in its session.">
              Folder
            </span>
          }
        >
          <select
            value={value.folder ?? ""}
            onChange={(event) => onChange({ ...value, folder: event.target.value || undefined })}
            className={FIELD}
          >
            <option value="">None</option>
            {s.data_folders.map((folder) => (
              <option key={folder} value={folder}>
                {folder} ({s.writable_folders.includes(folder) ? "write allowed" : "read only"})
              </option>
            ))}
          </select>
        </Field>
      )}
      {s.offered && (
        <div className="flex flex-col gap-1 text-xs text-muted-foreground sm:col-span-2">
          <span title="Which of this Hub's connectors the agent may use. Their tokens stay in the hub computer's key store and are never shown to the agent or on this page.">
            Connectors
          </span>
          <div className="flex min-h-[31px] flex-wrap items-center gap-x-4 gap-y-1">
            {s.connectors.length === 0 && <span className="text-[13px]">None set up on this hub computer.</span>}
            {s.connectors.map((name) => (
              <Tick
                key={name}
                on={connectors.includes(name)}
                onChange={(on) =>
                  onChange({
                    ...value,
                    connectors: on ? [...connectors, name] : connectors.filter((c) => c !== name),
                  })
                }
              >
                {name}
              </Tick>
            ))}
          </div>
        </div>
      )}
      {s.code_offered && (
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 sm:col-span-3">
          <Tick
            quiet
            on={!!value.code}
            disabled={!s.code_mode}
            onChange={(code) => onChange({ ...value, code, network: code && value.network })}
            hint={
              s.code_mode
                ? "The agent writes and runs its own code on the hub computer, always inside the sandbox: it writes only in its own work folder. There is no unsandboxed choice."
                : "Code execution needs the sandbox, which Windows doesn't have: the hub computer must run macOS or Linux."
            }
          >
            Allow Code Execution
          </Tick>
          <Tick
            quiet
            on={!!value.network}
            disabled={!value.code || s.allowed_sites.length === 0}
            onChange={(network) => onChange({ ...value, network })}
            hint={
              s.allowed_sites.length
                ? `Off, the sandbox has no network. Ticked, its code reaches the Hub's allowed sites and nothing else, never a local address: ${s.allowed_sites.join(", ")}.`
                : "No site is allowed yet. The allowed sites are listed in the Hub's Settings, at the hub computer."
            }
          >
            Allow Network Access
          </Tick>
        </div>
      )}
    </div>
  );
}

/** One of the two lists: its entries, each with a remove, and a box to add one. */
function Listed({
  label,
  hint,
  entries,
  placeholder,
  here,
  busy,
  onSave,
  ticked,
  folders,
}: {
  label: string;
  hint: string;
  entries: string[];
  placeholder: string;
  here: boolean;
  busy: boolean;
  onSave: (entries: string[], done: () => void) => void;
  /** A tick beside each entry: its label, which entries have it, and its change. */
  ticked?: { label: string; hint: string; on: string[]; onChange: (entry: string, on: boolean) => void };
  /** Entries are picked with the folder picker, not typed. */
  folders?: boolean;
}) {
  const [typed, setTyped] = useState("");
  const add = () => typed.trim() && onSave([...entries, typed.trim()], () => setTyped(""));
  return (
    <div className="flex flex-col gap-1.5 border-t border-border pt-2.5 text-[13px]">
      <span className="flex items-center gap-1.5">
        {label}
        <Hint>{hint}</Hint>
        {folders && (
          <span className="ml-auto">
            <FolderPicker
              listed={entries}
              disabled={!here || busy}
              onAdd={(folder) => onSave([...entries, folder], () => undefined)}
            />
          </span>
        )}
      </span>
      {entries.length === 0 && <span className="text-muted-foreground">None listed.</span>}
      {entries.map((entry) => (
        <span key={entry} className="flex items-center gap-2">
          <span className="min-w-0 flex-1 break-all font-mono text-xs">{entry}</span>
          {ticked && (
            <Tick
              quiet
              hint={ticked.hint}
              on={ticked.on.includes(entry)}
              disabled={!here || busy}
              onChange={(on) => ticked.onChange(entry, on)}
            >
              {ticked.label}
            </Tick>
          )}
          <Button
            variant="ghost"
            aria-label={`Remove ${entry}`}
            disabled={!here || busy}
            onClick={() =>
              onSave(
                entries.filter((e) => e !== entry),
                () => undefined,
              )
            }
          >
            <X size={13} />
          </Button>
        </span>
      ))}
      {!folders && (
        <div className="flex items-center gap-2.5">
          <input
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
            onKeyDown={(event) => event.key === "Enter" && add()}
            placeholder={placeholder}
            aria-label={label}
            disabled={!here}
            className={cn(FIELD, "min-w-0 flex-1")}
          />
          <Button disabled={!here || busy || !typed.trim()} onClick={add}>
            Add
          </Button>
        </div>
      )}
    </div>
  );
}

/** The Hub's settings for what an agent on this hub computer may be given: changed
 * only at the hub computer, on the Hub's own page, or from an admin browser. */
/** What an agent on this hub computer may be given, as a part of the Agents card. */
export function AgentSettingsPart() {
  const client = useQueryClient();
  const settings = useAgentSettings();
  const save = useMutation({
    mutationFn: (
      body: Partial<{
        offered: boolean;
        code_offered: boolean;
        data_folders: string[];
        writable_folders: string[];
        allowed_sites: string[];
      }>,
    ) => api<AgentSettings>("/hub/agent-settings", { method: "PUT", body: JSON.stringify(body) }),
    onSuccess: () => client.invalidateQueries({ queryKey: KEY }),
  });
  const s = settings.data;
  if (!s) return null;
  const here = s.at_this_pc;
  return (
    <div className="flex flex-col gap-2.5 border-t border-border pt-2.5">
      <Tick
        on={s.offered}
        disabled={!here || save.isPending}
        onChange={(offered) => save.mutate({ offered })}
        hint="When on, the start form offers a data folder from the list below, and the connectors. When off, an agent gets neither."
      >
        Offer data folders and connectors
      </Tick>
      <Tick
        on={s.code_offered}
        disabled={!here || save.isPending || !s.code_mode}
        onChange={(code_offered) => save.mutate({ code_offered })}
        hint="When on, the start form offers code execution in the sandbox, and network access to the allowed sites below. Switch it on once the sandbox has been tried on this computer."
      >
        Offer code execution
      </Tick>
      {!s.code_mode && (
        <p className="m-0 text-[13px] text-muted-foreground">
          Code execution needs the sandbox, which Windows doesn't have. A folder and connectors can still be given.
        </p>
      )}
      <Listed
        label="Data folders"
        hint="The folders on this hub computer an agent may be given, one per start. An agent reads the folder and never writes there, unless Allow Write is ticked for it: then it may also change and remove what is in it."
        entries={s.data_folders}
        placeholder="/data/papers"
        folders
        here={here}
        busy={save.isPending}
        onSave={(data_folders, done) => save.mutate({ data_folders }, { onSuccess: done })}
        ticked={{
          label: "Allow Write",
          hint: "Off, an agent given this folder reads it and nothing more. Ticked, it may also write, change and remove files in it.",
          on: s.writable_folders,
          onChange: (folder, on) =>
            save.mutate({
              writable_folders: on ? [...s.writable_folders, folder] : s.writable_folders.filter((f) => f !== folder),
            }),
        }}
      />
      <Listed
        label="Allowed sites"
        hint="The sites the code sandbox may reach when Allow Network Access is ticked, by host name. Only the name is checked, not where it leads. A local address is never allowed."
        entries={s.allowed_sites}
        placeholder="pypi.org"
        here={here}
        busy={save.isPending}
        onSave={(allowed_sites, done) => save.mutate({ allowed_sites }, { onSuccess: done })}
      />
      {save.error && <p className="m-0 text-[13px] text-destructive">{(save.error as Error).message}</p>}
    </div>
  );
}
