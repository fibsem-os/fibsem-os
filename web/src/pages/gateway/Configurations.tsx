import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { MoreHorizontal, X } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { MENU_ITEM, MenuAt } from "@/components/ui/menu";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { FIELD } from "@/pages/gateway/AgentCard";
import { ParametersTab, type Values } from "@/pages/gateway/ConfigurationParameters";
import { type FmDescribed, type FmDraft, FmTab, fmBody, fmDraftOf, fmMissing } from "@/pages/gateway/ConfigurationFm";
import { SceneTab } from "@/pages/gateway/ConfigurationScene";
import type { GatewayState } from "@/pages/Gateway";
import { Dot } from "@/pages/hub/Sidebar";
import { Tabs } from "@/components/ui/tabs";

/** A device computer as the window edits it: reached through an SSH tunnel
 * (`tunnel` is user@host) or directly at `address`. */
interface Computer {
  key: string;
  address: string;
  port: number | string;
  tunnel: string | null;
}

interface Device {
  name: string;
  type: string;
  on: boolean;
  served_from: string | null;
}

interface Draft {
  microscope: { ip_address: string; manufacturer: string };
  computers: Computer[];
  devices: Device[];
  parameters: Values;
  scene: Values;
  fm: FmDraft | null;
}

interface Described extends Omit<Draft, "fm"> {
  path: string;
  microscope: Draft["microscope"] & { simulator: boolean };
  manufacturers: string[];
  device_types: string[];
  scene_choices: Record<string, string[]>;
  fm: FmDescribed | null;
  editable: string | null;
}

interface Tested {
  ok: boolean | null;
  detail: string;
}

const KINDS: Record<string, string> = {
  beam: "Beam",
  stage: "Stage",
  chamber: "Chamber",
  manipulator: "Manipulator",
  fm: "Fluorescence microscope",
  sample_loader: "Sample loader",
  gis: "Gas injection",
  sputter_coater: "Sputter coater",
};
const kind = (type: string) => KINDS[type] ?? type;
const HERE = "this microscope";

const draftOf = (d: Described): Draft => ({
  microscope: {
    ip_address: d.microscope.ip_address ?? "",
    manufacturer: d.microscope.manufacturer ?? "",
  },
  computers: d.computers.map(({ key, address, port, tunnel }) => ({ key, address, port, tunnel })),
  devices: d.devices.map(({ name, type, on, served_from }) => ({ name, type, on, served_from })),
  parameters: { ...d.parameters },
  scene: { ...d.scene },
  fm: d.fm ? fmDraftOf(d.fm) : null,
});

const computerName = (c: Computer) => c.tunnel || `${c.address}:${c.port}`;
const at = (name: string) => `/gateway/configurations/${encodeURIComponent(name)}`;

/** "Edit configurations": the saved configurations, and one at a time its
 * microscope, device computers and devices. */
export function ConfigurationsLink({ state, shown }: { state: GatewayState; shown: string }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        className="cursor-pointer border-0 bg-transparent p-0 text-[13px] text-primary hover:underline"
        onClick={() => setOpen(true)}
      >
        Edit configurations
      </button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent title="Configurations" className="w-[min(1040px,calc(100vw-32px))]">
          {open && <Configurations state={state} first={shown} />}
        </DialogContent>
      </Dialog>
    </>
  );
}

function Configurations({ state, first }: { state: GatewayState; first: string }) {
  const [selected, setSelected] = useState(first || state.configurations[0]?.name || "");
  const [draft, setDraft] = useState<Draft | null>(null);
  const [leaving, setLeaving] = useState<string | null>(null);
  const read = useQuery({
    queryKey: ["gateway/configurations", selected],
    queryFn: () => api<Described>(at(selected)),
    enabled: !!selected,
  });
  useEffect(() => setDraft(read.data ? draftOf(read.data) : null), [read.data]);
  const dirty = !!read.data && !!draft && JSON.stringify(draft) !== JSON.stringify(draftOf(read.data));
  const pick = (name: string) => (dirty && name !== selected ? setLeaving(name) : setSelected(name));
  return (
    <div className="flex min-h-[520px] min-w-0 flex-col md:flex-row">
      <List state={state} selected={selected} pick={pick} picked={setSelected} />
      <div className="flex min-w-0 flex-1 flex-col border-t border-border md:border-t-0 md:border-l">
        {read.error && <p className="m-0 p-4 text-[13px] text-destructive">{(read.error as Error).message}</p>}
        {read.data && draft && (
          <Editor
            key={selected}
            name={selected}
            described={read.data}
            draft={draft}
            setDraft={setDraft}
            dirty={dirty}
            leaving={leaving}
            leave={(go) => {
              if (go && leaving) setSelected(leaving);
              setLeaving(null);
            }}
          />
        )}
      </div>
    </div>
  );
}

type Asked = { act: "rename" | "duplicate" | "remove"; name: string } | { act: "add" } | null;

/** The saved configurations; each row's menu (right click, or …) renames,
 * duplicates, makes it the default or takes it off the list. */
function List({
  state,
  selected,
  pick,
  picked,
}: {
  state: GatewayState;
  selected: string;
  pick: (name: string) => void;
  picked: (name: string) => void;
}) {
  const client = useQueryClient();
  const [menu, setMenu] = useState<{ name: string; x: number; y: number } | null>(null);
  const [asked, setAsked] = useState<Asked>(null);
  const [text, setText] = useState("");
  const act = useMutation({
    mutationFn: ({ path, method, body }: { path: string; method?: string; body?: unknown }) =>
      api<GatewayState>(path, { method: method ?? "POST", body: JSON.stringify(body ?? {}) }),
    onSuccess: (answer) => {
      client.setQueryData(["gateway"], answer);
      client.invalidateQueries({ queryKey: ["gateway/configurations"] });
      setAsked(null);
    },
  });
  const ask = (next: Asked, value = "") => {
    act.reset();
    setText(value);
    setAsked(next);
    setMenu(null);
  };
  const submit = () => {
    if (!asked) return;
    const to = text.trim();
    if (asked.act === "add") act.mutate({ path: "/gateway/configurations", body: { path: to } });
    else if (asked.act === "remove")
      act.mutate(
        { path: at(asked.name), method: "DELETE" },
        {
          onSuccess: (answer) =>
            asked.name === selected && picked(answer.configurations.find((c) => c.default)?.name ?? ""),
        },
      );
    else
      act.mutate(
        { path: `${at(asked.name)}/${asked.act}`, body: { to } },
        { onSuccess: () => (asked.act === "duplicate" ? pick(to) : asked.name === selected && picked(to)) },
      );
  };
  return (
    <div className="flex w-full shrink-0 flex-col gap-0.5 p-3 md:w-[240px]">
      {state.configurations.map((c) => (
        <div key={c.name} className="flex flex-col">
          <div
            className={cn(
              "group flex items-center gap-2 rounded px-2.5 py-2 text-[13px]",
              c.name === selected ? "bg-accent font-medium" : "hover:bg-accent/60",
            )}
            onContextMenu={(event) => {
              event.preventDefault();
              setMenu({ name: c.name, x: event.clientX, y: event.clientY });
            }}
          >
            <button
              className="min-w-0 flex-1 cursor-pointer break-words border-0 bg-transparent p-0 text-left text-foreground"
              onClick={() => pick(c.name)}
            >
              {c.name}
            </button>
            {c.default && (
              <span className="rounded-full border border-input px-1.5 text-[11px] text-muted-foreground">default</span>
            )}
            <button
              aria-label={`More for ${c.name}`}
              aria-haspopup="menu"
              className="cursor-pointer rounded border-0 bg-transparent p-0.5 text-muted-foreground opacity-0 group-hover:opacity-100 focus:opacity-100 hover:text-foreground"
              onClick={(event) => {
                const box = event.currentTarget.getBoundingClientRect();
                setMenu({ name: c.name, x: box.right + 4, y: box.top });
              }}
            >
              <MoreHorizontal size={14} />
            </button>
          </div>
          {asked && asked.act !== "add" && asked.name === c.name && (
            <Ask
              words={asked.act === "rename" ? "New name" : asked.act === "duplicate" ? "Name of the copy" : null}
              text={text}
              setText={setText}
              go={asked.act === "remove" ? "Remove" : asked.act === "rename" ? "Rename" : "Duplicate"}
              note={asked.act === "remove" ? `Take ${c.name} off the list? Its file stays on disk.` : null}
              busy={act.isPending}
              submit={submit}
              cancel={() => setAsked(null)}
            />
          )}
        </div>
      ))}
      {asked?.act === "add" ? (
        <Ask
          words="Path of a configuration file on this computer"
          text={text}
          setText={setText}
          go="Add"
          note={null}
          busy={act.isPending}
          submit={submit}
          cancel={() => setAsked(null)}
        />
      ) : (
        <Button className="mt-2 self-start" onClick={() => ask({ act: "add" })}>
          New from a file…
        </Button>
      )}
      {act.error && <p className="m-0 pt-1 text-xs text-destructive">{(act.error as Error).message}</p>}
      {menu && (
        <MenuAt at={menu} onClose={() => setMenu(null)} height={170}>
          <button
            role="menuitem"
            className={MENU_ITEM}
            onClick={() => ask({ act: "rename", name: menu.name }, menu.name)}
          >
            Rename
          </button>
          <button
            role="menuitem"
            className={MENU_ITEM}
            onClick={() => ask({ act: "duplicate", name: menu.name }, `${menu.name} copy`)}
          >
            Duplicate
          </button>
          <button
            role="menuitem"
            className={MENU_ITEM}
            onClick={() => {
              setMenu(null);
              act.mutate({ path: `${at(menu.name)}/default` });
            }}
          >
            Make default
          </button>
          <button
            role="menuitem"
            className={cn(MENU_ITEM, "text-destructive")}
            onClick={() => ask({ act: "remove", name: menu.name })}
          >
            Remove from the list
          </button>
          <span className="px-2.5 pb-1 text-[11px] text-muted-foreground">Keeps the file on disk</span>
        </MenuAt>
      )}
    </div>
  );
}

function Ask({
  words,
  text,
  setText,
  go,
  note,
  busy,
  submit,
  cancel,
}: {
  words: string | null;
  text: string;
  setText: (text: string) => void;
  go: string;
  note: string | null;
  busy: boolean;
  submit: () => void;
  cancel: () => void;
}) {
  return (
    <form
      className="flex flex-col gap-1.5 px-2.5 py-2"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      {note && <span className="text-xs text-muted-foreground">{note}</span>}
      {words && (
        <input
          autoFocus
          aria-label={words}
          placeholder={words}
          value={text}
          onChange={(e) => setText(e.target.value)}
          className={FIELD}
        />
      )}
      <span className="flex gap-2">
        <Button
          type="submit"
          variant={go === "Remove" ? "danger" : "primary"}
          disabled={busy || (!!words && !text.trim())}
        >
          {go}
        </Button>
        <Button type="button" variant="ghost" onClick={cancel}>
          Cancel
        </Button>
      </span>
    </form>
  );
}

type Tab = "connection" | "devices" | "parameters" | "fm" | "scene";
const TABS: Record<Tab, string> = {
  connection: "Connection",
  devices: "Devices",
  parameters: "Parameters",
  fm: "Fluorescence microscope",
  scene: "Scene",
};

function Editor({
  name,
  described,
  draft,
  setDraft,
  dirty,
  leaving,
  leave,
}: {
  name: string;
  described: Described;
  draft: Draft;
  setDraft: (draft: Draft) => void;
  dirty: boolean;
  leaving: string | null;
  leave: (go: boolean) => void;
}) {
  const client = useQueryClient();
  const [picked, setTab] = useState<Tab>("connection");
  // A configuration that isn't a simulator has no Scene, one without an FM no FM tab.
  const shows = (t: Tab) => (t !== "scene" || described.microscope.simulator) && (t !== "fm" || !!described.fm);
  const tab = shows(picked) ? picked : "connection";
  const fmBefore = described.fm ? fmDraftOf(described.fm) : null;
  const fmLacks = draft.fm ? fmMissing(draft.fm) : [];
  const save = useMutation({
    mutationFn: () =>
      api<Described>(at(name), {
        method: "PUT",
        body: JSON.stringify({ ...draft, fm: draft.fm && fmBefore ? fmBody(draft.fm, fmBefore) : null }),
      }),
    onSuccess: (answer) => {
      client.setQueryData(["gateway/configurations", name], answer);
      client.invalidateQueries({ queryKey: ["gateway"] });
    },
  });
  const locked = described.editable;
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-auto p-4">
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <span className="text-[15px] font-semibold">{name}</span>
          <span className="min-w-0 break-all text-[13px] text-muted-foreground">
            {described.path}
            {described.microscope.simulator && " · simulator"}
          </span>
        </div>
        <Tabs
          items={(Object.keys(TABS) as Tab[]).filter(shows).map((t) => [t, TABS[t]] as const)}
          value={tab}
          onChange={setTab}
          rule
        />
        {locked && <p className="m-0 text-[13px] text-destructive">{locked}</p>}
        <fieldset disabled={!!locked} className="m-0 min-w-0 border-0 p-0">
          {tab === "connection" ? (
            <ConnectionTab name={name} described={described} draft={draft} setDraft={setDraft} />
          ) : tab === "devices" ? (
            <DevicesTab described={described} draft={draft} setDraft={setDraft} />
          ) : tab === "parameters" ? (
            <ParametersTab
              name={name}
              values={draft.parameters}
              setValues={(parameters) => setDraft({ ...draft, parameters })}
            />
          ) : tab === "fm" && described.fm && draft.fm ? (
            <FmTab
              described={described.fm}
              fm={draft.fm}
              setFm={(fm) => setDraft({ ...draft, fm })}
              parameters={draft.parameters}
              setParameters={(parameters) => setDraft({ ...draft, parameters })}
            />
          ) : (
            <SceneTab
              values={draft.scene}
              choices={described.scene_choices}
              setValues={(scene) => setDraft({ ...draft, scene })}
            />
          )}
        </fieldset>
      </div>
      <div className="flex flex-wrap items-center gap-3 border-t border-border px-4 py-3">
        {leaving ? (
          <>
            <span className="text-[13px] text-foreground">{name} has changes that aren't saved.</span>
            <Button variant="danger" onClick={() => leave(true)}>
              Discard them
            </Button>
            <Button variant="ghost" onClick={() => leave(false)}>
              Keep editing
            </Button>
          </>
        ) : (
          <>
            <span className="text-[13px] text-muted-foreground">Applies the next time the app starts.</span>
            {save.error && <span className="text-[13px] text-destructive">{(save.error as Error).message}</span>}
            <Button
              variant="primary"
              className="ml-auto"
              disabled={!dirty || !!locked || save.isPending || fmLacks.length > 0}
              title={fmLacks.length ? "The FM tab is missing a value it needs" : undefined}
              onClick={() => save.mutate()}
            >
              Save
            </Button>
          </>
        )}
      </div>
    </div>
  );
}

const ROW =
  "grid grid-cols-[12px_minmax(0,1fr)] items-center gap-x-3 gap-y-1.5 border-t border-border py-2 sm:grid-cols-[12px_120px_minmax(0,1.4fr)_minmax(0,1fr)_minmax(0,1fr)]";

function Result({ tested }: { tested?: Tested }) {
  return (
    <span className="col-start-2 text-[13px] text-muted-foreground sm:col-start-auto">
      {tested ? tested.detail : "not tried"}
    </span>
  );
}

const tone = (tested?: Tested) => (!tested || tested.ok === null ? "off" : tested.ok ? "ok" : "bad");

/** Where the microscope is, and each device computer and how it is reached. */
function ConnectionTab({
  name,
  described,
  draft,
  setDraft,
}: {
  name: string;
  described: Described;
  draft: Draft;
  setDraft: (draft: Draft) => void;
}) {
  const [added, setAdded] = useState(0);
  const test = useMutation({
    mutationFn: () =>
      api<{ microscope: Tested; computers: Record<string, Tested> }>(`${at(name)}/test`, {
        method: "POST",
        body: JSON.stringify(draft),
      }),
  });
  const results = test.data;
  const microscope = (change: Partial<Draft["microscope"]>) =>
    setDraft({ ...draft, microscope: { ...draft.microscope, ...change } });
  const computer = (key: string, change: Partial<Computer>) =>
    setDraft({ ...draft, computers: draft.computers.map((c) => (c.key === key ? { ...c, ...change } : c)) });
  const serving = (key: string) => draft.devices.filter((d) => d.served_from === key).map((d) => d.name);
  return (
    <div className="flex flex-col pt-1">
      <Heading>Microscope</Heading>
      <div className={ROW}>
        <Dot colour={tone(results?.microscope)} />
        <span className="font-medium">Microscope</span>
        <input
          aria-label="Microscope address"
          value={draft.microscope.ip_address}
          onChange={(e) => microscope({ ip_address: e.target.value })}
          className={cn(FIELD, "col-start-2 sm:col-start-auto")}
        />
        <select
          aria-label="Kind of microscope"
          value={draft.microscope.manufacturer}
          onChange={(e) => microscope({ manufacturer: e.target.value })}
          className={cn(FIELD, "col-start-2 sm:col-start-auto")}
        >
          {!described.manufacturers.includes(draft.microscope.manufacturer) && (
            <option value={draft.microscope.manufacturer}>{draft.microscope.manufacturer || "not set"}</option>
          )}
          {described.manufacturers.map((m) => (
            <option key={m} value={m}>
              {m === "Demo" ? "simulator" : m}
            </option>
          ))}
        </select>
        <Result tested={results?.microscope} />
      </div>
      <Heading>Device computers</Heading>
      {draft.computers.length === 0 && (
        <p className="m-0 border-t border-border py-2 text-[13px] text-muted-foreground">
          None: every device is this microscope's.
        </p>
      )}
      {draft.computers.map((c) => {
        const serves = serving(c.key);
        return (
          <div key={c.key} className={ROW}>
            <Dot colour={tone(results?.computers[c.key])} />
            <span className="min-w-0 truncate font-medium" title={serves.join(", ")}>
              {serves.length ? serves.join(", ") : "not used yet"}
            </span>
            <span className="col-start-2 flex min-w-0 gap-2 sm:col-start-auto">
              <input
                aria-label={c.tunnel !== null ? "user@host" : "Address"}
                placeholder={c.tunnel !== null ? "user@host" : "Address"}
                value={c.tunnel ?? c.address}
                onChange={(e) =>
                  computer(c.key, c.tunnel !== null ? { tunnel: e.target.value } : { address: e.target.value })
                }
                className={cn(FIELD, "min-w-0 flex-1")}
              />
              <input
                aria-label="Port"
                value={c.port}
                onChange={(e) => computer(c.key, { port: e.target.value })}
                className={cn(FIELD, "w-[72px]")}
              />
            </span>
            <select
              aria-label="How it is reached"
              value={c.tunnel !== null ? "tunnel" : "direct"}
              onChange={(e) =>
                computer(
                  c.key,
                  e.target.value === "tunnel" ? { tunnel: "", address: "127.0.0.1" } : { tunnel: null, address: "" },
                )
              }
              className={cn(FIELD, "col-start-2 sm:col-start-auto")}
            >
              <option value="tunnel">SSH tunnel</option>
              <option value="direct">Direct link</option>
            </select>
            <span className="col-start-2 flex items-center justify-between gap-2 sm:col-start-auto">
              <Result tested={results?.computers[c.key]} />
              {serves.length === 0 && (
                <button
                  aria-label="Remove this computer"
                  className="cursor-pointer border-0 bg-transparent p-0.5 text-muted-foreground hover:text-foreground"
                  onClick={() => setDraft({ ...draft, computers: draft.computers.filter((o) => o.key !== c.key) })}
                >
                  <X size={14} />
                </button>
              )}
            </span>
          </div>
        );
      })}
      {draft.computers.some((c) => serving(c.key).length === 0) && (
        <p className="m-0 text-xs text-muted-foreground">
          A computer that serves no device isn't kept: pick it for a device on the Devices tab.
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2 pt-3">
        <button
          className="cursor-pointer border-0 bg-transparent p-0 text-[13px] text-primary hover:underline"
          onClick={() => {
            setAdded(added + 1);
            setDraft({
              ...draft,
              computers: [
                ...draft.computers,
                { key: `new-${added + 1}`, address: "127.0.0.1", port: 8765, tunnel: "" },
              ],
            });
          }}
        >
          + Add a device computer
        </button>
        <span className="flex items-center gap-2">
          {test.error && <span className="text-[13px] text-destructive">{(test.error as Error).message}</span>}
          <Button disabled={test.isPending} onClick={() => test.mutate()}>
            {test.isPending ? "Testing…" : "Test connections"}
          </Button>
        </span>
      </div>
    </div>
  );
}

function Heading({ children }: { children: ReactNode }) {
  return <h3 className="m-0 pt-3 pb-1.5 text-[13px] font-semibold">{children}</h3>;
}

/** The configuration's devices: each on or off, and which computer serves it. */
function DevicesTab({
  described,
  draft,
  setDraft,
}: {
  described: Described;
  draft: Draft;
  setDraft: (draft: Draft) => void;
}) {
  const [adding, setAdding] = useState<{ type: string; name: string } | null>(null);
  const device = (name: string, change: Partial<Device>) =>
    setDraft({ ...draft, devices: draft.devices.map((d) => (d.name === name ? { ...d, ...change } : d)) });
  const taken = new Set(draft.devices.map((d) => d.name));
  const valid = adding && /^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(adding.name) && !taken.has(adding.name);
  return (
    <div className="flex flex-col pt-1">
      <div className="grid grid-cols-[32px_minmax(0,1fr)_minmax(0,1.2fr)] items-center gap-x-3 text-[13px] sm:grid-cols-[32px_minmax(0,1.2fr)_minmax(0,1.4fr)_minmax(0,1.6fr)]">
        <span className="py-1.5 text-muted-foreground">On</span>
        <span className="py-1.5 text-muted-foreground">Device</span>
        <span className="hidden py-1.5 text-muted-foreground sm:block">Kind</span>
        <span className="py-1.5 text-muted-foreground">Served from</span>
        {draft.devices.map((d) => (
          <DeviceRow key={d.name} d={d} computers={draft.computers} change={(c) => device(d.name, c)} />
        ))}
      </div>
      {adding ? (
        <form
          className="flex flex-wrap items-center gap-2 pt-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (!valid) return;
            setDraft({ ...draft, devices: [...draft.devices, { ...adding, on: true, served_from: null }] });
            setAdding(null);
          }}
        >
          <select
            aria-label="Kind"
            value={adding.type}
            onChange={(e) =>
              setAdding({ type: e.target.value, name: taken.has(e.target.value) ? adding.name : e.target.value })
            }
            className={FIELD}
          >
            {described.device_types.map((t) => (
              <option key={t} value={t}>
                {kind(t)}
              </option>
            ))}
          </select>
          <input
            aria-label="Name"
            value={adding.name}
            onChange={(e) => setAdding({ ...adding, name: e.target.value })}
            className={FIELD}
          />
          <Button type="submit" variant="primary" disabled={!valid}>
            Add
          </Button>
          <Button type="button" variant="ghost" onClick={() => setAdding(null)}>
            Cancel
          </Button>
          {adding.name && !valid && (
            <span className="text-xs text-muted-foreground">
              {taken.has(adding.name) ? "That name is taken." : "Letters, digits, - and _, starting with a letter."}
            </span>
          )}
        </form>
      ) : (
        <button
          className="mt-3 cursor-pointer self-start border-0 bg-transparent p-0 text-[13px] text-primary hover:underline"
          onClick={() => {
            const type = described.device_types.find((t) => !taken.has(t)) ?? described.device_types[0];
            setAdding({ type, name: taken.has(type) ? "" : type });
          }}
        >
          + Add a device
        </button>
      )}
    </div>
  );
}

function DeviceRow({
  d,
  computers,
  change,
}: {
  d: Device;
  computers: Computer[];
  change: (change: Partial<Device>) => void;
}) {
  const cell = "border-t border-border py-1.5";
  return (
    <>
      <span className={cell}>
        <input
          type="checkbox"
          aria-label={`${d.name} on`}
          checked={d.on}
          onChange={(e) => change({ on: e.target.checked })}
        />
      </span>
      <span className={cn(cell, "min-w-0 truncate font-medium")}>{d.name}</span>
      <span className={cn(cell, "hidden text-muted-foreground sm:block")}>{kind(d.type)}</span>
      <span className={cell}>
        <select
          aria-label={`${d.name} served from`}
          value={d.served_from ?? ""}
          onChange={(e) => change({ served_from: e.target.value || null })}
          className={cn(FIELD, "w-full")}
        >
          <option value="">{HERE}</option>
          {computers.map((c) => (
            <option key={c.key} value={c.key}>
              {computerName(c)}
            </option>
          ))}
        </select>
      </span>
    </>
  );
}
