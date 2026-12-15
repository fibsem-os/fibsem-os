import {
  keepPreviousData,
  QueryClient,
  QueryClientProvider,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import { Check, ListFilter, Lock, Minus, Plus, Square, Trash2, X } from "lucide-react";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardTitle, Facts } from "@/components/ui/card";
import { Hint } from "@/components/ui/hint";
import { Popup } from "@/components/ui/popup";
import { Choice } from "@/pages/Events";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { api, ApiError, ownApi, ReachedProvider, useApi } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import { plain } from "@/lib/markdown";
import {
  AgentCard,
  Field,
  FIELD,
  LastSession,
  notReady,
  type Session,
  StartForm,
  type AgentState,
  title,
} from "@/pages/gateway/AgentCard";
import { History } from "@/pages/gateway/History";
import { SetupAt } from "@/pages/agent/Connectors";
import { AppCard, type DeviceServerState, type GatewayState } from "@/pages/Gateway";
import { keyOf } from "@/pages/gateway/RemotePair";
import { AgentSettingsPart, type Given, GivenFields } from "@/pages/hub/Given";
import { HubSessions } from "@/pages/hub/Sessions";
import { agentPagePath, type Ask, askedOfHub, type Go, hubPath, type Tab } from "@/pages/hub/paths";
import {
  type Colour,
  colour,
  Dot,
  type HubPcAgent,
  type HubPcAgents,
  type HubState,
  HubSidebar,
  type Instrument,
  instrumentLine,
  NO_INSTRUMENT,
  type Piece,
  UNWELL,
  useHubAgents,
} from "@/pages/hub/Sidebar";
import { Customise } from "@/pages/gateway/Customise";
import { KeyRow, type Secret } from "@/pages/gateway/Settings";
import { Connections } from "@/shell/Settings";
import { Tabs } from "@/components/ui/tabs";
import { Reading } from "@/components/ui/status";

/** One step of a test of how an instrument is reached: ok, failed (with what
 * to do), or not reached (null). */
interface TestStep {
  key: string;
  name: string;
  ok: boolean | null;
  detail: string | null;
}

interface TestResult {
  ok: boolean;
  steps: TestStep[];
}

const WARN = "text-[var(--fibsem-semantic-warning-color)]";

const MICROSCOPE: Record<string, string> = {
  ok: "Connected",
  not_connected: "Not connected",
  connecting: "Connecting…",
  stopped: "Not connected",
  starting: "Connecting…",
};

function PieceLine({ piece }: { piece?: Piece }) {
  if (!piece?.detail || !(piece.status in UNWELL)) return null;
  return (
    <p className={cn("m-0 text-[13px]", WARN)} role="status">
      {piece.detail}
    </p>
  );
}

/** The instrument's microscope as its gateway says, in a few words and a
 * dot: read only, the Hub never connects one. */
function microscopeWords(instrument: Instrument): { colour: Colour; words: string } {
  const microscope = instrument.health?.microscope;
  if (!microscope) return { colour: "off", words: "No reading yet" };
  return {
    colour: microscope.status in UNWELL ? "bad" : microscope.status === "ok" ? "ok" : "off",
    words: MICROSCOPE[microscope.status] ?? UNWELL[microscope.status] ?? title(microscope.status),
  };
}

/** The instrument's microscope in the gateway's own row. */
function MicroscopeLine({ instrument }: { instrument: Instrument }) {
  const { colour, words } = microscopeWords(instrument);
  return (
    <div className="flex flex-col gap-1.5">
      <span className="flex min-w-0 items-center gap-2 text-[13px]">
        <Dot colour={colour} />
        {words}
      </span>
      <PieceLine piece={instrument.health?.microscope} />
    </div>
  );
}

/** The instrument's app: the gateway's own card, read and asked through the
 * Hub. Start it while nothing runs, stop one that runs with no window. */
function InstrumentApp({ instrument, rows }: { instrument: Instrument; rows?: boolean }) {
  const reach = useApi();
  const gateway = useQuery({
    queryKey: ["gateway"],
    queryFn: () => reach<GatewayState>("/gateway"),
    refetchInterval: 2000,
  });
  const state = gateway.data;
  if (!state)
    return gateway.error ? (
      <p className="m-0 text-[13px] text-destructive">{(gateway.error as Error).message}</p>
    ) : (
      <Reading />
    );
  const running = state.mode === "running";
  const starting = running && (state.switch === "starting" || state.health?.app.status === "starting");
  return (
    <AppCard
      key={state.mode}
      state={state}
      defaults={undefined}
      connection={undefined}
      starting={starting}
      up={running && !starting}
      microscope={<MicroscopeLine instrument={instrument} />}
      rows={rows}
    />
  );
}

/** Try reaching an instrument now, and say which step failed: one in the list
 * (*name*), or an address before it is added. */
function useReachTest(target: { name: string } | { address: string }) {
  return useMutation({
    mutationFn: () => {
      if ("name" in target)
        return api<TestResult>(`/hub/instruments/${encodeURIComponent(target.name)}/test`, {
          method: "POST",
          body: "{}",
        });
      const where = target.address.trim();
      return api<TestResult>("/hub/test", {
        method: "POST",
        body: JSON.stringify(/^https?:\/\//i.test(where) ? { url: where } : { ssh: where }),
      });
    },
  });
}

function TestSteps({ result }: { result: TestResult }) {
  return (
    <ul className="m-0 flex list-none flex-col gap-1.5 p-0 text-[13px]" aria-label="Test result">
      {result.steps.map((step) => (
        <li key={step.key} className="flex gap-2">
          <span className="mt-0.5 shrink-0">
            {step.ok === true ? (
              <Check size={14} className="text-[var(--fibsem-ok-color)]" aria-label="Passed" />
            ) : step.ok === false ? (
              <X size={14} className="text-destructive" aria-label="Failed" />
            ) : (
              <Minus size={14} className="text-muted-foreground" aria-label="Not reached" />
            )}
          </span>
          <span className="flex min-w-0 flex-col">
            <span className={step.ok === null ? "text-muted-foreground" : undefined}>{step.name}</span>
            {step.detail && (
              <span
                className={cn("break-words text-xs", step.ok === false ? "text-destructive" : "text-muted-foreground")}
              >
                {step.detail}
              </span>
            )}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** Pair this hub with the instrument's gateway, with the code it shows. */
function PairCard({ instrument, simulated }: { instrument: Instrument; simulated: boolean }) {
  const client = useQueryClient();
  const [code, setCode] = useState("");
  const pair = useMutation({
    mutationFn: () =>
      api<HubState>(`/hub/instruments/${encodeURIComponent(instrument.name)}/pair`, {
        method: "POST",
        body: JSON.stringify({ code: code.trim() }),
      }),
    onSuccess: (answer) => client.setQueryData(["hub"], answer),
  });
  return (
    <Card className="flex flex-col gap-3">
      <div className="flex items-center gap-2">
        <Dot colour="off" />
        <CardTitle>Not paired</CardTitle>
        <Hint>
          {simulated
            ? "The Hub pairs with its own simulator by itself. If that didn't work, its gateway makes a code and you type it here."
            : "On the instrument's computer, open the gateway's page, go to Pairing and make a code for a Hub. Type that code here."}
        </Hint>
      </div>
      {simulated && (
        <p className="m-0 text-[13px]">
          In a terminal on this computer, run{" "}
          <span className="font-mono text-xs">fibsem-gateway pair --hub --may-switch</span> and type the code it shows.
        </p>
      )}
      <form
        className="flex flex-wrap items-end gap-2.5"
        onSubmit={(event) => {
          event.preventDefault();
          if (code.trim()) pair.mutate();
        }}
      >
        <Field label="Pairing code">
          <input
            value={code}
            onChange={(event) => setCode(event.target.value)}
            autoComplete="off"
            className={cn(FIELD, "w-40 font-mono")}
          />
        </Field>
        <Button variant="primary" disabled={pair.isPending || !code.trim()}>
          {pair.isPending ? "Pairing…" : "Pair"}
        </Button>
      </form>
      {pair.error && <p className="m-0 text-[13px] text-destructive">{(pair.error as Error).message}</p>}
    </Card>
  );
}

function Remove({ instrument, onDone }: { instrument: Instrument; onDone: () => void }) {
  const client = useQueryClient();
  const [open, setOpen] = useState(false);
  const remove = useMutation({
    mutationFn: () =>
      api<HubState>(`/hub/instruments/${encodeURIComponent(instrument.name)}`, {
        method: "DELETE",
      }),
    onSuccess: (answer) => {
      client.setQueryData(["hub"], answer);
      setOpen(false);
      onDone();
    },
  });
  return (
    <>
      <Button
        variant="ghost"
        className="px-2"
        title="Remove this instrument"
        aria-label="Remove this instrument"
        onClick={() => setOpen(true)}
      >
        <Trash2 size={14} />
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent title={`Remove ${instrument.name}?`} className="w-[min(460px,calc(100vw-32px))]">
          <div className="flex flex-col gap-2 px-4 py-3.5 text-[13px]">
            <p className="m-0">
              The Hub forgets it and its pairing. Nothing changes on the instrument: its app and agent keep running.
            </p>
            {remove.error && <p className="m-0 text-destructive">{(remove.error as Error).message}</p>}
            <div className="flex justify-end gap-2.5 pt-2">
              <Button onClick={() => setOpen(false)}>Cancel</Button>
              <Button variant="danger" disabled={remove.isPending} onClick={() => remove.mutate()}>
                Remove
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}

/** The instrument's app and agent: the gateway's own cards, their calls sent
 * through the hub to that instrument's gateway. Their own query cache, so one
 * instrument's answers never show under another's name. */
/** What is inside reaches one instrument's gateway through the Hub, with a
 * cache of its own. With *hubOnly*, an agent started inside runs on this hub
 * computer; else where the form says. */
function InstrumentScope({
  instrument,
  simulated,
  hubOnly,
  children,
}: {
  instrument: Instrument;
  simulated: boolean;
  hubOnly?: boolean;
  children: ReactNode;
}) {
  const client = useMemo(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            retry: (failures, error) => failures < 1 && !(error instanceof ApiError && error.status >= 400),
            refetchOnWindowFocus: false,
            staleTime: 2000,
          },
        },
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [instrument.name],
  );
  const [given, setGiven] = useState<Given>({});
  const reached = useMemo(
    () => ({
      more: <GivenFields value={given} onChange={setGiven} />,
      settings: { ...given },
      prefix: `/hub/instruments/${encodeURIComponent(instrument.name)}`,
      pc: simulated ? "this hub computer" : "the microscope computer",
      places: [
        { key: "pc", label: simulated ? "The simulator's gateway" : "The microscope computer" },
        {
          key: "hub",
          label: "This hub computer",
          start: "/hub/agents/start",
          sent: { instrument: instrument.name },
        },
      ].slice(hubOnly ? 1 : 0),
    }),
    [instrument.name, simulated, hubOnly, given],
  );
  return (
    <QueryClientProvider client={client}>
      <ReachedProvider value={reached}>{children}</ReachedProvider>
    </QueryClientProvider>
  );
}

function InstrumentCards({
  instrument,
  simulated,
  ask,
}: {
  instrument: Instrument;
  simulated: boolean;
  ask?: { what: Ask; at: number } | null;
}) {
  return (
    <InstrumentScope instrument={instrument} simulated={simulated}>
      <InstrumentParts key={ask?.at} instrument={instrument} ask={ask?.what} />
    </InstrumentScope>
  );
}

type Part = "now" | "history";
const PARTS: [Part, string][] = [
  ["now", "Now"],
  ["history", "History"],
];

/** An instrument as its gateway shows itself: what runs now with what its
 * gateway says of itself beside it, and its history. All read through the Hub. */
function InstrumentParts({ instrument, ask }: { instrument: Instrument; ask?: Ask }) {
  const reach = useApi();
  const [part, setPart] = useState<Part>("now");
  const appRunning = instrument.gateway?.mode === "running";
  const gateway = useQuery({
    queryKey: ["gateway"],
    queryFn: () => reach<GatewayState>("/gateway"),
    refetchInterval: 2000,
  });
  const agent = useQuery({
    queryKey: ["gateway/agent"],
    queryFn: () => reach<AgentState>("/gateway/agent"),
    refetchInterval: 5000,
  });
  // What runs, one row each in one card; a part with nothing running keeps
  // its own card, with its start form.
  const agentRunning = !!agent.data?.running;
  const open = agentPagePath(instrument.name);
  // The last session run from this hub computer, when it is newer than the
  // microscope computer's own: its record is here, so it is resumed here.
  const fromHub = useQuery({
    queryKey: ["hub/sessions", "last", instrument.name],
    queryFn: () => ownApi<{ sessions: HubRunSession[] }>("/hub/sessions?limit=20"),
    enabled: agent.data !== undefined && !agentRunning,
    staleTime: 10_000,
  });
  const theirs = agent.data?.sessions.find((s) => s.ended != null);
  const ours = fromHub.data?.sessions.find(
    (s) => s.instrument === instrument.name && s.runs_on === "hub" && s.ended != null,
  );
  const lastHere =
    ours && (!theirs || (ours.started ?? "") > (theirs.started ?? "")) ? (
      <HubLastSession session={ours} ask={ask === "resume"} />
    ) : undefined;
  return (
    <>
      <Tabs label="Instrument" items={PARTS} value={part} onChange={setPart} rule />
      {part === "now" && (
        <div className="grid grid-cols-1 items-start gap-3 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div className="flex min-w-0 flex-col gap-3">
            {appRunning ? (
              <>
                <Card className="flex flex-col divide-y divide-border py-0">
                  <InstrumentApp instrument={instrument} rows />
                  {agentRunning && <AgentCard appRunning rows open={open} ask={ask} />}
                </Card>
                {!agentRunning && <AgentCard appRunning ask={ask} lastLine={lastHere} />}
              </>
            ) : (
              <>
                <InstrumentApp instrument={instrument} />
                <AgentCard appRunning={false} open={open} ask={ask} lastLine={lastHere} />
              </>
            )}
          </div>
          <InstrumentAbout instrument={instrument} state={gateway.data} />
        </div>
      )}
      {part === "history" && (
        <History
          apps={gateway.data?.apps ?? []}
          ready={notReady(agent.data, appRunning, gateway.data?.switch === "starting")}
        />
      )}
    </>
  );
}

/** A session in the Hub's list (`fibsem.hub.sessions`), as far as the
 * instrument page needs it. */
interface HubRunSession extends Session {
  instrument: string | null;
  runs_on: "hub" | "pc";
}

/** The instrument's last session when it ran from this hub computer, and
 * Resume: carried on here, as the Sessions page does. */
function HubLastSession({ session, ask }: { session: HubRunSession; ask?: boolean }) {
  return (
    <ReachedProvider value={{ prefix: "/hub/agents", pc: "this hub computer" }}>
      <LastSession session={session} ready={null} ask={ask} path="/resume" where="from this hub computer" />
    </ReachedProvider>
  );
}

/** What the instrument's gateway says of itself, read only: it is set at
 * the microscope computer. */
function InstrumentAbout({ instrument, state }: { instrument: Instrument; state: GatewayState | undefined }) {
  const rows: [string, ReactNode][] = [];
  const mono = (text: string) => <span className="font-mono text-xs">{text}</span>;
  if (instrument.ssh ?? instrument.url) rows.push(["Reached at", mono((instrument.ssh ?? instrument.url)!)]);
  if (instrument.ssh && instrument.tunnel) rows.push(["SSH tunnel", <Tunnel tunnel={instrument.tunnel} />]);
  if (instrument.since) rows.push(["Reachable since", fmt.when(instrument.since)]);
  if (state) {
    const newer = state.newer?.latest
      ? `fibsemOS ${state.newer.latest} available`
      : state.newer?.behind
        ? `${state.newer.behind} newer change${state.newer.behind === 1 ? "" : "s"} (${state.newer.branch})`
        : null;
    rows.push([
      "Gateway",
      <>
        fibsemOS {state.version}
        {newer && <span className={WARN}> · {newer}</span>}
      </>,
    ]);
  }
  if (instrument.api_version) rows.push(["API version", instrument.api_version]);
  if (state) {
    rows.push(["Microscope", state.connection.length ? mono(state.connection.join(" ")) : "Chosen as the app starts"]);
    if (state.configurations.length)
      rows.push([
        "Configurations",
        state.configurations.map((c) => (c.default ? `${c.name} (default)` : c.name)).join(", "),
      ]);
    if (state.apps.length) rows.push(["Apps", state.apps.map((a) => a.name).join(", ")]);
    if (state.experiments_folder) rows.push(["Experiments", mono(state.experiments_folder)]);
    for (const server of state.device_servers ?? [])
      rows.push([
        `Device Server: ${server.name}`,
        <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span>
            {title(server.status)}
            {server.devices.length > 0 && (
              <span className="text-muted-foreground">
                {" "}
                · {server.devices.map((d) => (d.ok ? d.name : `${d.name} (not well)`)).join(", ")}
              </span>
            )}
          </span>
          <DeviceServerSwitch instrument={instrument.name} server={server} />
        </span>,
      ]);
  }
  return (
    <Card className="flex flex-col gap-2.5">
      <CardTitle className="flex items-center gap-1.5">
        About
        <Hint>As this instrument's gateway says. It is set at the microscope computer, not here.</Hint>
      </CardTitle>
      {state ? <Facts className="[&_dd]:text-left" rows={rows} /> : <Reading />}
    </Card>
  );
}

/** Start or stop one of the instrument's paired Device Servers through its
 * gateway, as its own page does. Its gateway refuses a Hub that may not start
 * and stop apps, and says so here. */
function DeviceServerSwitch({ instrument, server }: { instrument: string; server: DeviceServerState }) {
  const client = useQueryClient();
  const up = server.status === "running";
  const act = useMutation({
    mutationFn: () =>
      api(
        `/hub/instruments/${encodeURIComponent(instrument)}/gateway/device-servers/${encodeURIComponent(keyOf(server))}/${up ? "stop" : "start"}`,
        { method: "POST", body: "{}" },
      ),
    onSuccess: () => client.invalidateQueries(),
  });
  if (server.kind !== "remote" || !server.tunnel || !server.starts) return null;
  return (
    <>
      <Button
        variant={up ? "danger" : "default"}
        className="px-2 py-0.5 text-xs"
        disabled={act.isPending}
        onClick={() => act.mutate()}
      >
        {up ? "Stop" : "Start"}
      </Button>
      {act.error && <span className="text-xs text-destructive">{(act.error as Error).message}</span>}
    </>
  );
}

/** An instrument's SSH tunnel in a few words: open and on which port of this
 * computer, or down. */
function Tunnel({ tunnel }: { tunnel: Instrument["tunnel"] }) {
  if (!tunnel) return null;
  const words = tunnel.open ? `Open, port ${tunnel.gateway_port}` : "Down";
  return (
    <span
      className="font-sans"
      title={
        tunnel.open
          ? `The Hub holds an SSH tunnel to this computer: 127.0.0.1:${tunnel.gateway_port} here reaches its gateway. It closes when the Hub stops.`
          : "The Hub's SSH tunnel to this computer is not open. It is tried again every 15 s."
      }
    >
      {words}
    </span>
  );
}

/** Start or stop this hub computer's simulator: its gateway here, with the Demo
 * microscope. */
function useSimulator(onDone?: (state: HubState) => void) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (act: "start" | "stop") => api<HubState>(`/hub/simulator/${act}`, { method: "POST", body: "{}" }),
    onSuccess: (answer) => {
      client.setQueryData(["hub"], answer);
      onDone?.(answer);
    },
  });
}

const SIMULATOR_HINT =
  "A simulated instrument on this hub computer: a gateway here with the Demo microscope. Nothing real is connected, and it stops when the Hub stops.";

/** An instrument the Hub can't reach: why, a test that says which step
 * fails, and for the simulator, starting it. */
function NotReachable({ instrument, simulated }: { instrument: Instrument; simulated: boolean }) {
  const test = useReachTest({ name: instrument.name });
  const simulator = useSimulator();
  return (
    <Card className="flex flex-col gap-3">
      <div className="flex items-center gap-2">
        <Dot colour="off" />
        <CardTitle>{simulated ? "The simulator is not running" : "Unavailable"}</CardTitle>
        <span className="flex-1" />
        {simulated ? (
          <Button
            variant="primary"
            disabled={simulator.isPending}
            title={SIMULATOR_HINT}
            onClick={() => simulator.mutate("start")}
          >
            {simulator.isPending ? "Starting…" : "Start the simulator"}
          </Button>
        ) : (
          <Button
            disabled={test.isPending}
            title="Try reaching it now, and say which step fails."
            onClick={() => test.mutate()}
          >
            {test.isPending ? "Testing…" : "Test"}
          </Button>
        )}
      </div>
      {!simulated && instrument.why && !test.data && (
        <p className="m-0 text-[13px] text-muted-foreground">{instrument.why}</p>
      )}
      {test.data && <TestSteps result={test.data} />}
      {(test.error ?? simulator.error) && (
        <p className="m-0 text-[13px] text-destructive">{((test.error ?? simulator.error) as Error).message}</p>
      )}
    </Card>
  );
}

function InstrumentView({
  instrument,
  simulator,
  onRemoved,
  ask,
}: {
  instrument: Instrument;
  simulator: HubState["simulator"];
  onRemoved: () => void;
  ask?: { what: Ask; at: number } | null;
}) {
  const simulated = simulator?.name === instrument.name;
  const stop = useSimulator();
  return (
    <>
      <div className="flex items-center gap-2.5">
        <Dot colour={colour(instrument)} />
        <h1 className="m-0 text-[17px] font-semibold">{instrument.name}</h1>
        <span className="flex-1" />
        {simulated && simulator?.running && (
          <Button
            disabled={stop.isPending}
            title="Stops the simulator's gateway on this computer, and an app it runs with no window. It stays in the list."
            onClick={() => stop.mutate("stop")}
          >
            {stop.isPending ? "Stopping…" : "Stop the simulator"}
          </Button>
        )}
        <Remove instrument={instrument} onDone={onRemoved} />
      </div>
      {stop.error && <p className="m-0 text-[13px] text-destructive">{(stop.error as Error).message}</p>}
      {instrument.reachable === false ? (
        // A simulator the Hub runs but that doesn't answer is stuck, not
        // stopped: it is tested like any other, never started a second time.
        <NotReachable key={instrument.name} instrument={instrument} simulated={simulated && !simulator?.running} />
      ) : !instrument.paired ? (
        <PairCard key={instrument.name} instrument={instrument} simulated={simulated} />
      ) : instrument.reachable === null ? (
        <Reading />
      ) : (
        <>
          {instrument.why && <p className={cn("m-0 text-[13px]", WARN)}>{instrument.why}</p>}
          {instrument.same_version === false && (
            <p className={cn("m-0 text-[13px]", WARN)}>
              Its gateway is a different version from this Hub ({instrument.api_version}): update the older one.
            </p>
          )}
          <InstrumentCards key={instrument.name} instrument={instrument} simulated={simulated} ask={ask} />
        </>
      )}
    </>
  );
}

/** Add an instrument: its name here, and where its computer is reached. */
function NewInstrument({
  open,
  onOpenChange,
  onAdded,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onAdded: (name: string) => void;
}) {
  const client = useQueryClient();
  const [name, setName] = useState("");
  const [address, setAddress] = useState("");
  const test = useReachTest({ address });
  const add = useMutation({
    mutationFn: () => {
      const where = address.trim();
      return api<HubState>("/hub/instruments", {
        method: "POST",
        body: JSON.stringify({
          name: name.trim(),
          ...(/^https?:\/\//i.test(where) ? { url: where } : { ssh: where }),
        }),
      });
    },
    onSuccess: (answer) => {
      client.setQueryData(["hub"], answer);
      onAdded(name.trim());
      setName("");
      setAddress("");
      test.reset();
      onOpenChange(false);
    },
  });
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        onOpenChange(next);
        if (!next) {
          add.reset();
          test.reset();
        }
      }}
    >
      <DialogContent title="New instrument" className="w-[min(460px,calc(100vw-32px))]">
        <form
          className="flex flex-col gap-3 px-4 py-3.5"
          onSubmit={(event) => {
            event.preventDefault();
            add.mutate();
          }}
        >
          <Field label="Name">
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              placeholder="Scope 1"
              autoFocus
              className={FIELD}
            />
          </Field>
          <Field
            label={
              <span className="inline-flex items-center gap-1.5">
                SSH address
                <Hint>
                  Where ssh connects to the instrument's computer, such as user@host. The Hub opens the connection
                  itself, with the SSH key this account already has.
                </Hint>
              </span>
            }
          >
            <input
              // Named here: the hint's button is the first control inside this label.
              aria-label="SSH address"
              value={address}
              onChange={(event) => {
                setAddress(event.target.value);
                test.reset();
              }}
              placeholder="user@host"
              autoComplete="off"
              className={cn(FIELD, "font-mono")}
            />
          </Field>
          {test.data && <TestSteps result={test.data} />}
          {(test.error ?? add.error) && (
            <p className="m-0 text-[13px] text-destructive">{((test.error ?? add.error) as Error).message}</p>
          )}
          <div className="flex justify-end gap-2.5 pt-1">
            <Button
              type="button"
              className="mr-auto"
              disabled={test.isPending || !address.trim()}
              title="Try reaching it now, before adding it, and say which step fails."
              onClick={() => test.mutate()}
            >
              {test.isPending ? "Testing…" : "Test"}
            </Button>
            <Button type="button" onClick={() => onOpenChange(false)}>
              Cancel
            </Button>
            <Button variant="primary" disabled={add.isPending || !name.trim() || !address.trim()}>
              Add
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

/** The key the agents on this hub computer use. Write-only, as a gateway's keys. */
/** Beside a card's title: what it holds is changed only at this computer or
 * from a browser paired there as admin. */
function AdminOnly() {
  return (
    <span
      className="flex items-center gap-1 rounded border border-border px-1.5 py-0.5 text-[11px] font-normal text-muted-foreground"
      title="Changed only at this computer, on the Hub's own page, or from a browser paired there with agent-hub pair --admin."
    >
      <Lock size={11} />
      Admin only
    </span>
  );
}

function HubKeys() {
  const secrets = useQuery({
    queryKey: ["hub/secrets"],
    queryFn: () => api<Secret[]>("/hub/secrets"),
  });
  return (
    <Card className="flex flex-col gap-1">
      <CardTitle className="mb-1.5 flex items-center gap-2">
        Keys
        <AdminOnly />
      </CardTitle>
      {secrets.error && <p className="m-0 text-[13px] text-destructive">{(secrets.error as Error).message}</p>}
      {secrets.data?.map((s) => (
        <KeyRow key={s.name} s={s} path="/hub/secrets" page="the Hub's own page" />
      ))}
    </Card>
  );
}

function HubSettings({ version, onQuit }: { version?: string; onQuit: () => void }) {
  const [confirm, setConfirm] = useState(false);
  const quit = useMutation({
    mutationFn: () => api<{ stopping: boolean }>("/hub/quit", { method: "POST", body: "{}" }),
    onSuccess: onQuit,
  });
  return (
    <Card className="flex flex-col gap-3">
      <CardTitle>Hub</CardTitle>
      <Facts
        rows={[
          ["Version", version ?? ""],
          ["Address", location.host],
        ]}
      />
      <div className="flex justify-end">
        <Button variant="danger" onClick={() => setConfirm(true)}>
          Stop the Hub
        </Button>
      </div>
      <Dialog open={confirm} onOpenChange={setConfirm}>
        <DialogContent title="Stop the Hub?" className="w-[min(460px,calc(100vw-32px))]">
          <div className="flex flex-col gap-2 px-4 py-3.5 text-[13px]">
            <p className="m-0">
              Its connections close, and any agent running on this hub computer is ended. Apps and agents on the
              microscope computers keep running. You need to start it again at the hub computer.
            </p>
            {quit.error && <p className="m-0 text-destructive">{(quit.error as Error).message}</p>}
            <div className="flex justify-end gap-2.5 pt-2">
              <Button onClick={() => setConfirm(false)}>Cancel</Button>
              <Button variant="danger" disabled={quit.isPending} onClick={() => quit.mutate()}>
                Stop the Hub
              </Button>
            </div>
          </div>
        </DialogContent>
      </Dialog>
    </Card>
  );
}

function Stopped({ at }: { at: number }) {
  return (
    <div className="flex h-full items-center justify-center px-4">
      <div className="flex max-w-[460px] flex-col items-center gap-2 text-center">
        <Square size={28} className="mb-2 text-muted-foreground" />
        <h1 className="m-0 text-[17px] font-semibold">The Hub has stopped</h1>
        <p className="m-0 text-[13px] text-muted-foreground">
          Stopped at {fmt.clock(at)} from this page. Every instrument carries on as it was.
        </p>
        <p className="m-0 mt-2 text-[13px]">
          Start it again at the hub computer: <span className="font-mono text-xs">agent-hub</span>.
        </p>
      </div>
    </div>
  );
}

interface HubEvent {
  at: number;
  kind: "agent" | "app" | "instrument" | "setup";
  what: string;
  who: string;
  instrument: string | null;
  ok: boolean;
}

const EVENT_KINDS: Record<HubEvent["kind"], string> = {
  agent: "Agent",
  app: "App",
  instrument: "Instrument",
  setup: "Setup",
};
const HISTORY_PAGE = 100;

/** What was changed through the Hub, newest first: its instruments, their
 * apps and what its agents run with. What its agents did is in Sessions. */
function HubChanges() {
  const [pages, setPages] = useState(1);
  const [off, setOff] = useState<HubEvent["kind"][]>([]);
  const history = useQuery({
    queryKey: ["hub/history", pages],
    queryFn: () =>
      api<{ events: HubEvent[]; more: boolean }>(`/hub/history?without=agent&limit=${HISTORY_PAGE * pages}`),
    refetchInterval: 5000,
    placeholderData: keepPreviousData,
  });
  const events = (history.data?.events ?? []).filter((e) => !off.includes(e.kind));
  return (
    <Card className="flex flex-col gap-2">
      <div className="flex items-center">
        <CardTitle className="flex-1">
          <span title="What was changed through this Hub. What its agents did is in Sessions; what happens at a microscope computer itself is in that gateway's own History.">
            Changes
          </span>
        </CardTitle>
        <Popup
          label="Changes filter"
          side="above"
          align="right"
          className="w-52"
          trigger={(open, toggle) => (
            <Button variant="ghost" onClick={toggle} aria-expanded={open}>
              <ListFilter size={14} />
              {off.length ? `${off.length} hidden` : "Everything"}
            </Button>
          )}
        >
          {() => (
            <div className="flex flex-col py-1">
              {(["app", "instrument", "setup"] as const).map((k) => (
                <Choice
                  key={k}
                  on={!off.includes(k)}
                  label={EVENT_KINDS[k]}
                  toggle={() => setOff(off.includes(k) ? off.filter((o) => o !== k) : [...off, k])}
                />
              ))}
            </div>
          )}
        </Popup>
      </div>
      {history.error && <p className="m-0 text-[13px] text-destructive">{(history.error as Error).message}</p>}
      {history.data && events.length === 0 && <p className="m-0 text-[13px] text-muted-foreground">Nothing yet.</p>}
      {events.map((e, i) => (
        <div key={`${e.at}-${i}`} className="flex flex-col gap-0.5 border-t border-border py-2 text-[13px]">
          <span className={cn("min-w-0 break-words", !e.ok && WARN)}>
            {e.instrument && <span className="font-semibold">{e.instrument}: </span>}
            {e.what}
          </span>
          <span className="text-xs text-muted-foreground">
            <span className="tabular-nums">{fmt.when(e.at)}</span> · {EVENT_KINDS[e.kind] ?? e.kind} · {e.who}
          </span>
        </div>
      ))}
      {history.data?.more && (
        <Button variant="ghost" className="self-start" onClick={() => setPages((n) => n + 1)}>
          Show older
        </Button>
      )}
    </Card>
  );
}

/** Start an agent on this hub computer: for an instrument, with that instrument's
 * own start form, or for none, with a goal and a budget. */
function NewAgent({
  open,
  onOpenChange,
  instruments,
  simulator,
  found,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  instruments: Instrument[];
  simulator: HubState["simulator"];
  found?: HubPcAgents;
}) {
  const client = useQueryClient();
  const [name, setName] = useState("");
  const [goal, setGoal] = useState("");
  const [budget, setBudget] = useState("");
  const [given, setGiven] = useState<Given>({});
  const usable = instruments.filter((i) => i.paired && i.reachable);
  const instrument = usable.find((i) => i.name === name) ?? null;
  const done = () => {
    client.invalidateQueries({ queryKey: ["hub/agents"] });
    setGoal("");
    setBudget("");
    setGiven({});
    onOpenChange(false);
  };
  const start = useMutation({
    mutationFn: () =>
      api<HubPcAgent>("/hub/agents/start", {
        method: "POST",
        body: JSON.stringify({
          goal: goal.trim(),
          ...(budget.trim() ? { budget_usd: budget.trim() } : {}),
          settings: given,
        }),
      }),
    onSuccess: done,
  });
  const running = found?.agents.filter((a) => a.instrument === null && a.state !== "ended").length ?? 0;
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        onOpenChange(next);
        if (!next) start.reset();
      }}
    >
      <DialogContent title="New agent" className="w-[min(640px,calc(100vw-32px))]">
        <div className="flex flex-col gap-3 px-4 py-3.5">
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
            <Field
              label={
                <span title="An agent with no instrument acts on no microscope: you give it a goal and talk to it on its Agent page. It runs on this hub computer and uses its API key. An agent for an instrument takes that instrument's one agent slot.">
                  Instrument
                </span>
              }
            >
              <select
                value={instrument?.name ?? ""}
                onChange={(event) => setName(event.target.value)}
                className={FIELD}
              >
                <option value="">{NO_INSTRUMENT}</option>
                {usable.map((i) => (
                  <option key={i.name} value={i.name}>
                    {i.name}
                  </option>
                ))}
              </select>
            </Field>
            {!instrument && (
              <Field label="Budget ($)">
                <input
                  value={budget}
                  onChange={(event) => setBudget(event.target.value)}
                  inputMode="decimal"
                  placeholder={found?.default_budget_usd != null ? String(found.default_budget_usd) : "No limit"}
                  className={FIELD}
                />
              </Field>
            )}
            {!instrument && (
              <Field label="Goal" wide>
                <textarea
                  value={goal}
                  onChange={(event) => setGoal(event.target.value)}
                  placeholder="What the agent should do this session"
                  rows={5}
                  className={cn(FIELD, "min-h-24 resize-y leading-snug")}
                />
              </Field>
            )}
          </div>
          {instrument ? (
            <InstrumentScope
              key={instrument.name}
              instrument={instrument}
              simulated={simulator?.name === instrument.name}
              hubOnly
            >
              <StartForm appRunning={instrument.gateway?.mode === "running"} onStarted={done} />
            </InstrumentScope>
          ) : (
            <>
              <GivenFields value={given} onChange={setGiven} />
              {start.error && <p className="m-0 text-[13px] text-destructive">{(start.error as Error).message}</p>}
              <div className="flex flex-wrap items-center justify-end gap-2.5">
                <span className="text-xs text-muted-foreground">
                  {found ? `${running} of ${found.limit} running. ` : ""}Uses ANTHROPIC_API_KEY on this hub computer.
                </span>
                <Button variant="primary" disabled={start.isPending} onClick={() => start.mutate()}>
                  {start.isPending ? "Starting…" : "Start the agent"}
                </Button>
              </div>
            </>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}

/** How many agents with no instrument run on this hub computer at once. */
function AgentsLimit() {
  const client = useQueryClient();
  const found = useHubAgents();
  const [typed, setTyped] = useState<string | null>(null);
  const save = useMutation({
    mutationFn: (limit: number) =>
      api<{ limit: number }>("/hub/agents/limit", { method: "PUT", body: JSON.stringify({ limit }) }),
    onSuccess: () => {
      setTyped(null);
      client.invalidateQueries({ queryKey: ["hub/agents"] });
    },
  });
  if (!found.data) return null;
  const here = found.data.at_this_pc;
  const value = typed ?? String(found.data.limit);
  const wanted = /^\d+$/.test(value.trim()) ? Number(value.trim()) : null;
  return (
    <Card className="flex flex-col gap-2">
      <CardTitle className="flex items-center gap-2">
        Agents
        <AdminOnly />
      </CardTitle>
      <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
        <span className="flex items-center gap-1.5">
          Agents with no instrument at once
          <Hint>
            How many agents with no instrument this hub computer runs at the same time. An instrument's agent is not
            counted.
          </Hint>
        </span>
        <span className="flex-1" />
        <input
          value={value}
          onChange={(event) => setTyped(event.target.value)}
          inputMode="numeric"
          aria-label="Agents with no instrument at once"
          disabled={!here}
          className={cn(FIELD, "w-20")}
        />
        <Button
          disabled={!here || save.isPending || wanted === null || wanted === found.data.limit}
          onClick={() => wanted !== null && save.mutate(wanted)}
        >
          Save
        </Button>
      </div>
      {save.error && <p className="m-0 text-[13px] text-destructive">{(save.error as Error).message}</p>}
      <AgentSettingsPart />
    </Card>
  );
}

/** How long since *iso*, in hours and minutes: "2 h 14 m". */
function since(iso: string | null | undefined): string | null {
  const at = iso ? Date.parse(iso) : NaN;
  if (Number.isNaN(at)) return null;
  const minutes = Math.max(0, Math.floor((Date.now() - at) / 60_000));
  return minutes < 60 ? `${minutes} m` : `${Math.floor(minutes / 60)} h ${minutes % 60} m`;
}

/** One line of an overview card, in the card's columns so each lines up
 * with the line above: its label, a dot and a word or two, more in muted
 * words cut to the card's width, and what sits on its right. */
function OverviewRow({
  label,
  colour,
  main,
  more,
  right,
  mainClass,
}: {
  label: string;
  colour: Colour;
  main: string;
  more?: string | null;
  right?: string | null;
  mainClass?: string;
}) {
  return (
    <span className="contents text-[13px]">
      <span className="text-muted-foreground">{label}</span>
      <span className={cn("flex items-center gap-2 whitespace-nowrap", mainClass)}>
        <Dot colour={colour} />
        {main}
      </span>
      <span className="truncate text-muted-foreground">{more}</span>
      <span className="text-xs text-muted-foreground">{right}</span>
    </span>
  );
}

/** An instrument's card on the Hub's home: its instrument page in short,
 * Microscope, App and Agent a line each. */
function OverviewCard({ instrument: i, onHubPc }: { instrument: Instrument; onHubPc?: HubPcAgent }) {
  const usable = i.reachable && i.paired;
  const microscope = microscopeWords(i);
  const running = i.gateway?.mode === "running";
  const experiment = i.gateway?.experiment?.split(/[\\/]/).filter(Boolean).pop();
  const agent = onHubPc ?? i.agent;
  const state = onHubPc?.state ?? i.agent?.state;
  const muted = "text-muted-foreground";
  return (
    <span className="grid grid-cols-[84px_auto_minmax(0,1fr)_auto] items-center gap-x-2.5 gap-y-2 px-4 pt-3 pb-3.5">
      <span className="col-span-4 flex items-center gap-2 pb-0.5 text-[15px] font-semibold">
        <Dot colour={colour(i)} />
        {i.name}
      </span>
      {!usable ? (
        <span className="contents" title={i.why ?? undefined}>
          <OverviewRow label="Gateway" colour="off" main={instrumentLine(i, onHubPc)} mainClass={muted} />
        </span>
      ) : (
        <>
          <OverviewRow
            label="Microscope"
            colour={microscope.colour}
            main={microscope.words}
            mainClass={microscope.colour === "bad" ? "text-[var(--fibsem-error-color)]" : undefined}
          />
          <OverviewRow
            label="App"
            colour={running ? ((i.health?.app?.status ?? "") in UNWELL ? "bad" : "ok") : "off"}
            main={running ? (i.gateway?.app ?? "Running") : "Not running"}
            mainClass={running ? undefined : muted}
            more={running ? experiment : null}
          />
          <OverviewRow
            label="Agent"
            colour={!agent ? "off" : state === "away" ? "warn" : state === "waiting" ? "hold" : "ok"}
            main={!agent ? "None" : state === "away" ? "Link down" : state === "waiting" ? "Paused" : "Running"}
            mainClass={agent ? undefined : muted}
            more={onHubPc?.title ?? (agent?.goal ? plain(agent.goal) : null)}
            right={agent ? since(onHubPc?.started) : null}
          />
        </>
      )}
    </span>
  );
}

/** The Hub's home: one card per instrument, a short form of its instrument
 * page. A card opens that instrument. */
function HubOverview({
  instruments,
  agents,
  open,
}: {
  instruments: Instrument[];
  agents: HubPcAgent[];
  open: (name: string) => void;
}) {
  return (
    <>
      <h1 className="m-0 text-[17px] font-semibold">Instruments</h1>
      <div className="grid grid-cols-1 items-start gap-3 sm:grid-cols-2">
        {instruments.map((i) => (
          <button
            key={i.name}
            type="button"
            onClick={() => open(i.name)}
            className={cn(
              "flex cursor-pointer flex-col overflow-hidden rounded-lg border border-border bg-card p-0 text-left text-inherit hover:border-foreground/40",
              !(i.reachable && i.paired) && "opacity-60",
            )}
          >
            <OverviewCard instrument={i} onHubPc={agents.find((a) => a.instrument === i.name && a.state !== "ended")} />
          </button>
        ))}
      </div>
    </>
  );
}

/** The Hub's page: its sidebar (the instruments, the agents with no
 * instrument, its other pages), and what is picked there beside it: an
 * instrument as its own gateway shows it, or one of those pages. */
export function HubPage() {
  useEffect(() => {
    document.title = "Agent Hub";
  }, []);
  // A link from an Agent page's sidebar says where to open.
  const [asked] = useState(() => askedOfHub(location.search));
  const [tab, setTab] = useState<Tab>(asked.tab);
  const [picked, setPicked] = useState<string | null>(asked.instrument);
  const [adding, setAdding] = useState(asked.add === "instrument");
  // What the instrument page opens asking, from the sidebar's menu.
  const [ask, setAsk] = useState<{ what: Ask; at: number } | null>(null);
  const [addingAgent, setAddingAgent] = useState(asked.add === "agent");
  const [stopped, setStopped] = useState<number | null>(null);
  const hub = useQuery({
    queryKey: ["hub"],
    queryFn: () => api<HubState>("/hub"),
    refetchInterval: 2000,
    enabled: stopped === null,
  });
  const health = useQuery({
    queryKey: ["hub/health"],
    queryFn: () => ownApi<{ version: string }>("/health"),
    staleTime: Infinity,
  });
  const agents = useHubAgents();
  const simulator = useSimulator((answer) => {
    if (answer.simulator) setPicked(answer.simulator.name);
    setTab("instruments");
  });
  const instruments = hub.data?.instruments ?? [];
  // None picked: the overview of them all.
  const instrument = instruments.find((i) => i.name === picked) ?? null;
  useEffect(() => {
    // The address says what is shown, so a reload or a link comes back to it.
    const here = hubPath({ tab, instrument: tab === "instruments" ? (picked ?? undefined) : undefined });
    if (location.pathname + location.search !== here) history.replaceState(null, "", here);
  }, [tab, picked]);
  if (stopped !== null) return <Stopped at={stopped / 1000} />;
  const go = (to: Go) => {
    if ("add" in to) return to.add === "agent" ? setAddingAgent(true) : setAdding(true);
    setAsk(to.ask ? { what: to.ask, at: Date.now() } : null);
    if (to.instrument) setPicked(to.instrument);
    if (to.overview) setPicked(null);
    setTab(to.tab);
  };
  return (
    <div className="flex h-full flex-col overflow-hidden sm:flex-row">
      <HubSidebar
        current={tab === "instruments" ? { instrument: instrument?.name } : { tab }}
        go={go}
        simulator={{ pending: simulator.isPending, hint: SIMULATOR_HINT, start: () => simulator.mutate("start") }}
      />
      <main className="min-w-0 flex-1 overflow-auto">
        <div
          className={cn(
            "flex flex-col gap-3 px-4 py-5 sm:px-6",
            tab === "settings" || tab === "instruments" ? "max-w-[1200px]" : "max-w-[860px]",
          )}
        >
          {(hub.error ?? simulator.error) && (
            <p className="m-0 text-[13px] text-destructive">{((hub.error ?? simulator.error) as Error).message}</p>
          )}
          {tab === "instruments" &&
            (instrument ? (
              <InstrumentView
                instrument={instrument}
                simulator={hub.data?.simulator ?? null}
                onRemoved={() => setPicked(null)}
                ask={ask}
              />
            ) : instruments.length > 0 ? (
              <HubOverview
                instruments={instruments}
                agents={agents.data?.agents ?? []}
                open={(name) => go({ tab: "instruments", instrument: name })}
              />
            ) : (
              hub.data && (
                <div className="flex flex-col items-start gap-3 pt-6">
                  <h1 className="m-0 text-[17px] font-semibold">No instruments yet</h1>
                  <div className="flex flex-wrap gap-2.5">
                    <Button variant="primary" onClick={() => setAdding(true)}>
                      <Plus size={14} />
                      New instrument
                    </Button>
                    {hub.data.simulator && (
                      <Button
                        disabled={simulator.isPending}
                        title={SIMULATOR_HINT}
                        onClick={() => simulator.mutate("start")}
                      >
                        {simulator.isPending ? "Starting the simulator…" : "Start a simulator"}
                      </Button>
                    )}
                  </div>
                </div>
              )
            ))}
          {tab === "sessions" && <HubSessions instruments={instruments} />}
          {tab === "pairing" && (
            <>
              <h1 className="m-0 text-[17px] font-semibold">Browsers</h1>
              <p className="m-0 text-[13px] text-muted-foreground">
                The browsers that may use this Hub. The browser on this computer is signed in by{" "}
                <span className="font-mono text-xs">agent-hub open</span>. To let another one in, make a code here and
                type it in that browser. This is separate from pairing an instrument.
              </p>
              <Card>
                <Connections roles={["operator"]} />
              </Card>
            </>
          )}
          {tab === "customise" && (
            <>
              <h1 className="m-0 text-[17px] font-semibold">Customise</h1>
              <p className="m-0 text-[13px] text-muted-foreground">
                What an agent started on this hub computer runs with. An agent started on a microscope computer uses
                that computer's own, set on its gateway page. Changes are made at this computer only.
              </p>
              <SetupAt.Provider value={{ at: "/hub", page: "the Hub's own page" }}>
                <Customise only={["playbooks", "skills", "agents", "connectors"]} />
              </SetupAt.Provider>
            </>
          )}
          {tab === "settings" && (
            <>
              <h1 className="m-0 text-[17px] font-semibold">Settings</h1>
              <div className="grid grid-cols-1 items-start gap-3 xl:grid-cols-[minmax(0,1fr)_320px]">
                <div className="flex min-w-0 flex-col gap-3">
                  <HubKeys />
                  <AgentsLimit />
                  <HubSettings version={health.data?.version} onQuit={() => setStopped(Date.now())} />
                </div>
                <HubChanges />
              </div>
            </>
          )}
        </div>
      </main>
      <NewInstrument
        open={adding}
        onOpenChange={setAdding}
        onAdded={(name) => {
          setPicked(name);
          setTab("instruments");
        }}
      />
      <NewAgent
        open={addingAgent}
        onOpenChange={setAddingAgent}
        instruments={instruments}
        simulator={hub.data?.simulator ?? null}
        found={agents.data}
      />
    </div>
  );
}
