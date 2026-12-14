import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { ErrorLine, Reading } from "@/components/ui/status";
import { api } from "@/lib/api";
import { useEventLoop } from "@/lib/events";
import { useOpenExperiment } from "@/lib/experiment";
import * as fmt from "@/lib/format";
import { type SimpleState, useSimple, useSimpleActs } from "@/lib/simple";
import type { ExperimentEntry } from "@/lib/types";
import { cn } from "@/lib/utils";
import { ConnectionCard } from "./Microscope";
import { SiteSelection } from "./simple/SiteSelection";
import { LamellaeView } from "./simple/LamellaeView";
import { RunStep } from "./simple/RunStep";
import { SiteSetup } from "./simple/SiteSetup";

// The steps, in order; the Lamellae view sits apart, at the right end.
const STEPS = [
  ["selection", "Site Selection"],
  ["setup", "Site Setup"],
  ["mill", "Mill"],
  ["polish", "Polish"],
] as const;
type View = (typeof STEPS)[number][0] | "lamellae";
const VIEWS: string[] = [...STEPS.map(([key]) => key), "lamellae"];

// The step is in the address, so a reload stays on it.
function useView(): [View, (view: View) => void] {
  const read = () => {
    const asked = new URLSearchParams(location.search).get("step") ?? "";
    return (VIEWS.includes(asked) ? asked : "selection") as View;
  };
  const [view, setView] = useState<View>(read);
  const go = (next: View) => {
    history.replaceState(null, "", `${location.pathname}?step=${next}`);
    setView(next);
  };
  return [view, go];
}

/** Open an experiment: a new one, or one of the recent. */
function Landing({ connected }: { connected: boolean }) {
  const client = useQueryClient();
  const [name, setName] = useState("");
  const recent = useQuery({
    queryKey: ["app/experiment/recent"],
    queryFn: () => api<{ items: ExperimentEntry[] }>("/app/experiment/recent"),
  });
  const open = useMutation({
    mutationFn: ({ route, body }: { route: "create" | "load"; body: unknown }) =>
      api(`/app/experiment/${route}`, { method: "POST", body: JSON.stringify(body) }),
    onSuccess: () => client.invalidateQueries(),
  });
  return (
    <div className="mx-auto flex w-full max-w-md flex-col gap-6 p-8">
      <h2 className="m-0 text-lg font-semibold">AutoLamella</h2>
      {!connected && <ConnectionCard title="Microscope" />}
      <form
        className="flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          if (name.trim()) open.mutate({ route: "create", body: { name: name.trim() } });
        }}
      >
        <input
          value={name}
          onChange={(event) => setName(event.target.value)}
          placeholder="New experiment name"
          className="min-w-0 flex-1 rounded border border-input bg-background px-2 py-1.5 text-[13px] text-foreground"
        />
        <Button variant="primary" type="submit" disabled={!name.trim() || open.isPending}>
          New
        </Button>
      </form>
      {open.error && <ErrorLine error={open.error} />}
      <section className="flex flex-col gap-1">
        <h3 className="m-0 text-[13px] font-semibold text-muted-foreground">Recent</h3>
        {recent.isPending && <Reading />}
        {recent.error && <ErrorLine error={recent.error} />}
        {recent.data?.items.length === 0 && <p className="m-0 text-[13px] text-muted-foreground">None yet.</p>}
        {recent.data?.items
          .filter((entry) => entry.available)
          .slice(0, 8)
          .map((entry) => (
            <button
              key={entry.path}
              onClick={() => open.mutate({ route: "load", body: { path: entry.path } })}
              disabled={open.isPending}
              className="flex cursor-pointer items-center gap-2 rounded border-0 bg-transparent px-2 py-1.5 text-left text-[13px] text-foreground hover:bg-accent"
            >
              <span className="min-w-0 flex-1 truncate">{entry.name}</span>
              <span className="text-[12px] text-muted-foreground">
                {entry.num_items} · {fmt.ago(entry.created_at)}
              </span>
            </button>
          ))}
      </section>
    </div>
  );
}

function StepBar({ view, go }: { view: View; go: (view: View) => void }) {
  const tab = (key: View, label: string) => (
    <button
      key={key}
      onClick={() => go(key)}
      className={cn(
        "cursor-pointer border-0 border-b-2 bg-transparent px-3 py-2.5 text-[13px]",
        view === key
          ? "border-primary text-foreground"
          : "border-transparent text-muted-foreground hover:text-foreground",
      )}
    >
      {label}
    </button>
  );
  return (
    <nav className="flex items-center border-b border-border px-2">
      {STEPS.map(([key, label]) => tab(key, label))}
      <span className="flex-1" />
      {tab("lamellae", "Lamellae")}
    </nav>
  );
}

/** What runs now, and Stop. */
function Footer({ state }: { state: SimpleState }) {
  const { status } = useOpenExperiment();
  const { stop } = useSimpleActs();
  const workflow = status.data?.workflow;
  const progress = status.data?.progress;
  const line = workflow?.running
    ? [workflow.current_task, workflow.current_item, progress?.label].filter(Boolean).join(" · ")
    : `${state.lamellae.length} lamella${state.lamellae.length === 1 ? "" : "e"} · ${state.protocol}`;
  return (
    <footer className="flex items-center gap-3 border-t border-border px-4 py-2 text-[13px]">
      <span className="min-w-0 flex-1 truncate text-muted-foreground">{line}</span>
      {stop.error && <ErrorLine error={stop.error} />}
      {workflow?.running && (
        <Button variant="danger" onClick={() => stop.mutate()} disabled={stop.isPending}>
          Stop
        </Button>
      )}
    </footer>
  );
}

/** Simple mode: AutoLamella as guided steps over the protocol's normal run. */
export function SimplePage() {
  useEventLoop();
  const { status, open } = useOpenExperiment();
  const state = useSimple();
  const [view, go] = useView();
  if (status.isPending) return <Reading className="p-8" />;
  if (!open) return <Landing connected={!!status.data?.microscope_connected} />;
  if (state.error) return <ErrorLine error={state.error} className="p-8" />;
  if (!state.data) return <Reading className="p-8" />;
  return (
    <div className="flex h-full flex-col">
      <StepBar view={view} go={go} />
      <main className="flex min-h-0 flex-1">
        {view === "selection" && <SiteSelection state={state.data} next={() => go("setup")} />}
        {view === "setup" && <SiteSetup state={state.data} next={() => go("mill")} />}
        {view === "mill" && <RunStep state={state.data} phase="mill" />}
        {view === "polish" && <RunStep state={state.data} phase="polish" />}
        {view === "lamellae" && <LamellaeView state={state.data} />}
      </main>
      <Footer state={state.data} />
    </div>
  );
}
