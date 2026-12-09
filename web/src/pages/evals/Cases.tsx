import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { CaseDetail, CaseRow, Key, casePath } from "./cases/types";
import { call } from "./ui";
import { Panel, Saver } from "./cases/parts";
import { Side } from "./Side";
import { CaseList, StatusIcon, useKey } from "./cases/CaseList";
import { PointsEditor } from "./cases/PointsEditor";
import { TargetEditor } from "./cases/TargetEditor";
import { PairEditor } from "./cases/PairEditor";
import { StopEditor } from "./cases/StopEditor";
import { ViewOnly } from "./cases/ViewOnly";
import { CaseBar, Info } from "./cases/Info";
import { ErrorLine } from "@/components/ui/status";
import { SETS_KEY, SetsButton } from "./cases/Sets";

// The cases: every case under the cases folders, viewed and its key edited in
// its task's own editor. Served by `python -m fibsem.ai.evals serve` on this
// computer, from the folders in its folder list (Folders, top right); a case
// is addressed by its ref, its id unless two folders hold that id. The
// picture is the page: the tools, the brief and where the case came from sit
// in a narrow column beside it.

export function CaseView({ id }: { id: string }) {
  const client = useQueryClient();
  const detail = useQuery({
    queryKey: ["evals-casebook", id],
    queryFn: () => call<CaseDetail>(casePath(id)),
  });
  const done = (next: CaseDetail) => {
    client.setQueryData(["evals-casebook", id], next);
    client.invalidateQueries({ queryKey: ["evals-casebook-list"] });
    // a set flags a case whose key or status changed since it joined
    client.invalidateQueries({ queryKey: SETS_KEY });
  };
  const save = useMutation({
    mutationFn: (key: Key) => call<CaseDetail>(`${casePath(id)}/key`, { key }),
    onSuccess: done,
  });
  const undo = useMutation({
    mutationFn: () => call<CaseDetail>(`${casePath(id)}/undo`, {}),
    onSuccess: done,
  });
  const mark = useMutation({
    mutationFn: (status: string) =>
      call<CaseDetail>(`${casePath(id)}/status`, { status }),
    onSuccess: done,
  });
  const park = useMutation({
    mutationFn: (reason: string | null) =>
      reason == null
        ? call<CaseDetail>(`${casePath(id)}/unpark`, {})
        : call<CaseDetail>(`${casePath(id)}/park`, { reason }),
    onSuccess: done,
  });
  const canMark =
    !!detail.data &&
    detail.data.status !== "ready" &&
    detail.data.key_status !== "parked" &&
    detail.data.problems.length === 0 &&
    !mark.isPending;
  useKey((key) => {
    if (key !== "r") return false;
    if (canMark) mark.mutate("ready");
    return true;
  });
  if (detail.isError) return <ErrorLine error={detail.error} className="p-4" />;
  if (!detail.data)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">Reading the case…</p>
    );
  const d = detail.data;
  const e = d.editor;
  const saver: Saver = {
    save: save.mutate,
    busy: save.isPending || undo.isPending,
    error: save.error ?? undo.error,
    undo: () => undo.mutate(),
    canUndo: d.edits > 0 && d.last?.action === "edit",
  };
  const info: Panel = (tools, scoring) => (
    <Info d={d} tools={tools} scoring={scoring} />
  );
  return (
    <div className="flex flex-col gap-3 p-4">
      <header className="flex items-center gap-2">
        <StatusIcon status={d.status} />
        <h2 className="m-0 truncate text-[15px] font-semibold">{d.id}</h2>
        <span className="ml-auto flex items-center gap-2 text-[12px]">
          {(mark.error || park.error) && (
            <span className="text-destructive">
              {String(mark.error ?? park.error)}
            </span>
          )}
          <SetsButton id={d.id} ready={d.status === "ready"} />
          <ParkButton
            parked={d.key_status === "parked"}
            busy={park.isPending}
            park={park.mutate}
          />
          {d.key_status === "parked" ? null : d.status === "ready" ? (
            <Button
              variant="ghost"
              disabled={mark.isPending}
              onClick={() => mark.mutate("draft")}
            >
              Back to draft
            </Button>
          ) : (
            <Button
              disabled={!canMark}
              title={
                d.problems.length
                  ? "Fix the key's problems first"
                  : "The key is right: use this case (R)"
              }
              onClick={() => mark.mutate("ready")}
            >
              Mark ready
            </Button>
          )}
        </span>
      </header>
      <CaseBar d={d} />
      {d.key_status === "parked" && (
        <div className="text-[12px] text-muted-foreground">
          Parked: {String(d.key.status ?? "").replace(/^parked:?\s*/i, "")}.
          Runs leave this case out.
        </div>
      )}
      {d.problems.map((p, i) => (
        <div key={i} className="text-[12px] text-destructive">
          {p}
        </div>
      ))}
      {e.kind === "points" && (
        <PointsEditor d={d} e={e} saver={saver} info={info} />
      )}
      {e.kind === "target" && (
        <TargetEditor d={d} e={e} saver={saver} info={info} />
      )}
      {e.kind === "pair" && (
        <PairEditor d={d} e={e} saver={saver} info={info} />
      )}
      {e.kind === "stop" && (
        <StopEditor d={d} e={e} saver={saver} info={info} />
      )}
      {e.kind === "view" && <ViewOnly d={d} e={e} info={info} />}
    </div>
  );
}

// Park sets a case aside with a reason (runs leave it out, Mark ready waits);
// Unpark takes it back as it was.
function ParkButton({
  parked,
  busy,
  park,
}: {
  parked: boolean;
  busy: boolean;
  park: (reason: string | null) => void;
}) {
  const [asking, setAsking] = useState(false);
  const [reason, setReason] = useState("");
  if (parked)
    return (
      <Button variant="ghost" disabled={busy} onClick={() => park(null)}>
        Unpark
      </Button>
    );
  if (!asking)
    return (
      <Button
        variant="ghost"
        title="Set this case aside: runs leave it out"
        onClick={() => setAsking(true)}
      >
        Park
      </Button>
    );
  const send = () => {
    if (!reason.trim()) return;
    park(reason.trim());
    setAsking(false);
    setReason("");
  };
  return (
    <form
      className="flex items-center gap-1"
      onSubmit={(ev) => {
        ev.preventDefault();
        send();
      }}
    >
      <input
        autoFocus
        value={reason}
        onChange={(ev) => setReason(ev.target.value)}
        onKeyDown={(ev) => ev.key === "Escape" && setAsking(false)}
        placeholder="Why park it?"
        className="h-7 w-56 rounded border border-border bg-transparent px-2 text-[12px]"
      />
      <Button type="submit" disabled={busy || !reason.trim()}>
        Park
      </Button>
      <Button variant="ghost" type="button" onClick={() => setAsking(false)}>
        Cancel
      </Button>
    </form>
  );
}

export function CasesView({ start = null }: { start?: string | null }) {
  const list = useQuery({
    queryKey: ["evals-casebook-list"],
    queryFn: () =>
      call<{ root: string; roots: string[]; cases: CaseRow[] }>("/evals/cases"),
  });
  const [picked, setPicked] = useState<string | null>(start);
  useEffect(() => {
    if (!picked && list.data?.cases.length) setPicked(list.data.cases[0].ref);
  }, [picked, list.data]);
  if (list.isError) return <ErrorLine error={list.error} className="p-4" />;
  if (!list.data)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">
        Reading the cases…
      </p>
    );
  if (!list.data.root)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">
        No cases folder yet: add one under Folders (top right), or run{" "}
        <code>python -m fibsem.ai.evals folders add CASES</code>.
      </p>
    );
  if (!list.data.cases.length)
    return (
      <p className="p-4 text-[13px] text-muted-foreground">
        No cases in {list.data.root} yet.
      </p>
    );
  return (
    <div className="flex min-h-0 flex-1 overflow-hidden">
      <Side>
        <CaseList rows={list.data.cases} picked={picked} pick={setPicked} />
      </Side>
      <div className="min-w-0 flex-1 overflow-y-auto">
        {picked && <CaseView key={picked} id={picked} />}
      </div>
    </div>
  );
}
