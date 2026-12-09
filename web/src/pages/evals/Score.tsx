import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import type { ReviewList } from "@/lib/types";
import { cn } from "@/lib/utils";
import { type Due, dueId, type Send, Scores } from "@/pages/agent/Scores";
import { call, enc, SearchBox } from "@/pages/evals/ui";

// Score: a real run scored after it, with no agent or microscope. Every agent
// session on this computer, and in any listed folder that holds sessions (a
// copy from the microscope computer), newest first; one opens in the Agent page's Scores
// window, its answers kept in the session's own review list (and so read by
// the Agent page and `import-run`), never sent to an agent.

interface Session {
  id: string;
  folder: string;
  started: string | null;
  running: boolean;
  playbook: string;
  goal: string;
  experiment: { name: string; path: string | null };
  items: number;
  scored: number;
  to_score: number;
}

type Opened = Session & ReviewList & { missing: Due[] };

const when = (iso: string | null) => (iso ? iso.slice(0, 16).replace("T", " ") : "");

export function ScoreView() {
  const [picked, setPicked] = useState<string | null>(null);
  if (picked) return <ScoreSession id={picked} back={() => setPicked(null)} />;
  return <SessionList pick={setPicked} />;
}

function SessionList({ pick }: { pick: (id: string) => void }) {
  const sessions = useQuery({
    queryKey: ["evals-score-sessions"],
    queryFn: () => call<{ folders: string[]; sessions: Session[] }>("/evals/score/sessions"),
  });
  const [text, setText] = useState("");
  const all = sessions.data?.sessions ?? [];
  const shown = all.filter((s) =>
    [s.experiment.name, s.playbook, s.goal, s.id, s.started ?? ""]
      .join(" ")
      .toLowerCase()
      .includes(text.toLowerCase()),
  );
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-4 py-3 text-[13px]">
      <div className="flex items-center gap-3">
        <SearchBox value={text} set={setText} label="Search sessions" className="w-[280px]" />
        <span className="flex-1 truncate text-muted-foreground">
          {sessions.data ? `Agent sessions in ${sessions.data.folders.join(", ")}` : ""}
        </span>
      </div>
      {sessions.error && <p className="m-0 text-destructive">{String(sessions.error)}</p>}
      {sessions.data && all.length === 0 && (
        <p className="m-0 text-muted-foreground">
          No agent sessions here. To score a copy from another computer, add its sessions
          folder and its experiments folder under Folders.
        </p>
      )}
      {shown.length > 0 && (
        <table className="w-full border-collapse tabular-nums">
          <thead>
            <tr className="text-left text-[12px] text-muted-foreground">
              <th className="py-1 pr-3 font-normal">Started</th>
              <th className="py-1 pr-3 font-normal">Experiment</th>
              <th className="py-1 pr-3 font-normal">Playbook</th>
              <th className="py-1 pr-3 font-normal">Goal</th>
              <th className="py-1 pr-3 text-right font-normal">Answered</th>
              <th className="py-1 pr-3 text-right font-normal">To score</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((s) => (
              <tr
                key={s.id}
                className="cursor-pointer border-t border-border hover:bg-muted/40"
                onClick={() => pick(s.id)}
              >
                <td className="py-1.5 pr-3 whitespace-nowrap">{when(s.started)}</td>
                <td className="py-1.5 pr-3">{s.experiment.name || <span className="text-muted-foreground">None</span>}
                  {s.experiment.name && !s.experiment.path && (
                    <span className="text-muted-foreground"> · not found: add its folder under Folders</span>
                  )}</td>
                <td className="py-1.5 pr-3">{s.playbook}</td>
                <td className="max-w-[420px] truncate py-1.5 pr-3 text-muted-foreground">
                  {s.running ? "Running · " : ""}
                  {s.goal}
                </td>
                <td className="py-1.5 pr-3 text-right">{s.scored}</td>
                <td className={cn("py-1.5 pr-3 text-right", !s.to_score && "text-muted-foreground")}>
                  {s.to_score}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}

function ScoreSession({ id, back }: { id: string; back: () => void }) {
  const client = useQueryClient();
  const key = ["evals-score-session", id];
  const opened = useQuery({
    queryKey: key,
    queryFn: () => call<Opened>(`/evals/score/sessions/${enc(id)}`),
  });
  const data = opened.data;
  // A stand-in for a result with no item is added and answered; any other item answered.
  const send: Send = async (item, given) => {
    const base = `/evals/score/sessions/${enc(id)}/items`;
    const due = data?.missing.find((d) => dueId(d.kind, d.name) === item.id);
    try {
      if (due) await call(base, { kind: due.kind, name: due.name, ...given });
      else await call(`${base}/${enc(item.id)}/answer`, given);
    } finally {
      await client.invalidateQueries({ queryKey: key });
      await client.invalidateQueries({ queryKey: ["evals-score-sessions"] });
    }
  };
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex items-baseline gap-2 border-b border-border px-4 py-2 text-[13px]">
        <button
          className="cursor-pointer border-0 bg-transparent p-0 text-muted-foreground hover:text-foreground"
          onClick={back}
        >
          Score
        </button>
        <span className="text-muted-foreground">›</span>
        <span className="font-semibold">{data?.experiment.name || id}</span>
        <span className="flex-1 truncate text-muted-foreground">
          {data && [when(data.started), data.playbook].filter(Boolean).join(" · ")}
        </span>
        {data?.running && (
          <span className="text-muted-foreground">Still running: score it on its Agent page.</span>
        )}
      </div>
      {opened.error && <p className="m-0 px-4 py-3 text-[13px] text-destructive">{String(opened.error)}</p>}
      {data && (
        <Scores
          items={[...data.items].reverse()}
          counts={data.counts.scores ?? {}}
          byScore={data.counts.by_score ?? {}}
          kinds={data.kinds ?? []}
          send={send}
          due={data.missing}
          after
        />
      )}
    </div>
  );
}
