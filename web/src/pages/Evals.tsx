import { useState } from "react";
import { CasesView } from "@/pages/evals/Cases";
import { FoldersButton } from "@/pages/evals/Folders";
import { RunReview } from "@/pages/evals/RunReview";
import { RunsView } from "@/pages/evals/Runs";
import { ScoreView } from "@/pages/evals/Score";
import { Tabs } from "@/components/ui/tabs";

// The evals page, served by `python -m fibsem.ai.evals serve` on this
// computer, from the folders in its folder list (Folders, top right). Cases: each case viewed, its key edited, and feedback on it.
// Runs: every eval run, compared and followed over time, and the lab runs;
// a run opens in its review, and a case of it in the case review. Score: a
// real run's agent session, its results scored after the run.

const PAGES = ["Cases", "Runs", "Score"] as const;

export function EvalsPage() {
  const [page, setPage] = useState<(typeof PAGES)[number]>("Cases");
  return (
    <div className="flex h-full flex-col bg-background text-foreground">
      <header className="flex flex-wrap items-center gap-1 border-b border-border px-4 pt-2">
        <h1 className="m-0 mr-3 text-[15px] font-semibold">Evals</h1>
        <Tabs label="Evals" items={PAGES} value={page} onChange={setPage} />
        <span className="ml-auto pb-1">
          <FoldersButton />
        </span>
      </header>
      {page === "Cases" && <CasesView />}
      {page === "Score" && <ScoreView />}
      {page === "Runs" && (
        <RunsView
          review={({ run, caseId, also, back }) => (
            <RunReview
              run={run.id}
              caseId={caseId}
              also={also.map((r) => r.id)}
              back={back}
            />
          )}
        />
      )}
    </div>
  );
}
