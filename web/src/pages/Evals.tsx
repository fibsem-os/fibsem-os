import { useState } from "react";
import { CasesView } from "@/pages/evals/Cases";
import { FoldersButton } from "@/pages/evals/Folders";
import { LabRunsView } from "@/pages/evals/LabRuns";
import { SetsView } from "@/pages/evals/cases/Sets";
import { RunReview } from "@/pages/evals/RunReview";
import { RunsView } from "@/pages/evals/Runs";
import { ScoreView } from "@/pages/evals/Score";
import { Tabs } from "@/components/ui/tabs";

// The evals page, served by `python -m fibsem.ai.evals serve` on this
// computer, from the folders in its folder list (Folders, top right). Cases:
// each case viewed and its key edited, and the pinned case sets (Sets).
// Runs: every eval run, started, compared and followed over time, and the
// ablations runs compare; a run opens in its review, and a case of it in the
// case review. Lab: the real microscope runs (Lab runs), and a real run's
// agent session with its results scored after the run (Score).

const PAGES = ["Cases", "Runs", "Lab"] as const;
const CASE_TABS = ["Cases", "Sets"] as const;
const LAB_TABS = ["Lab runs", "Score"] as const;

export function EvalsPage() {
  const [page, setPage] = useState<(typeof PAGES)[number]>("Cases");
  // a case opened from the Sets tab
  const [opened, setOpened] = useState<string | null>(null);
  const [cases, setCases] = useState<(typeof CASE_TABS)[number]>("Cases");
  const [lab, setLab] = useState<(typeof LAB_TABS)[number]>("Lab runs");
  return (
    <div className="flex h-full flex-col bg-background text-foreground">
      <header className="flex flex-wrap items-center gap-1 border-b border-border px-4 pt-2">
        <h1 className="m-0 mr-3 text-[15px] font-semibold">Evals</h1>
        <Tabs label="Evals" items={PAGES} value={page} onChange={setPage} />
        <span className="ml-auto pb-1">
          <FoldersButton />
        </span>
      </header>
      {page === "Cases" && (
        <Tabs
          label="Cases"
          items={CASE_TABS}
          value={cases}
          onChange={setCases}
          rule
          className="px-4"
        />
      )}
      {page === "Cases" && cases === "Cases" && (
        <CasesView key={opened} start={opened} />
      )}
      {page === "Cases" && cases === "Sets" && (
        <SetsView
          open={(ref) => {
            setOpened(ref);
            setCases("Cases");
          }}
        />
      )}
      {page === "Lab" && (
        <Tabs
          label="Lab"
          items={LAB_TABS}
          value={lab}
          onChange={setLab}
          rule
          className="px-4"
        />
      )}
      {page === "Lab" && lab === "Lab runs" && <LabRunsView />}
      {page === "Lab" && lab === "Score" && <ScoreView />}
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
