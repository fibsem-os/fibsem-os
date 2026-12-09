import { useQuery } from "@tanstack/react-query";
import { type ReactNode, useState } from "react";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { Markdown, Prose } from "@/lib/markdown";
import { cn } from "@/lib/utils";
import { AgentFile, CaseDetail, casePath, imageUrl, taskName } from "./types";
import { enc } from "../ui";
import { Row, Section, folderName, size } from "./parts";

/** The side panel: the case (its tools, brief and details) or where it came
 * from, as two tabs. */
export function Info({
  d,
  tools,
  scoring,
}: {
  d: CaseDetail;
  tools: ReactNode;
  scoring?: ReactNode;
}) {
  const [tab, setTab] = useState<"case" | "files" | "experiment">("case");
  const [open, setOpen] = useState<AgentFile | null>(null);
  const { experiment, item } = d.source;
  const sessions = d.source.agent_sessions ?? [];
  return (
    <>
      <div className="flex gap-4 border-b border-border">
        {(["case", "files", "experiment"] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            className={cn(
              "-mb-px cursor-pointer border-0 border-b-2 bg-transparent px-0 pb-1.5 text-[12px] capitalize",
              tab === t
                ? "border-link text-foreground"
                : "border-transparent text-muted-foreground hover:text-foreground",
            )}
          >
            {t}
          </button>
        ))}
      </div>
      {tab === "case" ? (
        <>
          {tools}
          <Section title={d.brief_own ? "Brief (this case's own)" : "Brief"}>
            <Prose
              text={d.brief}
              className="leading-relaxed text-muted-foreground"
            />
          </Section>
          {scoring && <Section title="Scoring">{scoring}</Section>}
        </>
      ) : tab === "files" ? (
        <>
          <Section title="What the agent gets">
            <ul className="m-0 list-none p-0">
              {d.files.map((f) => (
                <li
                  key={f.name}
                  className="flex justify-between gap-3 py-0.5 font-mono text-[12px]"
                >
                  {f.kind && f.path ? (
                    <button
                      onClick={() => setOpen(f)}
                      className="cursor-pointer break-all border-0 bg-transparent p-0 text-left font-mono text-link hover:underline"
                    >
                      {f.name}
                    </button>
                  ) : (
                    <span className="break-all">{f.name}</span>
                  )}
                  <span className="shrink-0 text-muted-foreground">
                    {size(f.bytes)}
                  </span>
                </li>
              ))}
            </ul>
          </Section>
          {d.values.length > 0 && (
            <Section title="Values in the task" rows={d.values} />
          )}
          <FileView id={d.id} file={open} onClose={() => setOpen(null)} />
        </>
      ) : (
        <Section
          title=""
          rows={[
            ["Name", experiment?.name],
            ["Lamella", item?.name],
            ["Sample", d.sample],
            ["Instrument", d.instrument],
            ...sessions.map((s): Row => ["Agent session", s.id]),
            ["Experiment folder", experiment?.path],
            ["Id", experiment?.id],
          ]}
        />
      )}
    </>
  );
}

/** One of the agent's files, as it would read it: an image, or a text
 * file's text. */
export function FileView({
  id,
  file,
  onClose,
}: {
  id: string;
  file: AgentFile | null;
  onClose: () => void;
}) {
  const text = useQuery({
    queryKey: ["case-file", id, file?.path],
    enabled: file?.kind === "text" && !!file.path,
    queryFn: async () => {
      const r = await fetch(
        `${casePath(id)}/text?path=${enc(file?.path ?? "")}`,
      );
      if (!r.ok) throw new Error(await r.text());
      return r.text();
    },
  });
  return (
    <Dialog open={file != null} onOpenChange={(o) => !o && onClose()}>
      {file && (
        <DialogContent
          title={file.name}
          className="w-[min(1200px,calc(100vw-32px))]"
        >
          <div className="min-h-0 overflow-auto p-4">
            {file.kind === "image" && file.path ? (
              <img
                src={imageUrl(id, file.path)}
                alt={file.name}
                className="block h-auto max-w-full"
              />
            ) : file.name.endsWith(".md") && text.data != null ? (
              <div className="text-[13px]">
                <Markdown text={text.data} doc />
              </div>
            ) : (
              <pre className="m-0 whitespace-pre-wrap font-mono text-[12px] leading-snug">
                {text.isLoading
                  ? "Loading..."
                  : text.error
                    ? String(text.error)
                    : text.data}
              </pre>
            )}
          </div>
        </DialogContent>
      )}
    </Dialog>
  );
}

/** Under the name: what the case is, as one row of labels over values. */
export function CaseBar({ d }: { d: CaseDetail }) {
  const { run, simulator } = d.source;
  const rows: Row[] = [
    ["Task", taskName(d.task)],
    ["Kind", d.tier],
    ["Status", d.status],
    ["Key edits", d.edits ? String(d.edits) : null],
    ["Sim seed", simulator?.seed != null ? String(simulator.seed) : null],
    ["Made from", run?.folder],
    ["Case folder", d.folder],
  ];
  return (
    <div className="flex flex-wrap gap-x-7 gap-y-2 text-[12px]">
      {rows
        .filter(([, value]) => value)
        .map(([label, value], i) => (
          <span key={i} className="flex max-w-[24rem] min-w-0 flex-col">
            <span className="text-[11px] text-muted-foreground">{label}</span>
            <span className="truncate" title={value ?? undefined}>
              {label.endsWith("folder") || label === "Made from"
                ? folderName(value)
                : value}
            </span>
          </span>
        ))}
    </div>
  );
}
