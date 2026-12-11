import { useQuery } from "@tanstack/react-query";
import { Filter } from "lucide-react";
import { useEffect, useState } from "react";
import { Popup } from "@/components/ui/popup";
import { ImageViewer } from "@/components/images";
import { useMarkEditor } from "@/components/mark-for-agent";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { api } from "@/lib/api";
import { useFileRead } from "@/lib/files";
import * as fmt from "@/lib/format";
import type { ReviewItem, ReviewList } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Answer, SAYS, Scores, agentMarks, useAgentSend } from "./Scores";

type Show = "all" | "to_score" | ReviewItem["state"];
const SHOWS: { show: Show; name: string }[] = [
  { show: "all", name: "All" },
  { show: "waiting", name: "Waiting on you" },
  { show: "to_check", name: "To check" },
  { show: "to_score", name: "To score" },
  { show: "answered", name: "Answered" },
  { show: "done", name: "Done" },
];

const toScore = (i: ReviewItem) => !!i.score && !i.answer && !i.closed;
const shows = (i: ReviewItem, show: Show) => show === "all" || (show === "to_score" ? toScore(i) : i.state === show);

// A small dot says what an item wants: orange waits on the operator, grey asks for a look.
const DOT: Partial<Record<ReviewItem["state"], string>> = { waiting: "var(--fibsem-warn-color)", to_check: "var(--fibsem-text-muted-color)" };

/** GET /app/agent/review, read again on any news about the agent. */
export function useReview() {
  return useQuery({ queryKey: ["app/agent", "review"], queryFn: () => api<ReviewList>("/app/agent/review") });
}

/** What a fail of the kind *item* scores asks the operator to mark, as the app says. */
function useOnFail(item: ReviewItem) {
  return useReview().data?.kinds?.find((k) => k.name === item.score)?.on_fail;
}

function Picture({ path }: { path: string }) {
  const read = useFileRead(path, 480);
  const p = read.data?.preview;
  return (
    <span className="block aspect-[3/2] min-w-0 flex-1 overflow-hidden rounded bg-black">
      {p && <img className="block size-full object-cover" alt="" src={`data:image/jpeg;base64,${p.image_b64_jpeg}`} />}
    </span>
  );
}

function Row({ item, selected, onOpen }: { item: ReviewItem; selected: boolean; onOpen: () => void }) {
  const shown = item.images.slice(0, 2);
  const choice = item.answer?.choice;
  const line = [item.about, item.score, SAYS[item.state], choice && `${choice}${item.answer?.note ? `: “${item.answer.note}”` : ""}`]
    .filter(Boolean)
    .join(" · ");
  return (
    <button
      className={cn(
        "flex w-full cursor-pointer flex-col gap-1.5 border-0 border-t border-border bg-transparent px-4 py-3 text-left hover:bg-muted/40",
        selected && "bg-muted/40",
      )}
      onClick={onOpen}
    >
      {shown.length > 0 && (
        <span className="flex w-full gap-1.5">
          {shown.map((p) => (
            <Picture key={p} path={p} />
          ))}
          {shown.length === 1 && <span className="flex-1" />}
        </span>
      )}
      <span className="flex w-full items-baseline gap-2 text-[13px]">
        <span
          className="size-[7px] shrink-0 self-center rounded-full"
          style={{ background: DOT[item.state] ?? "transparent" }}
        />
        <span className="min-w-0 flex-1">{item.title}</span>
        <span className="text-[11.5px] text-muted-foreground tabular-nums">{fmt.clock(item.at)}</span>
      </span>
      {line && <span className="pl-[15px] text-[12px] text-muted-foreground">{line}</span>}
    </button>
  );
}

/** An item with no picture: the answer alone. */
function Plain({ item, onClose }: { item: ReviewItem; onClose: () => void }) {
  const editor = useMarkEditor(1, 1);
  const send = useAgentSend();
  const onFail = useOnFail(item);
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent title={item.title} className="w-[min(480px,calc(100vw-32px))]">
        <div className="px-4 pb-4">
          <Answer
            item={item}
            editor={editor}
            path=""
            channels={null}
            onDone={onClose}
            send={send}
            onFail={onFail}
          />
        </div>
      </DialogContent>
    </Dialog>
  );
}

function Viewer({ item, onClose }: { item: ReviewItem; onClose: () => void }) {
  const paths = item.images;
  const send = useAgentSend();
  const onFail = useOnFail(item);
  if (!paths.length) return <Plain item={item} onClose={onClose} />;
  return (
    <ImageViewer
      paths={paths}
      at={0}
      onClose={onClose}
      review={{
        title: item.title,
        agentMarks: (path: string) => agentMarks(item, path),
        panel: ({ editor, path, channels }) => (
          <Answer
            key={item.id}
            item={item}
            editor={editor}
            path={path}
            channels={channels}
            onDone={onClose}
            send={send}
            onFail={onFail}
          />
        ),
      }}
    />
  );
}

/** The Review tab: the agent's finished work, newest first, pictures on top; an
 * item opens in the image viewer, where the operator answers it. */
export function ReviewTab({ open }: { open?: { id: string } | null }) {
  const review = useReview();
  const send = useAgentSend();
  const [show, setShow] = useState<Show>("all");
  const [openId, setOpenId] = useState<string | null>(null);
  // An item picked elsewhere (the quick search) opens here; a new object each time, so picking it again reopens it.
  useEffect(() => {
    if (open) setOpenId(open.id);
  }, [open]);
  const items = [...(review.data?.items ?? [])].reverse();
  const shown = items.filter((i) => shows(i, show));
  const [scores, setScores] = useState(false);
  const missing = Object.values(review.data?.counts.scores ?? {}).some((t) => t.missing?.length);
  const anyScored = missing || items.some((i) => i.score);
  const opened = items.find((i) => i.id === openId);
  const count = review.data?.counts.all ?? 0;
  return (
    <div className="-mx-4 -my-3 flex flex-col">
      <div className="flex items-center gap-2 px-4 py-2 text-[12.5px] text-muted-foreground">
        <span className="flex-1">
          {count} item{count === 1 ? "" : "s"}
          {show !== "all" && ` · ${SHOWS.find((s) => s.show === show)?.name.toLowerCase()}`}
        </span>
        {anyScored && (
          <button
            className="cursor-pointer rounded border-0 bg-transparent px-1.5 py-0.5 text-[12.5px] text-muted-foreground hover:text-foreground"
            onClick={() => setScores(true)}
          >
            Scores
          </button>
        )}
        <Popup
          label="Show"
          align="right"
          side="below"
          trigger={(on, toggle) => (
            <button
              className={cn(
                "flex size-6 cursor-pointer items-center justify-center rounded border-0 bg-transparent text-muted-foreground hover:text-foreground",
                (on || show !== "all") && "text-foreground",
              )}
              aria-label="Filter"
              onClick={toggle}
            >
              <Filter size={14} />
            </button>
          )}
        >
          {(close) => (
            <div className="flex flex-col py-1">
              {SHOWS.map((s) => (
                <button
                  key={s.show}
                  className={cn(
                    "cursor-pointer border-0 bg-transparent px-3 py-1.5 text-left text-[13px] whitespace-nowrap hover:bg-muted",
                    s.show === show && "font-semibold",
                  )}
                  onClick={() => {
                    setShow(s.show);
                    close();
                  }}
                >
                  {s.name}
                </button>
              ))}
            </div>
          )}
        </Popup>
      </div>
      {shown.length === 0 && (
        <p className="m-0 px-4 py-3 text-[13px] text-muted-foreground">
          {count ? "Nothing here." : "The agent's finished work shows here, with its pictures."}
        </p>
      )}
      {shown.map((item) => (
        <Row key={item.id} item={item} selected={item.id === openId} onOpen={() => setOpenId(item.id)} />
      ))}
      {opened && <Viewer item={opened} onClose={() => setOpenId(null)} />}
      {scores && !opened && (
        <Scores
          items={items}
          counts={review.data?.counts.scores ?? {}}
          byScore={review.data?.counts.by_score ?? {}}
          kinds={review.data?.kinds ?? []}
          send={send}
          onClose={() => setScores(false)}
        />
      )}
    </div>
  );
}
