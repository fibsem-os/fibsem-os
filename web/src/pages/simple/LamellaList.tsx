import { type Chip, type SimpleLamella, toneClass } from "@/lib/simple";
import { cn } from "@/lib/utils";

/** The lamellae, each with the chip this step shows; one may be picked. */
export function LamellaList({
  lamellae,
  chip,
  picked,
  pick,
}: {
  lamellae: SimpleLamella[];
  chip: (lamella: SimpleLamella) => Chip;
  picked?: string | null;
  pick?: (name: string) => void;
}) {
  if (!lamellae.length) return <p className="m-0 text-[13px] text-muted-foreground">No lamellae yet.</p>;
  return (
    <ul className="m-0 flex list-none flex-col gap-0.5 overflow-auto p-0">
      {lamellae.map((lamella) => {
        const c = chip(lamella);
        return (
          <li key={lamella.id}>
            <button
              onClick={() => pick?.(lamella.name)}
              disabled={!pick}
              className={cn(
                "flex w-full flex-col rounded border-0 bg-transparent px-2 py-1.5 text-left text-foreground disabled:cursor-default",
                pick && "cursor-pointer hover:bg-accent",
                picked === lamella.name && "bg-accent",
                c.dimmed && "opacity-50",
              )}
            >
              <span className="flex items-center gap-2 text-[13px]">
                <span className="min-w-0 flex-1 truncate">{lamella.name}</span>
                <span className={cn("text-[12px]", toneClass(c.tone))}>{c.word}</span>
              </span>
              {c.line && <span className="truncate text-[12px] text-muted-foreground">{c.line}</span>}
            </button>
          </li>
        );
      })}
    </ul>
  );
}
