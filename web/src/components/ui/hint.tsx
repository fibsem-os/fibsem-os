import { Info } from "lucide-react";
import { HoverCard } from "./hover-card";

/** An info icon that says *children* on hover, on keyboard focus or on a tap:
 * what a label means, kept out of the page's own text. */
export function Hint({ children }: { children: string }) {
  return (
    <HoverCard
      align="start"
      trigger={
        <button
          type="button"
          aria-label={children}
          className="inline-flex cursor-help rounded-sm border-0 bg-transparent p-0 text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
        >
          <Info size={13} aria-hidden />
        </button>
      }
    >
      <p className="m-0 text-[13px]">{children}</p>
    </HoverCard>
  );
}
