import { Info } from "lucide-react";

/** An info icon that says *children* on hover: what a label means, kept out
 * of the page's own text. */
export function Hint({ children }: { children: string }) {
  return (
    <span title={children} className="inline-flex text-muted-foreground">
      <Info size={13} aria-label={children} />
    </span>
  );
}
