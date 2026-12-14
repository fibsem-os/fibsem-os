import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

/** One tab: its key, or its key and what it shows. A null between tabs draws a
 * divider, for tabs that come in groups. */
export type TabItem<T extends string> = T | readonly [T, ReactNode] | null;

/** The look of a tab, for a row that cannot use Tabs (one whose tabs carry
 * their own buttons, such as a close). */
export const tabClass = (selected: boolean) =>
  cn(
    "-mb-px flex shrink-0 cursor-pointer items-center gap-1.5 border-0 border-b-2 bg-transparent px-0.5 py-1.5 text-[13px]",
    selected ? "border-primary text-foreground" : "border-transparent text-muted-foreground hover:text-foreground",
  );

/** A row of tabs: the one page-wide look for switching between views. `rule`
 * draws the line under the row, for tabs that head a panel. */
export function Tabs<T extends string>({
  items,
  value,
  onChange,
  label,
  rule = false,
  className,
}: {
  items: readonly TabItem<T>[];
  value: T;
  onChange: (key: T) => void;
  label?: string;
  rule?: boolean;
  className?: string;
}) {
  return (
    <div
      role="tablist"
      aria-label={label}
      className={cn(
        "flex min-w-0 items-stretch gap-4 overflow-x-auto pb-px",
        rule && "border-b border-border",
        className,
      )}
    >
      {items.map((item, i) => {
        if (item === null) return <span key={`divider-${i}`} className="my-1.5 w-px shrink-0 bg-border" aria-hidden />;
        const [key, shown] = typeof item === "string" ? [item, item] : item;
        return (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={key === value}
            className={tabClass(key === value)}
            onClick={() => onChange(key)}
          >
            {shown}
          </button>
        );
      })}
    </div>
  );
}
