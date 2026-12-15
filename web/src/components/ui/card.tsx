import type { HTMLAttributes, ReactNode } from "react";
import { cn } from "@/lib/utils";

export function Card({ className, ...props }: HTMLAttributes<HTMLElement>) {
  return <section className={cn("rounded-md border border-border bg-card px-4 py-3.5", className)} {...props} />;
}

export function CardTitle({ className, ...props }: HTMLAttributes<HTMLHeadingElement>) {
  return <h2 className={cn("m-0 text-[13px] font-semibold text-muted-foreground", className)} {...props} />;
}

/** Label and value pairs, the labels muted. */
export function Facts({ rows, className }: { rows: [string, ReactNode][]; className?: string }) {
  return (
    <dl className={cn("m-0 grid grid-cols-[auto_minmax(0,1fr)] gap-x-3.5 gap-y-1.5 text-[13px]", className)}>
      {rows.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="m-0 text-right tabular-nums break-words">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** One part of a card that lists parts (Microscope, App, Agent), its label
 * muted on the left. Its content brings its own vertical padding. */
export function PartRow({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="grid grid-cols-1 sm:grid-cols-[96px_minmax(0,1fr)] sm:gap-3">
      <span className="pt-2.5 text-[13px] text-muted-foreground">{label}</span>
      <div className="flex min-w-0 flex-col">{children}</div>
    </div>
  );
}
