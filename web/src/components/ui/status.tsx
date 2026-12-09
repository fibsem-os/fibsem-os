import { cn } from "@/lib/utils";

/** What a failed call said, whatever it threw. */
export const messageOf = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** The line a part of a page shows while its data is on the way. */
export function Reading({ className }: { className?: string }) {
  return <p className={cn("m-0 text-[13px] text-muted-foreground", className)}>Reading…</p>;
}

/** The line a part of a page shows when its call failed. */
export function ErrorLine({ error, className }: { error: unknown; className?: string }) {
  return <p className={cn("m-0 text-[13px] text-destructive", className)}>{messageOf(error)}</p>;
}
