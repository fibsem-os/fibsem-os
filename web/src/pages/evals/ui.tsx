import { Search } from "lucide-react";

// What the evals pages share: the server call, search, dropdowns, bars and
// how times and fractions read, so every page looks and reads the same.

/** GET *path*, or POST *body* as JSON to it; the server's detail on an error. */
export async function call<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers:
      body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok)
    throw new Error(
      (await response.json().catch(() => null))?.detail ?? response.statusText,
    );
  return response.json();
}

export const enc = encodeURIComponent;

/** The look of every dropdown on the evals pages. */
export const SELECT =
  "rounded border border-input bg-accent px-2 py-1 text-[13px] text-foreground";

export function SearchBox({
  value,
  set,
  label,
  className = "",
}: {
  value: string;
  set: (value: string) => void;
  label: string;
  className?: string;
}) {
  return (
    <label
      className={`flex min-w-0 items-center gap-1.5 rounded border border-input px-2 py-1 text-muted-foreground focus-within:border-primary ${className}`}
    >
      <Search size={14} className="shrink-0" />
      <input
        value={value}
        onChange={(e) => set(e.target.value)}
        placeholder="Search"
        aria-label={label}
        className="min-w-0 flex-1 border-0 bg-transparent text-[13px] text-foreground outline-none"
      />
    </label>
  );
}

/** A filter: one of *options*, or all of them when empty. */
export function Filter({
  label,
  value,
  options,
  set,
}: {
  label: string;
  value: string;
  options: string[];
  set: (value: string) => void;
}) {
  return (
    <select
      aria-label={label}
      value={value}
      onChange={(e) => set(e.target.value)}
      className={SELECT}
    >
      <option value="">{label}: all</option>
      {options.map((o) => (
        <option key={o} value={o}>
          {o}
        </option>
      ))}
    </select>
  );
}

/** A horizontal bar filled to *fraction* (0 to 1). */
export function Bar({
  fraction,
  colour,
}: {
  fraction: number;
  colour: string;
}) {
  return (
    <span className="h-3 flex-1 rounded-sm bg-accent">
      <span
        className="block h-3 rounded-sm"
        style={{
          width: `${Math.round(Math.min(1, Math.max(0, fraction)) * 100)}%`,
          background: colour,
        }}
      />
    </span>
  );
}

/** Seconds as minutes, or hours and minutes past an hour. */
export function duration(seconds: number | null | undefined): string {
  if (seconds == null) return "–";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")}`;
}

export const percent = (value: number | null | undefined) =>
  value == null ? "–" : `${Math.round(value * 100)}%`;

export const fraction = (part: number, whole: number) =>
  whole ? `${part}/${whole}` : "–";

export function Dot({ colour, title }: { colour: string; title: string }) {
  return (
    <span
      title={title}
      className="inline-block h-2 w-2 shrink-0 rounded-full"
      style={{ background: colour }}
    />
  );
}
