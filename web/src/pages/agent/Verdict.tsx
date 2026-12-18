import { Prose } from "@/lib/markdown";
import { cn } from "@/lib/utils";

/** What a Verifier put on the record in older runs: `[verdict] ` and then its
 * JSON on one line. It now writes a plain note on the item it judged; these
 * are read so older records still lay out. */
type Verdict = {
  decision?: unknown;
  subject?: unknown;
  agree?: unknown;
  concern?: unknown;
  flagged?: unknown;
  would_do?: unknown;
  evidence?: unknown;
};

const TAG = /^\s*\[verdict\]\s*(\{[\s\S]*\})\s*$/;

/** The verdict in a note's text, or null when the note is not one or its JSON
 * doesn't read: such a note shows as its plain text. */
export function verdictOf(text: string): Verdict | null {
  const found = TAG.exec(text);
  if (!found) return null;
  try {
    const said: unknown = JSON.parse(found[1]);
    return said && typeof said === "object" && !Array.isArray(said) ? (said as Verdict) : null;
  } catch {
    return null;
  }
}

const words = (v: unknown) => (typeof v === "string" ? v.trim() : "");
const list = (v: unknown) => (Array.isArray(v) ? v.map(words).filter(Boolean) : []);

/** A Verifier's verdict laid out: agrees or concern, what about, its concern,
 * what it would do, what it flagged, and the images it judged from folded. */
export function VerdictNote({ verdict, className }: { verdict: Verdict; className?: string }) {
  const agree = verdict.agree === true;
  const about = [words(verdict.decision), words(verdict.subject)].filter(Boolean).join(" · ");
  const flagged = list(verdict.flagged);
  const evidence = list(verdict.evidence);
  const wouldDo = words(verdict.would_do);
  const concern = words(verdict.concern);
  return (
    <div className={cn("flex flex-col gap-1.5", className)}>
      <div className="flex flex-wrap items-baseline gap-x-2 text-[13px]">
        {typeof verdict.agree === "boolean" && (
          <span
            className={cn(
              "rounded-full bg-muted px-2 py-px text-[12px] font-semibold",
              agree ? "text-[var(--fibsem-ok-color)]" : "text-[var(--fibsem-warn-color)]",
            )}
          >
            {agree ? "Agrees" : "Concern"}
          </span>
        )}
        {about && <span className="text-muted-foreground">{about}</span>}
      </div>
      {concern && <Prose text={concern} />}
      {flagged.length > 0 && (
        <p className="m-0">
          <span className="font-semibold">Flagged:</span> {flagged.join(", ")}
        </p>
      )}
      {wouldDo && (
        <div>
          <span className="font-semibold">Would do:</span>
          <Prose text={wouldDo} />
        </div>
      )}
      {evidence.length > 0 && (
        <details className="text-[12px] text-muted-foreground">
          <summary className="w-fit cursor-pointer hover:text-foreground">
            Judged from {evidence.length} {evidence.length === 1 ? "image" : "images"}
          </summary>
          <ul className="m-0 mt-1 list-none p-0 font-mono text-[11px]">
            {evidence.map((path) => (
              <li key={path} className="break-all">
                {path}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
