import { Check } from "lucide-react";
import { useState, type ReactNode } from "react";

import { cn } from "@/lib/utils";

// A small Markdown: paragraphs, # headings, "-" or "1." lists, **bold**,
// *italic*, `code`, ``` code blocks, [links](url) and | tables |. React
// elements throughout, so nothing in a message is ever HTML.
// A document (`doc`, the agent's plan) also has larger headings, "- [ ]" boxes
// and pictures on their own line, ![caption](path).

const LINK = /(\[[^\]]+\]\([^)\s]+\))/g;

function code(text: string, key: number) {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*|(?<![\w*])\*[^\s*][^*]*(?<!\s)\*(?![\w*]))/g).map((part, i) =>
    part.startsWith("`") && part.endsWith("`") && part.length > 1 ? (
      <code key={`${key}-${i}`} className="rounded bg-accent px-1 text-[12px]">
        {part.slice(1, -1)}
      </code>
    ) : part.startsWith("**") && part.endsWith("**") && part.length > 3 ? (
      <b key={`${key}-${i}`} className="font-semibold text-foreground">
        {part.slice(2, -2)}
      </b>
    ) : part.startsWith("*") && part.endsWith("*") && part.length > 2 ? (
      <i key={`${key}-${i}`}>{part.slice(1, -1)}</i>
    ) : (
      part
    ),
  );
}

function inline(text: string): ReactNode[] {
  return text.split(LINK).flatMap((part, i) => {
    const link = part.match(/^\[([^\]]+)\]\(([^)\s]+)\)$/);
    if (!link) return code(part, i);
    const [, label, href] = link;
    // Only web links open; a path or a knowledge entry is named on hover.
    return /^https?:\/\//.test(href) ? (
      <a key={i} href={href} target="_blank" rel="noreferrer" className="text-link underline underline-offset-2">
        {label}
      </a>
    ) : (
      <span key={i} title={href} className="underline decoration-muted-foreground underline-offset-2">
        {label}
      </span>
    );
  });
}

// A message's headings stay close to its text; a document's are larger.
const CHAT_HEADINGS = [
  "mt-3 mb-1 text-[15px] font-semibold text-foreground",
  "mt-3 mb-1 text-[14px] font-semibold text-foreground",
  "mt-2 mb-0.5 text-[13px] font-semibold text-muted-foreground",
];

const HEADINGS = [
  "mt-1 mb-2 text-[17px] font-semibold",
  "mt-5 mb-1.5 border-b border-border pb-1 text-[14px] font-semibold",
  "mt-3 mb-1 text-[13px] font-semibold text-muted-foreground",
];

type Item = { text: string; box?: boolean };

// A row of a pipe table, "| a | b |", split into its cells.
const ROW = /^\s*\|.*\|\s*$/;
const RULE = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/;
const cells = (line: string) =>
  line
    .trim()
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((cell) => cell.trim());

function Table({ rows }: { rows: string[] }) {
  const [head, , ...body] = rows.map(cells);
  return (
    <div className="my-2 overflow-x-auto">
      <table className="border-collapse text-[13px] leading-snug">
        <thead>
          <tr>
            {head.map((cell, i) => (
              <th
                key={i}
                className="border-b border-border px-2.5 py-1.5 text-left align-bottom font-semibold text-foreground first:pl-0"
              >
                {inline(cell)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.map((row, r) => (
            <tr key={r} className="border-b border-border/60 last:border-0">
              {head.map((_, i) => (
                <td key={i} className="px-2.5 py-1.5 align-top first:pl-0">
                  {inline(row[i] ?? "")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Markdown({
  text,
  doc = false,
  picture,
}: {
  text: string;
  doc?: boolean;
  /** How a document draws ![caption](path). */
  picture?: (path: string, caption: string) => ReactNode;
}) {
  const out: ReactNode[] = [];
  let list: Item[] | null = null;
  // The number an ordered list starts at; null for a "-" list.
  let start: number | null = null;
  let para: string[] = [];
  let pictures: ReactNode[] = [];
  const flush = () => {
    if (para.length) {
      const lines = para;
      out.push(
        <p key={out.length} className="my-1">
          {lines.map((line, i) => (
            <span key={i}>
              {i > 0 && <br />}
              {inline(line)}
            </span>
          ))}
        </p>,
      );
      para = [];
    }
    if (list && start !== null) {
      const items = list;
      out.push(
        <ol key={out.length} start={start} className="my-1 list-decimal pl-6">
          {items.map((item, i) => (
            <li key={i}>{inline(item.text)}</li>
          ))}
        </ol>,
      );
      list = null;
      start = null;
    }
    if (list) {
      const items = list;
      const boxes = items.some((item) => item.box !== undefined);
      out.push(
        <ul key={out.length} className={boxes ? "my-1 flex list-none flex-col gap-1 p-0" : "my-1 list-disc pl-5"}>
          {items.map((item, i) =>
            item.box === undefined ? (
              <li key={i} className={boxes ? "ml-5 list-disc" : undefined}>
                {inline(item.text)}
              </li>
            ) : (
              <li key={i} className="flex gap-2">
                <span
                  role="checkbox"
                  aria-checked={item.box}
                  aria-label={item.text}
                  className="mt-[3px] flex size-[14px] shrink-0 items-center justify-center rounded-[3px] border border-muted-foreground/70 data-[on=true]:bg-muted-foreground/70 data-[on=true]:text-card"
                  data-on={item.box}
                >
                  {item.box && <Check size={11} strokeWidth={3} />}
                </span>
                <span className={item.box ? "text-muted-foreground" : undefined}>{inline(item.text)}</span>
              </li>
            ),
          )}
        </ul>,
      );
      list = null;
    }
    if (pictures.length) {
      out.push(
        <div key={out.length} className="my-2 flex flex-wrap gap-2">
          {pictures}
        </div>,
      );
      pictures = [];
    }
  };
  const lines = text.split("\n");
  for (let n = 0; n < lines.length; n++) {
    const line = lines[n];
    // A table: a header row, a "|---|---|" rule, then rows.
    if (ROW.test(line) && RULE.test(lines[n + 1] ?? "")) {
      flush();
      const rows = [line, lines[++n]];
      while (n + 1 < lines.length && ROW.test(lines[n + 1])) rows.push(lines[++n]);
      out.push(<Table key={out.length} rows={rows} />);
      continue;
    }
    // A code block: everything up to the closing ``` (or the end), as written.
    if (/^\s*```/.test(line)) {
      flush();
      const body: string[] = [];
      while (n + 1 < lines.length && !/^\s*```\s*$/.test(lines[n + 1])) body.push(lines[++n]);
      n++;
      out.push(
        <pre
          key={out.length}
          className="my-2 overflow-x-auto rounded bg-accent px-3 py-2 font-mono text-[12px] leading-snug whitespace-pre"
        >
          <code>{body.join("\n")}</code>
        </pre>,
      );
      continue;
    }
    const heading = line.match(/^(#{1,3})\s+(.+?)\s*#*\s*$/);
    const image = doc && picture && line.match(/^\s*!\[([^\]]*)\]\(([^)\s]+)\)\s*$/);
    const item = line.match(/^\s*[-*]\s+(.*)$/);
    const numbered = line.match(/^\s*(\d+)[.)]\s+(.*)$/);
    if (heading) {
      flush();
      const Tag = (["h2", "h3", "h4"] as const)[heading[1].length - 1];
      out.push(
        <Tag key={out.length} className={(doc ? HEADINGS : CHAT_HEADINGS)[heading[1].length - 1]}>
          {inline(heading[2])}
        </Tag>,
      );
    } else if (image) {
      if (para.length || list) flush();
      pictures.push(<span key={pictures.length}>{picture!(image[2], image[1])}</span>);
    } else if (numbered) {
      if (para.length || pictures.length || (list && start === null)) flush();
      start ??= Number(numbered[1]);
      (list ??= []).push({ text: numbered[2] });
    } else if (item) {
      if (para.length || pictures.length || start !== null) flush();
      const box = doc ? item[1].match(/^\[( |x|X)\]\s+(.*)$/) : null;
      (list ??= []).push(box ? { text: box[2], box: box[1] !== " " } : { text: item[1] });
    } else if (!line.trim()) flush();
    else {
      if (list || pictures.length) flush();
      para.push(line);
    }
  }
  flush();
  return <>{out}</>;
}

/** *text* without its Markdown marks, on one line: for a short preview where
 * the marks would only be noise (headings, lists, bold, code, links, tables). */
export function plain(text: string): string {
  return text
    .split("\n")
    .filter((line) => !/^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(line) && !/^\s*(```|---+\s*$)/.test(line))
    .map((line) =>
      line
        .replace(/^\s*(#{1,6}|>|[-*+]|\d+[.)])\s+/, "")
        .replace(/^\s*\|/, "")
        .replace(/\|\s*$/, "")
        .replace(/\s*\|\s*/g, " · ")
        .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
        .replace(/(\*\*|__|`)/g, "")
        .replace(/(^|\s)[*_]([^*_\s][^*_]*)[*_](?=\s|[.,;:!?]|$)/g, "$1$2")
        .trim(),
    )
    .filter(Boolean)
    .join(" ");
}

/** Text a person or the agent wrote (a message, an answer, a brief, a note), as
 * the Markdown they wrote it in. Text the app writes itself stays plain. A
 * `fold`ed text longer than a few lines shows its start with More. */
export function Prose({
  text,
  fold = false,
  className,
}: {
  text: string;
  fold?: boolean;
  className?: string;
}) {
  const [all, setAll] = useState(false);
  const long = fold && (text.length > 280 || text.split("\n").length > 6);
  return (
    <div className={cn("flex min-w-0 flex-col items-start gap-1", className)}>
      <div
        className={cn(
          "w-full min-w-0 break-words [&>:first-child]:mt-0 [&>:last-child]:mb-0",
          long && !all && "max-h-[7.5em] overflow-hidden [mask-image:linear-gradient(to_bottom,black_60%,transparent)]",
        )}
      >
        <Markdown text={text} />
      </div>
      {long && (
        <button
          className="cursor-pointer border-0 bg-transparent p-0 text-[12px] text-muted-foreground underline hover:text-foreground"
          onClick={() => setAll(!all)}
        >
          {all ? "Less" : "More"}
        </button>
      )}
    </div>
  );
}
