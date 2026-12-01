// Adapted from AI Elements' Tool (https://github.com/vercel/ai-elements),
// Copyright 2023 Vercel, Inc., Apache License 2.0. Changed: the states are a
// type of our own rather than the AI SDK's, the header takes any children, the
// status is an icon with its name for screen readers rather than a badge, and
// the input is plain JSON rather than highlighted code.
import { CheckCircle, ChevronDown, Circle, Clock, Loader, XCircle } from "lucide-react";
import type { ComponentProps, ReactNode } from "react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

/** A tool call's state, named as AI Elements names it. */
export type ToolState =
  | "input-streaming"
  | "input-available"
  | "approval-requested"
  | "approval-responded"
  | "output-available"
  | "output-error"
  | "output-denied";

const LABELS: Record<ToolState, string> = {
  "input-streaming": "Pending",
  "input-available": "Running",
  "approval-requested": "Awaiting approval",
  "approval-responded": "Responded",
  "output-available": "Completed",
  "output-error": "Error",
  "output-denied": "Denied",
};

const ICONS: Record<ToolState, ReactNode> = {
  "input-streaming": <Circle size={12} />,
  "input-available": <Loader size={12} className="animate-spin" />,
  "approval-requested": <Clock size={12} className="text-[var(--fibsem-warn-color)]" />,
  "approval-responded": <CheckCircle size={12} className="text-link" />,
  "output-available": <CheckCircle size={12} className="text-[var(--fibsem-ok-color)]" />,
  "output-error": <XCircle size={12} className="text-destructive" />,
  "output-denied": <XCircle size={12} className="text-[var(--fibsem-warn-color)]" />,
};

/** The state as an icon, which says its name to a screen reader and on hover. */
export function ToolStatus({ state, className }: { state: ToolState; className?: string }) {
  return (
    <span role="img" aria-label={LABELS[state]} title={LABELS[state]} className={cn("inline-flex shrink-0", className)}>
      {ICONS[state]}
    </span>
  );
}

export function Tool({ className, ...props }: ComponentProps<typeof Collapsible>) {
  return <Collapsible data-slot="tool" className={cn("group w-full", className)} {...props} />;
}

/** What opens the call: its words and a chevron that turns when open. */
export function ToolHeader({ className, children, ...props }: ComponentProps<typeof CollapsibleTrigger>) {
  return (
    <CollapsibleTrigger
      data-slot="tool-trigger"
      className={cn(
        "inline-flex cursor-pointer items-center gap-1 border-0 bg-transparent p-0 text-left text-foreground",
        className,
      )}
      {...props}
    >
      {children}
      <ChevronDown
        size={12}
        aria-hidden
        className="shrink-0 text-muted-foreground transition-transform group-data-[state=open]:rotate-180"
      />
    </CollapsibleTrigger>
  );
}

export function ToolContent({ className, ...props }: ComponentProps<typeof CollapsibleContent>) {
  return <CollapsibleContent data-slot="tool-content" className={cn("flex flex-col gap-2 py-1", className)} {...props} />;
}

const json = (value: unknown) => (typeof value === "string" ? value : JSON.stringify(value, null, 2));

function Block({ heading, children, className }: { heading: ReactNode; children: string; className?: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <div className="text-[11px] font-medium tracking-wide text-muted-foreground uppercase">{heading}</div>
      <pre className={cn("m-0 overflow-x-auto rounded-md bg-accent/50 px-2.5 py-2 font-mono text-[12px]", className)}>
        {children}
      </pre>
    </div>
  );
}

/** The call's arguments. *name* is the tool's, shown beside the heading. */
export function ToolInput({ input, name }: { input: unknown; name?: string }) {
  return (
    <Block
      heading={
        <>
          Parameters
          {name && <span className="ml-1.5 font-mono tracking-normal normal-case">{name}</span>}
        </>
      }
    >
      {json(input)}
    </Block>
  );
}

/** The call's answer, or its error; nothing when it has neither. */
export function ToolOutput({ output, errorText }: { output?: unknown; errorText?: string }) {
  if (output == null && !errorText) return null;
  return (
    <Block heading={errorText ? "Error" : "Result"} className={errorText ? "bg-destructive/10 text-destructive" : ""}>
      {errorText ?? json(output)}
    </Block>
  );
}
