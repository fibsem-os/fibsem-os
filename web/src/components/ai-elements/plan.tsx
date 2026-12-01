// Adapted from AI Elements' Plan (https://github.com/vercel/ai-elements),
// Copyright 2023 Vercel, Inc., Apache License 2.0. Changed: it takes the side
// panel's flat look rather than shadcn's Card, the title takes any children,
// and a plan being written pulses rather than shimmers, with no animation library.
import { ChevronsUpDown } from "lucide-react";
import { createContext, type ComponentProps, useContext, useMemo } from "react";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { cn } from "@/lib/utils";

const PlanContext = createContext<{ isStreaming: boolean } | null>(null);

function usePlan() {
  const context = useContext(PlanContext);
  if (!context) throw new Error("Plan components must be used within Plan");
  return context;
}

/** A plan that folds to its header. Open unless *defaultOpen* says otherwise. */
export function Plan({
  className,
  isStreaming = false,
  defaultOpen = true,
  ...props
}: ComponentProps<typeof Collapsible> & { isStreaming?: boolean }) {
  const value = useMemo(() => ({ isStreaming }), [isStreaming]);
  return (
    <PlanContext.Provider value={value}>
      <Collapsible data-slot="plan" defaultOpen={defaultOpen} className={cn("group/plan", className)} {...props} />
    </PlanContext.Provider>
  );
}

export function PlanHeader({ className, ...props }: ComponentProps<"div">) {
  return <div data-slot="plan-header" className={cn("flex items-center justify-between gap-2", className)} {...props} />;
}

export function PlanTitle({ className, ...props }: ComponentProps<"h4">) {
  const { isStreaming } = usePlan();
  return (
    <h4
      data-slot="plan-title"
      aria-busy={isStreaming || undefined}
      className={cn("m-0 text-[12px] font-semibold text-muted-foreground", isStreaming && "animate-pulse", className)}
      {...props}
    />
  );
}

export function PlanAction({ className, ...props }: ComponentProps<"div">) {
  return <div data-slot="plan-action" className={cn("flex shrink-0 items-center gap-1.5", className)} {...props} />;
}

export function PlanContent({ className, ...props }: ComponentProps<typeof CollapsibleContent>) {
  return <CollapsibleContent data-slot="plan-content" className={cn("mt-1.5", className)} {...props} />;
}

/** Folds the plan to its header, and opens it again. */
export function PlanTrigger({ className, ...props }: ComponentProps<typeof CollapsibleTrigger>) {
  return (
    <CollapsibleTrigger
      data-slot="plan-trigger"
      className={cn(
        "inline-flex size-6 cursor-pointer items-center justify-center rounded border-0 bg-transparent p-0 text-muted-foreground hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
        className,
      )}
      {...props}
    >
      <ChevronsUpDown size={14} aria-hidden />
      <span className="sr-only">Toggle plan</span>
    </CollapsibleTrigger>
  );
}
