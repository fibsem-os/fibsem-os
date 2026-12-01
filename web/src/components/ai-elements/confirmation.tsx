// Adapted from AI Elements' Confirmation (https://github.com/vercel/ai-elements),
// Copyright 2023 Vercel, Inc., Apache License 2.0. Changed: the state is our
// own ToolState rather than the AI SDK's, and the card is an <article> named
// by *aria-label* rather than an Alert, so it isn't read out on every redraw.
import { createContext, type ComponentProps, type ReactNode, useContext, useMemo } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { ToolState } from "./tool";

/** The person's answer: none yet, or approved or not, with why. */
export type Approval = { id: string; approved?: boolean; reason?: string } | undefined;

const ConfirmationContext = createContext<{ approval: Approval; state: ToolState } | null>(null);

function useConfirmation() {
  const context = useContext(ConfirmationContext);
  if (!context) throw new Error("Confirmation components must be used within Confirmation");
  return context;
}

const answered = (state: ToolState) =>
  state === "approval-responded" || state === "output-denied" || state === "output-available";

/** A card asking the person to approve something: nothing until there is something to approve. */
export function Confirmation({
  className,
  approval,
  state,
  ...props
}: ComponentProps<"article"> & { approval?: Approval; state: ToolState }) {
  const value = useMemo(() => ({ approval, state }), [approval, state]);
  if (!approval || state === "input-streaming" || state === "input-available") return null;
  return (
    <ConfirmationContext.Provider value={value}>
      <article data-slot="confirmation" className={cn("flex flex-col gap-2", className)} {...props} />
    </ConfirmationContext.Provider>
  );
}

export function ConfirmationTitle({ className, ...props }: ComponentProps<"span">) {
  return <span data-slot="confirmation-title" className={className} {...props} />;
}

/** Shown only while the approval is asked for. */
export function ConfirmationRequest({ children }: { children?: ReactNode }) {
  const { state } = useConfirmation();
  return state === "approval-requested" ? children : null;
}

/** Shown only once approved. */
export function ConfirmationAccepted({ children }: { children?: ReactNode }) {
  const { approval, state } = useConfirmation();
  return approval?.approved && answered(state) ? children : null;
}

/** Shown only once refused. */
export function ConfirmationRejected({ children }: { children?: ReactNode }) {
  const { approval, state } = useConfirmation();
  return approval?.approved === false && answered(state) ? children : null;
}

/** The buttons, shown only while the approval is asked for. */
export function ConfirmationActions({ className, ...props }: ComponentProps<"div">) {
  const { state } = useConfirmation();
  if (state !== "approval-requested") return null;
  return <div data-slot="confirmation-actions" className={cn("flex flex-wrap items-center gap-2", className)} {...props} />;
}

export function ConfirmationAction(props: ComponentProps<typeof Button>) {
  return <Button type="button" {...props} />;
}
