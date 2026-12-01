import * as CollapsiblePrimitive from "@radix-ui/react-collapsible";

// shadcn/ui's Collapsible: Radix's, which ties the trigger to the content
// (aria-expanded, aria-controls) and opens it from the keyboard.
export const Collapsible = CollapsiblePrimitive.Root;
export const CollapsibleTrigger = CollapsiblePrimitive.Trigger;
export const CollapsibleContent = CollapsiblePrimitive.Content;
