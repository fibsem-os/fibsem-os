import { type ReactNode, useState } from "react";
import { Tabs } from "@/components/ui/tabs";

/** The right-hand panel every step has, as in AutoLamella: its tabs, and the
 * step's actions kept at the bottom whichever tab is open. */
export function Panel({
  tabs,
  actions,
  value,
  onChange,
}: {
  tabs: [string, string, ReactNode][];
  actions?: ReactNode;
  value?: string;
  onChange?: (key: string) => void;
}) {
  const [own, setOwn] = useState(tabs[0][0]);
  const open = value ?? own;
  const setOpen = onChange ?? setOwn;
  const shown = tabs.find(([key]) => key === open) ?? tabs[0];
  return (
    <aside className="flex w-72 shrink-0 flex-col gap-3 border-l border-border p-4 text-[13px]">
      <Tabs items={tabs.map(([key, label]) => [key, label] as const)} value={shown[0]} onChange={setOpen} rule />
      <div className="flex min-h-0 flex-col gap-2 overflow-auto">{shown[2]}</div>
      {actions && <div className="mt-auto flex flex-col gap-2">{actions}</div>}
    </aside>
  );
}
