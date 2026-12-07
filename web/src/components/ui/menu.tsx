import { type ReactNode, useEffect } from "react";

export const MENU_ITEM =
  "w-full cursor-pointer rounded border-0 bg-transparent px-2.5 py-1.5 text-left text-[13px] text-foreground hover:bg-accent";

/** A small menu at a point of the window; a click elsewhere or Escape closes it. */
export function MenuAt({
  at,
  onClose,
  children,
  height = 140,
}: {
  at: { x: number; y: number };
  onClose: () => void;
  children: ReactNode;
  height?: number;
}) {
  useEffect(() => {
    const key = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, [onClose]);
  return (
    <>
      <div
        className="fixed inset-0 z-40"
        onClick={onClose}
        onContextMenu={(event) => {
          event.preventDefault();
          onClose();
        }}
      />
      <div
        role="menu"
        className="fixed z-50 flex w-40 flex-col rounded-md border border-border bg-popover p-1 shadow-lg"
        style={{ left: Math.min(at.x, innerWidth - 172), top: Math.min(at.y, innerHeight - height) }}
      >
        {children}
      </div>
    </>
  );
}
