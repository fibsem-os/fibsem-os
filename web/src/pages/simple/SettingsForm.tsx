import { useQuery } from "@tanstack/react-query";
import { type ReactNode, useEffect, useState } from "react";
import { api } from "@/lib/api";
import * as fmt from "@/lib/format";
import type { LamellaSettings } from "@/lib/simple";

type Field = keyof LamellaSettings;

// A length shown in µm (or nm), saved in metres.
const UM = 1e6;
const NM = 1e9;

function NumberField({
  label,
  value,
  scale,
  unit,
  onSave,
  disabled,
}: {
  label: string;
  value: number | null | undefined;
  scale: number;
  unit: string;
  onSave: (value: number) => void;
  disabled: boolean;
}) {
  const shown = value == null ? "" : String(+(value * scale).toFixed(3));
  const [text, setText] = useState(shown);
  useEffect(() => setText(shown), [shown]);
  const save = () => {
    const number = Number(text);
    if (text !== shown && Number.isFinite(number) && number > 0) onSave(number / scale);
    else setText(shown);
  };
  return (
    <Row label={label}>
      <input
        value={text}
        disabled={disabled}
        inputMode="decimal"
        onChange={(event) => setText(event.target.value)}
        onBlur={save}
        onKeyDown={(event) => event.key === "Enter" && save()}
        className="w-20 rounded border border-input bg-background px-1.5 py-1 text-right text-[13px] text-foreground tabular-nums"
      />
      <span className="w-6 text-muted-foreground">{unit}</span>
    </Row>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="flex items-center gap-2">
      <span className="min-w-0 flex-1 text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

/** The FIB's currents, to pick from. */
function useCurrents(): number[] {
  const read = useQuery({
    queryKey: ["microscope/devices", "ion", "current", "metadata"],
    queryFn: () => api<{ choices: number[] | null }>("/microscope/devices/ion/current/metadata"),
    staleTime: Infinity,
  });
  return read.data?.choices ?? [];
}

function CurrentField({
  label,
  value,
  onSave,
  disabled,
}: {
  label: string;
  value: number | null | undefined;
  onSave: (value: number) => void;
  disabled: boolean;
}) {
  const choices = useCurrents();
  // The value as saved, when the list has nothing close to it.
  const near = (c: number) => value != null && Math.abs(c - value) <= 0.05 * value;
  const options = choices.some(near) || value == null ? choices : [...choices, value].sort((a, b) => a - b);
  const picked = options.find(near);
  return (
    <Row label={label}>
      <select
        value={picked ?? ""}
        disabled={disabled || !options.length}
        onChange={(event) => onSave(Number(event.target.value))}
        className="w-[6.5rem] rounded border border-input bg-background px-1 py-1 text-[13px] text-foreground"
      >
        {options.map((c) => (
          <option key={c} value={c}>
            {fmt.current(c)}
          </option>
        ))}
      </select>
    </Row>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-1.5">
      <h3 className="m-0 text-[12px] font-semibold text-muted-foreground">{title}</h3>
      {children}
    </section>
  );
}

/** The lamella's settings: the few a person changes, each saved as it is set. */
export function SettingsForm({
  settings,
  onSave,
  disabled,
}: {
  settings: LamellaSettings;
  onSave: (values: Partial<LamellaSettings>) => void;
  disabled: boolean;
}) {
  const set = (field: Field) => (value: number | boolean) => onSave({ [field]: value });
  return (
    <div className="flex flex-col gap-4">
      <NumberField
        label="Milling angle"
        value={settings.milling_angle}
        scale={1}
        unit="°"
        onSave={set("milling_angle")}
        disabled={disabled}
      />
      <Section title="Lamella">
        <NumberField
          label="Width"
          value={settings.width}
          scale={UM}
          unit="µm"
          onSave={set("width")}
          disabled={disabled}
        />
        <NumberField
          label="Final thickness"
          value={settings.final_thickness}
          scale={NM}
          unit="nm"
          onSave={set("final_thickness")}
          disabled={disabled}
        />
      </Section>
      <Section title="Rough Milling">
        <CurrentField
          label="Current"
          value={settings.rough_current}
          onSave={set("rough_current")}
          disabled={disabled}
        />
        <NumberField
          label="Depth"
          value={settings.rough_depth}
          scale={UM}
          unit="µm"
          onSave={set("rough_depth")}
          disabled={disabled}
        />
      </Section>
      <Section title="Polishing">
        <CurrentField
          label="Current"
          value={settings.polish_current}
          onSave={set("polish_current")}
          disabled={disabled}
        />
        <NumberField
          label="Depth"
          value={settings.polish_depth}
          scale={UM}
          unit="µm"
          onSave={set("polish_depth")}
          disabled={disabled}
        />
      </Section>
      <section className="flex flex-col gap-1.5">
        {(
          [
            ["stress_relief", "Stress relief"],
            ["fiducial", "Fiducial"],
          ] as const
        ).map(([field, label]) => (
          <label key={field} className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={settings[field]}
              disabled={disabled}
              onChange={(event) => set(field)(event.target.checked)}
            />
            {label}
          </label>
        ))}
      </section>
    </div>
  );
}
