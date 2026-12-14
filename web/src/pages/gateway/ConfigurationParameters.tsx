import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api } from "@/lib/api";
import * as fmt from "@/lib/format";
import { cn } from "@/lib/utils";
import { FIELD } from "@/pages/gateway/AgentCard";

export type Values = Record<string, unknown>;

interface Choices {
  source: "app" | "simulator" | "saved";
  fields: Record<string, { choices: unknown[] | null; limits: { min?: number | null; max?: number | null } | null }>;
}

/** How a number shows in its box: the unit inside it and the scale from SI. */
export interface Shown {
  label: string;
  unit?: string;
  scale?: number;
  words?: (value: unknown) => string;
  // An emptied box sets the value to null rather than keeping it.
  clearable?: boolean;
}

const resolution = (v: unknown) => (Array.isArray(v) ? `${v[0]} × ${v[1]}` : String(v ?? ""));

const FIELDS: Record<string, Shown> = {
  "electron.voltage": { label: "Voltage", unit: "kV", scale: 1e3, words: (v) => fmt.voltage(v as number) },
  "electron.current": { label: "Current", unit: "pA", scale: 1e-12, words: (v) => fmt.current(v as number) },
  "electron.detector_type": { label: "Detector" },
  "electron.detector_mode": {
    label: "Mode",
    words: (v) =>
      String(v ?? "")
        .replace(/(?<=[a-z])(?=[A-Z])/g, " ")
        .replace(/ [A-Z]/g, (c) => c.toLowerCase()),
  },
  "ion.voltage": { label: "Voltage", unit: "kV", scale: 1e3, words: (v) => fmt.voltage(v as number) },
  "ion.current": { label: "Current", unit: "pA", scale: 1e-12, words: (v) => fmt.current(v as number) },
  "ion.detector_type": { label: "Detector" },
  "ion.column_tilt": { label: "Column tilt", unit: "°" },
  "stage.shuttle_pre_tilt": { label: "Shuttle pre-tilt", unit: "°" },
  "stage.rotation_reference": { label: "Rotation reference", unit: "°" },
  "electron.eucentric_height": { label: "Eucentric height (SEM)", unit: "mm", scale: 1e-3 },
  "ion.eucentric_height": { label: "Eucentric height (FIB)", unit: "mm", scale: 1e-3 },
  "imaging.resolution": { label: "Resolution", words: resolution },
  "imaging.hfw": { label: "Field width", unit: "µm", scale: 1e-6 },
  "imaging.dwell_time": { label: "Dwell time", unit: "µs", scale: 1e-6 },
  "imaging.beam_type": { label: "Beam", words: (v) => (v === "ION" ? "Ion" : "Electron") },
};

const COLUMNS: [string, string[], string[]][] = [
  ["Electron", ["electron.voltage", "electron.current", "electron.detector_type", "electron.detector_mode"], []],
  ["Ion", ["ion.voltage", "ion.current", "ion.detector_type", "ion.column_tilt"], []],
  [
    "Stage",
    ["stage.shuttle_pre_tilt", "stage.rotation_reference", "electron.eucentric_height", "ion.eucentric_height"],
    [],
  ],
  [
    "Imaging",
    ["imaging.resolution", "imaging.hfw", "imaging.dwell_time", "imaging.beam_type"],
    ["imaging.autocontrast", "imaging.save"],
  ],
];

const SWITCH_WORDS: Record<string, string> = {
  apply_on_connect: "Apply these parameters when the app connects",
  beams_on_at_connect: "Turn the beams on when the app connects",
  "imaging.autocontrast": "Auto contrast",
  "imaging.save": "Save each image",
};

const SOURCE_WORDS: Record<string, string> = {
  simulator: "Choices read from the simulator.",
  app: "Choices read from the running app.",
  saved: "The app isn't connected with this configuration, so these are the saved values.",
};

/** The values a session starts from, and the columns' and stage's facts:
 * pickers with the microscope's own choices where it gives them. */
export function ParametersTab({
  name,
  values,
  setValues,
}: {
  name: string;
  values: Values;
  setValues: (values: Values) => void;
}) {
  const choices = useQuery({
    queryKey: ["gateway/configurations", name, "choices"],
    queryFn: () => api<Choices>(`/gateway/configurations/${encodeURIComponent(name)}/choices`),
    staleTime: 60_000,
  });
  const set = (key: string, value: unknown) => setValues({ ...values, [key]: value });
  const fields = choices.data?.fields ?? {};
  return (
    <div className="flex flex-col gap-3 pt-2">
      <div className="flex flex-wrap gap-x-6 gap-y-1.5">
        {["apply_on_connect", "beams_on_at_connect"].map((key) => (
          <Switch key={key} name={key} values={values} set={set} />
        ))}
      </div>
      <p className="m-0 text-xs text-muted-foreground">
        {choices.isPending
          ? "Reading the microscope's choices…"
          : choices.error
            ? (choices.error as Error).message
            : SOURCE_WORDS[choices.data.source]}
      </p>
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {COLUMNS.map(([title, keys, switches]) => (
          <div key={title} className="flex flex-col gap-2.5">
            <div className="text-[13px] font-semibold">{title}</div>
            {keys.map((key) => (
              <Field key={key} name={key} value={values[key]} options={fields[key]} set={(v) => set(key, v)} />
            ))}
            {switches.map((key) => (
              <Switch key={key} name={key} values={values} set={set} />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}

export function Switch({
  name,
  values,
  set,
  words = SWITCH_WORDS[name],
}: {
  name: string;
  values: Values;
  set: (key: string, value: unknown) => void;
  words?: string;
}) {
  return (
    <label className="flex items-center gap-2 text-[13px] text-foreground">
      <input type="checkbox" checked={values[name] === true} onChange={(e) => set(name, e.target.checked)} />
      {words}
    </label>
  );
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

export function Field({
  name,
  value,
  options,
  set,
  shown = FIELDS[name],
}: {
  name: string;
  value: unknown;
  options?: Choices["fields"][string];
  set: (value: unknown) => void;
  shown?: Shown;
}) {
  const list = options?.choices ?? null;
  const words = shown.words ?? ((v: unknown) => String(v ?? ""));
  return (
    <label className="flex flex-col gap-1 text-xs text-muted-foreground">
      {shown.label}
      {list ? (
        <select
          value={list.findIndex((c) => same(c, value))}
          onChange={(e) => set(list[Number(e.target.value)])}
          className={cn(FIELD, "w-full")}
        >
          {!list.some((c) => same(c, value)) && <option value={-1}>{value == null ? "not set" : words(value)}</option>}
          {list.map((c, i) => (
            <option key={i} value={i}>
              {words(c)}
            </option>
          ))}
        </select>
      ) : name === "imaging.resolution" ? (
        <Box text={resolution(value)} parse={parseResolution} set={set} />
      ) : typeof value === "string" || shown.unit === undefined ? (
        <input value={String(value ?? "")} onChange={(e) => set(e.target.value)} className={cn(FIELD, "w-full")} />
      ) : (
        <Box
          text={value == null ? "" : String(+((value as number) / (shown.scale ?? 1)).toPrecision(6))}
          unit={shown.unit}
          parse={(t) => {
            const n = Number(t);
            // toPrecision drops the float noise of 80.5 × 1e-6.
            return t.trim() === "" || !Number.isFinite(n) ? undefined : +(n * (shown.scale ?? 1)).toPrecision(12);
          }}
          set={set}
          limits={options?.limits ?? null}
          scale={shown.scale ?? 1}
          clearable={shown.clearable}
        />
      )}
    </label>
  );
}

function parseResolution(text: string): unknown {
  const found = /^\s*(\d+)\s*[x×,]\s*(\d+)\s*$/.exec(text);
  return found ? [Number(found[1]), Number(found[2])] : undefined;
}

/** A typed box, the unit inside it; what can't be read stays as typed and
 * is marked, and isn't saved. */
function Box({
  text,
  unit,
  parse,
  set,
  limits = null,
  scale = 1,
  clearable = false,
}: {
  text: string;
  unit?: string;
  parse: (text: string) => unknown;
  set: (value: unknown) => void;
  limits?: Choices["fields"][string]["limits"];
  scale?: number;
  clearable?: boolean;
}) {
  const [typed, setTyped] = useState(text);
  // An outside change (a reload, a discard) shows; the box's own typing stays as typed.
  useEffect(() => {
    setTyped((now) => (same(parse(now), parse(text)) ? now : text));
  }, [text, parse]);
  const parsed = parse(typed);
  const n = typeof parsed === "number" ? parsed : null;
  const outside =
    n !== null && limits && ((limits.min != null && n < limits.min) || (limits.max != null && n > limits.max));
  // An empty box is "not set", not a mistake.
  const bad = (parsed === undefined && typed.trim() !== "") || outside;
  return (
    <span
      className={cn(FIELD, "flex items-center gap-1 py-0 pr-2 pl-0", bad && "border-destructive")}
      title={
        outside && limits
          ? `${(limits.min ?? 0) / scale} to ${(limits.max ?? 0) / scale}${unit ? ` ${unit}` : ""}`
          : undefined
      }
    >
      <input
        value={typed}
        onChange={(e) => {
          setTyped(e.target.value);
          const value = parse(e.target.value);
          if (value !== undefined) set(value);
          else if (clearable && e.target.value.trim() === "") set(null);
        }}
        className="min-w-0 flex-1 border-0 bg-transparent px-2 py-1.5 text-[13px] text-foreground outline-none"
      />
      {unit && <span className="text-[13px] text-muted-foreground">{unit}</span>}
    </span>
  );
}
