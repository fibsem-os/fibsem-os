import { Field, type Shown, Switch, type Values } from "@/pages/gateway/ConfigurationParameters";

// What each choice reads as; the choices themselves come from the gateway.
const WORDS: Record<string, Record<string, string>> = {
  "sample.preparation": { plunge: "Plunge frozen", waffle: "Waffle", carrier: "Carrier" },
  "sample.cell_type": {
    rpe: "RPE cells",
    mammalian: "Mammalian cells",
    yeast: "Yeast",
    bacteria: "Bacteria",
    neuron: "Neurons",
    mixed: "Mixed",
    celegans: "C. elegans larvae",
    drosophila: "Drosophila embryos",
    none: "None (bare film)",
  },
  "sample.grid_mesh": { square: "Square", hexagonal: "Hexagonal" },
  "sample.film": { holey: "Holey", continuous: "Continuous" },
};

const FIELDS: Record<string, Shown> = {
  "sample.preparation": { label: "Preparation" },
  "sample.cell_type": { label: "Cells" },
  "sample.seed": { label: "Seed", unit: "" },
  "sample.grid_mesh": { label: "Mesh" },
  "sample.film": { label: "Film" },
  "sample.grid_pitch": { label: "Mesh pitch", unit: "µm", scale: 1e-6 },
  "sample.grid_bar_width": { label: "Bar width", unit: "µm", scale: 1e-6 },
  "sample.grid_radius": { label: "Usable radius", unit: "mm", scale: 1e-3 },
  "sample.grid_rotation": { label: "Grid rotation", unit: "°" },
  "sample.contamination_density": { label: "Contamination per 100 µm square", unit: "" },
  "sample.ice_density": { label: "Ice plates per 100 µm square", unit: "" },
  "sample.rip_fraction": { label: "Torn squares", unit: "%", scale: 0.01 },
  "sample.noise_sigma": { label: "Image noise", unit: "" },
  "sample.coincidence_offset": { label: "Height error at start", unit: "µm", scale: 1e-6 },
};

const COLUMNS: [string, string[], string[]][] = [
  ["Sample", ["sample.preparation", "sample.cell_type", "sample.seed"], []],
  [
    "Grid",
    [
      "sample.grid_mesh",
      "sample.film",
      "sample.grid_pitch",
      "sample.grid_bar_width",
      "sample.grid_radius",
      "sample.grid_rotation",
    ],
    ["sample.fiducial"],
  ],
  [
    "Imperfections",
    ["sample.contamination_density", "sample.ice_density", "sample.rip_fraction", "sample.noise_sigma"],
    [],
  ],
  ["Stage", ["sample.coincidence_offset"], ["stage_error.enabled"]],
];

const SWITCH_WORDS: Record<string, string> = {
  "sample.enabled": "Draw a sample (off: the beams image noise)",
  "sample.grids_from_holder": "Each grid in the holder looks different",
  "sample.fiducial": "A cross at each grid's centre",
  "stage_error.enabled": "The stage overshoots, as a real one does",
};

/** A simulator's sample and stage (`sim:` in its configuration). An empty
 * box keeps the simulator's own value. */
export function SceneTab({
  values,
  choices,
  setValues,
}: {
  values: Values;
  choices: Record<string, string[]>;
  setValues: (values: Values) => void;
}) {
  const set = (key: string, value: unknown) => setValues({ ...values, [key]: value });
  return (
    <div className="flex flex-col gap-3 pt-2">
      <div className="flex flex-wrap gap-x-6 gap-y-1.5">
        {["sample.enabled", "sample.grids_from_holder"].map((key) => (
          <Switch key={key} name={key} values={values} set={set} words={SWITCH_WORDS[key]} />
        ))}
      </div>
      <p className="m-0 text-xs text-muted-foreground">An empty box keeps the simulator's own value.</p>
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
        {COLUMNS.map(([title, keys, switches]) => (
          <div key={title} className="flex flex-col gap-2.5">
            <div className="text-[13px] font-semibold">{title}</div>
            {keys.map((key) => (
              <Field
                key={key}
                name={key}
                value={values[key]}
                shown={{ ...FIELDS[key], words: (v) => WORDS[key]?.[String(v)] ?? String(v ?? "") }}
                options={choices[key] ? { choices: choices[key], limits: null } : undefined}
                set={(v) => set(key, v)}
              />
            ))}
            {switches.map((key) => (
              <Switch key={key} name={key} values={values} set={set} words={SWITCH_WORDS[key]} />
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
