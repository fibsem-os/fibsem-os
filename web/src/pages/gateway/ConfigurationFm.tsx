import { Plus, X } from "lucide-react";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { FIELD } from "@/pages/gateway/AgentCard";
import { Field, type Values } from "@/pages/gateway/ConfigurationParameters";

/** An item of the fm entry's `orientations`: a name, or FM with its own r and t (degrees). */
export type Orientation = string | { name: string; r: number | null; t: number | null };

/** What the Fluorescence microscope tab edits; the connection is the
 * Connection tab's and the rotation reference the Parameters tab's. */
export interface FmDraft {
  offset: { x: number | null; y: number | null } | null;
  range: { x: number | null; y: number | null } | null;
  orientations: Orientation[] | null;
  objective_blocked_axes: string[] | null;
  camera_tilt: number | null;
}

interface Source {
  source: "file" | "derived" | "missing" | "not set";
  value?: number | null;
  rule?: string;
}

/** The gateway's reading of the fm entry: each value and where it comes from. */
export interface FmDescribed {
  values: Values;
  sources: Record<string, Source>;
  offset_fm: boolean;
  missing: string[];
  remote_fm: boolean;
  mount_transform: string | null;
  calibration: {
    travel: { measured: boolean; when: string | null; holder: string | null; checked: boolean | null };
    focus_position: number | null;
    limit_position: number | null;
  };
}

// "FM*" is FM at its own r and t; plain FM takes them from the stage (a flip stage).
const NAMES: Record<string, string> = {
  FIB: "FIB",
  "FM*": "FM, own r and t",
  FM: "FM (the stage turns the grid over)",
  SEM: "SEM",
  MILLING: "Milling",
};
const AXES = ["x", "y", "z", "r", "t"];
const OFFSET_LIMIT = 1e-3; // an FM further than this in x or y is beside the beams

const xy = (value: unknown) => {
  const v = (value ?? null) as { x?: number; y?: number } | null;
  return v ? { x: v.x ?? null, y: v.y ?? null } : null;
};

export const fmDraftOf = (d: FmDescribed): FmDraft => ({
  offset: xy(d.values.offset),
  range: xy(d.values.range),
  orientations: (d.values.orientations as Orientation[] | null) ?? null,
  objective_blocked_axes: (d.values.objective_blocked_axes as string[] | null) ?? null,
  camera_tilt: (d.values.camera_tilt as number | null) ?? null,
});

const isOffset = (fm: FmDraft) =>
  !!fm.offset && [fm.offset.x, fm.offset.y].some((v) => v != null && Math.abs(v) > OFFSET_LIMIT);

/** The keys an offset FM must state and the draft leaves out. */
export function fmMissing(fm: FmDraft): string[] {
  if (!isOffset(fm)) return [];
  const missing: string[] = [];
  if (!fm.range || fm.range.x == null || fm.range.y == null) missing.push("range");
  if (!fm.orientations?.length) missing.push("orientations");
  if (fm.objective_blocked_axes == null) missing.push("objective_blocked_axes");
  return missing;
}

/** What the save sends: only the keys that changed; a camera tilt taken out
 * is sent as "" so the file goes back to the worked-out value. */
export function fmBody(fm: FmDraft, before: FmDraft): Values | null {
  const body: Values = {};
  for (const key of Object.keys(fm) as (keyof FmDraft)[]) {
    if (JSON.stringify(fm[key]) === JSON.stringify(before[key])) continue;
    body[key] = fm[key] ?? (key === "camera_tilt" ? "" : null);
  }
  return Object.keys(body).length ? body : null;
}

const WORDS: Record<string, string> = {
  range: "a range",
  orientations: "its orientations",
  objective_blocked_axes: "the axes held with the objective in",
};

function Heading({ children, note }: { children: ReactNode; note?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-baseline gap-x-3 pt-3 pb-1.5">
      <h3 className="m-0 text-[13px] font-semibold">{children}</h3>
      {note && <span className="text-xs text-muted-foreground">{note}</span>}
    </div>
  );
}

function From({ source }: { source?: Source }) {
  if (!source) return null;
  if (source.source === "missing") return <span className="text-destructive">missing: an offset FM states it</span>;
  if (source.source === "file") return <>from the file</>;
  if (source.source === "derived") return <>worked out</>;
  return <>not set</>;
}

const MM = { unit: "mm", scale: 1e-3, clearable: true };

/** The fm entry as the setup goes: where the FM is, the orientations its
 * objective images in, the camera, the objective and the measured travel. */
export function FmTab({
  described,
  fm,
  setFm,
  parameters,
  setParameters,
}: {
  described: FmDescribed;
  fm: FmDraft;
  setFm: (fm: FmDraft) => void;
  parameters: Values;
  setParameters: (values: Values) => void;
}) {
  const sources = described.sources;
  const missing = fmMissing(fm);
  const axes = (key: "offset" | "range", axis: "x" | "y", value: unknown) =>
    setFm({ ...fm, [key]: { x: null, y: null, ...fm[key], [axis]: (value as number | undefined) ?? null } });
  const orientations = fm.orientations ?? [];
  const setOrientation = (i: number, item: Orientation) =>
    setFm({ ...fm, orientations: orientations.map((o, j) => (j === i ? item : o)) });
  const blocked = fm.objective_blocked_axes;
  const tilt = sources.camera_tilt;
  const travel = described.calibration.travel;
  return (
    <div className="flex flex-col pt-1 text-[13px]">
      {missing.length > 0 && (
        <p className="m-0 rounded border border-destructive px-3 py-2 text-destructive">
          This FM is offset from the beams, so it states {missing.map((k) => WORDS[k]).join(", ")}. Fill{" "}
          {missing.length === 1 ? "it" : "them"} in to save.
        </p>
      )}

      <Heading note={<>its Device Server and tunnel are set on the Connection tab</>}>Connection</Heading>
      <span className="text-muted-foreground">
        {described.remote_fm
          ? `Served by ${String(described.values.remote)}${described.values.tunnel ? ` through ${String(described.values.tunnel)}` : " on a direct link"}`
          : "Driven on this computer"}
      </span>

      <Heading note={<From source={sources.offset} />}>Place</Heading>
      <p className="m-0 pb-1.5 text-xs text-muted-foreground">
        Offset: the stage travel from the beams to the FM (odemis's CALIB dx, dy). Range: the half-width of the
        FM's region around it.
      </p>
      <div className="grid max-w-[520px] grid-cols-4 gap-3">
        {(["x", "y"] as const).map((axis) => (
          <Field
            key={`offset.${axis}`}
            name={`fm.offset.${axis}`}
            value={fm.offset?.[axis] ?? null}
            shown={{ label: `Offset ${axis}`, ...MM }}
            set={(v) => axes("offset", axis, v)}
          />
        ))}
        {(["x", "y"] as const).map((axis) => (
          <Field
            key={`range.${axis}`}
            name={`fm.range.${axis}`}
            value={fm.range?.[axis] ?? null}
            shown={{ label: `Range ${axis}`, ...MM }}
            set={(v) => axes("range", axis, v)}
          />
        ))}
      </div>

      <Heading note={<From source={sources.orientations} />}>Orientations</Heading>
      <p className="m-0 pb-1.5 text-xs text-muted-foreground">
        Where the objective images the sample; the first is the default. FIB: in the FIB orientation. FM with r and
        t: an objective at its own angle (odemis's FAV_FM_POS_ACTIVE).
      </p>
      <div className="flex max-w-[520px] flex-col gap-2">
        {orientations.map((item, i) => {
          const name = typeof item === "string" ? item : item.name;
          const own = typeof item === "string" ? null : item;
          return (
            <div key={i} className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)_minmax(0,1fr)_32px] items-end gap-3">
              <label className="flex flex-col gap-1 text-xs text-muted-foreground">
                {i === 0 ? "Default" : "Also"}
                <select
                  value={own ? "FM*" : name}
                  onChange={(e) =>
                    setOrientation(
                      i,
                      e.target.value === "FM*" ? { name: "FM", r: own?.r ?? null, t: own?.t ?? null } : e.target.value,
                    )
                  }
                  className={cn(FIELD, "w-full")}
                >
                  {Object.entries(NAMES).map(([value, words]) => (
                    <option key={value} value={value}>
                      {words}
                    </option>
                  ))}
                </select>
              </label>
              {own ? (
                (["r", "t"] as const).map((axis) => (
                  <Field
                    key={axis}
                    name={`fm.orientation.${axis}`}
                    value={own[axis]}
                    shown={{ label: axis === "r" ? "Rotation" : "Tilt", unit: "°", clearable: true }}
                    set={(v) => setOrientation(i, { ...own, [axis]: (v as number | undefined) ?? null })}
                  />
                ))
              ) : (
                <span className="col-span-2 pb-2 text-xs text-muted-foreground">r and t from the instrument</span>
              )}
              <Button
                variant="ghost"
                className="px-1.5"
                aria-label="Remove"
                title="Remove"
                onClick={() => setFm({ ...fm, orientations: orientations.filter((_, j) => j !== i) })}
              >
                <X size={14} />
              </Button>
            </div>
          );
        })}
        <div>
          <Button
            variant="ghost"
            className="px-1.5 py-0.5 text-[12px]"
            onClick={() => setFm({ ...fm, orientations: [...orientations, orientations.length ? "MILLING" : "FIB"] })}
          >
            <Plus size={13} />
            Add orientation
          </Button>
        </div>
      </div>

      <Heading note={fm.camera_tilt == null ? <>worked out</> : <>set here, in place of the worked-out value</>}>
        Camera
      </Heading>
      <div className="grid max-w-[520px] grid-cols-[minmax(0,1fr)_minmax(0,3fr)] items-end gap-3">
        <Field
          name="fm.camera_tilt"
          value={fm.camera_tilt}
          shown={{ label: "Tilt from the SEM column", unit: "°", clearable: true }}
          set={(v) => setFm({ ...fm, camera_tilt: (v as number | undefined) ?? null })}
        />
        <span className="pb-2 text-xs text-muted-foreground">
          {fm.camera_tilt == null && tilt?.value != null
            ? `${tilt.value}° with the saved values. ${tilt.rule ?? ""} Leave empty to keep it.`
            : "Empty the box to use the worked-out value."}
        </span>
      </div>
      <span className="pt-1.5 text-xs text-muted-foreground">
        Image flip:{" "}
        {described.remote_fm
          ? "set in the Device Server's device-server.yaml on the FM's computer"
          : (described.mount_transform ?? "none")}
      </span>

      <Heading note={<From source={sources.objective_blocked_axes} />}>Objective</Heading>
      <div className="flex flex-wrap items-center gap-4">
        <span className="text-xs text-muted-foreground">Axes an absolute move holds with the objective in:</span>
        {AXES.map((axis) => (
          <label key={axis} className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={!!blocked?.includes(axis)}
              onChange={(e) =>
                setFm({
                  ...fm,
                  objective_blocked_axes: e.target.checked
                    ? AXES.filter((a) => a === axis || blocked?.includes(a))
                    : (blocked ?? []).filter((a) => a !== axis),
                })
              }
            />
            {axis}
          </label>
        ))}
      </div>
      <span className="pt-1.5 text-xs text-muted-foreground">
        A METEOR holds t. Focus {fmt(described.calibration.focus_position)}, limit{" "}
        {fmt(described.calibration.limit_position)}: saved by the FM tab in the app.
      </span>

      <Heading note={<>the FM Travel calibration needs it right</>}>Stage</Heading>
      <div className="max-w-[260px]">
        <Field
          name="stage.rotation_reference"
          value={parameters["stage.rotation_reference"]}
          shown={{ label: "Rotation reference (the SEM orientation's r)", unit: "°" }}
          set={(v) => setParameters({ ...parameters, "stage.rotation_reference": v })}
        />
      </div>

      <Heading>Calibration</Heading>
      <span className={travel.measured ? "text-foreground" : "text-muted-foreground"}>
        {travel.measured
          ? `FM Travel measured${travel.when ? ` ${travel.when}` : ""}${travel.holder ? ` on ${travel.holder}` : ""}${travel.checked === false ? ", at one site only" : ""}.`
          : "FM Travel not measured: travel to the FM is refused until it is. Measure it in the app: Calibrate Fluorescence Microscope Travel."}
      </span>
    </div>
  );
}

function fmt(metres: number | null) {
  return metres == null ? "not saved" : `${+(metres * 1e3).toPrecision(6)} mm`;
}
