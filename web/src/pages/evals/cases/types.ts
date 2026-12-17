import type { Scale } from "./Ruler";
import { enc } from "../ui";
import { ERROR_TEXT_COLOR, OK_COLOR, ORANGE_COLOR, SEMANTIC_WARNING_COLOR } from "@/lib/tokens";

export type Key = Record<string, unknown>;

export interface CaseRow {
  id: string;
  /** What the case's routes take: its id, or id@tag when two cases folders
   * hold that id. */
  ref: string;
  /** The cases folder it is in. */
  root: string;
  /** Its own folder, from the cases folder. */
  folder: string;
  task: string;
  status: string;
  /** keyed, unkeyed (no key yet, or one left to do) or parked. */
  key_status: string;
  problems: number;
  experiment: string;
  item: string;
  instrument: string;
  sample: string;
}

export interface Picture {
  path: string;
  size: [number, number];
}

export interface Point {
  x_px: number;
  y_px: number;
  [k: string]: unknown;
}

export interface Pass {
  name: string;
  images: { sem?: string; fib?: string };
  /** Each image's own px size and one px in metres, from its metadata. */
  scale: { sem?: Scale; fib?: Scale };
  measured_nm?: number | null;
  true_nm?: number | null;
  damage?: string | null;
}

export type Editor =
  | {
      kind: "points";
      picture: Picture | null;
      good: Point[];
      /** Cells worth milling if there were time: collected, not scored. */
      second_tier: Point[];
      tolerance_um: number;
      pixel_size_um: number | null;
      foreshortening: number;
      max_picks: number;
      min_good_fraction: number;
    }
  | {
      kind: "target";
      picture: Picture | null;
      target_px: { x: number; y: number } | null;
      /** The person's fiducial, when they moved it from the protocol's place. */
      fiducial_px?: { x: number; y: number } | null;
      /** No lamella should be milled here: the key rejects the site. */
      reject: boolean;
      tolerance_um: number;
      neighbours_px?: { x: number; y: number }[];
      pixel_size_um: number | null;
      lamella_um: Record<string, number>;
    }
  | {
      kind: "stop";
      passes: Pass[];
      stop_after: string[];
      /** The key says the stop lies past the saved passes. */
      no_stop: boolean;
      target_nm: number | null;
    }
  | {
      kind: "pair";
      sem: Picture | null;
      picture: Picture | null;
      target_px: { x: number; y: number } | null;
      tolerance_um: number;
      axis?: "x" | "y" | null;
      pixel_size_um: number | null;
    }
  | { kind: "view"; picture: Picture | null };

export interface Source {
  experiment?: { id?: string; name?: string; path?: string };
  agent_sessions?: { id: string; folder?: string }[];
  item?: { name?: string; id?: string };
  run?: { case?: string; folder?: string };
  simulator?: { seed?: number };
}

export interface AgentFile {
  name: string;
  path: string | null;
  bytes: number | null;
  kind: "image" | "text" | null;
}

export interface CaseDetail {
  id: string;
  task: string;
  tier: string;
  folder: string;
  brief: string;
  brief_own: boolean;
  status: string;
  /** keyed, unkeyed or parked (set aside: runs leave it out) */
  key_status: string;
  problems: string[];
  source: Source;
  sample: string;
  instrument: string;
  key: Key;
  key_text: string;
  editor: Editor;
  edits: number;
  files: AgentFile[];
  values: [string, string][];
  last: { id: string; action: string } | null;
}

export const TASKS: Record<string, string> = {
  "grid-selection-static": "Grid selection",
  "site-placement-static": "Site placement",
  "site-coincidence-static": "Site coincidence",
  "milling-polishing-static": "Polishing",
  "grid-squares-static": "Grid squares",
  coincidence: "Coincidence",
  "fm-target": "FM target",
  correlation: "Correlation",
};

export const taskName = (task: string) => TASKS[task] ?? task;

export const GOOD = OK_COLOR;

export const BAD = ERROR_TEXT_COLOR;

export const NEW = ORANGE_COLOR;

/** A second-tier grid cell: one to mill if there were time. */
export const SECOND = SEMANTIC_WARNING_COLOR;

export const casePath = (id: string) => `/evals/cases/${enc(id)}`;

// width: the most px across the page needs (a thumbnail), else the server's largest.
export const imageUrl = (id: string, path: string, width?: number) =>
  `${casePath(id)}/image.png?path=${enc(path)}${width ? `&width=${width}` : ""}`;
