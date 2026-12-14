// Simple mode's reads and acts (/app/simple): the lamella as one object, and
// the guided steps over an ordinary run of the protocol's tasks.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import type { components } from "./schema";

type S = components["schemas"];

export type Tone = "quiet" | "active" | "attention" | "ok" | "bad";

/** How a step's list shows a lamella: a word, its tone, one line under it. */
export interface Chip {
  word: string;
  tone: Tone;
  line: string;
  dimmed: boolean;
}

/** A lamella's settings, lengths in metres and the milling angle in degrees. */
export interface LamellaSettings {
  width: number;
  trench_height: number;
  rough_thickness: number;
  final_thickness: number;
  stress_relief: boolean;
  fiducial: boolean;
  milling_angle: number;
  rough_depth: number | null;
  polish_depth: number | null;
  rough_current: number | null;
  polish_current: number | null;
}

export type SimpleLamella = Omit<S["SimpleLamella"], "placement" | "mill" | "polish" | "review" | "settings"> & {
  placement: Chip;
  mill: Chip;
  polish: Chip;
  review: Chip;
  settings: LamellaSettings | null;
};

export type SimpleState = Omit<S["SimpleState"], "lamellae" | "settings"> & {
  lamellae: SimpleLamella[];
  settings: LamellaSettings | null;
};

export interface Handle {
  name: string;
  at: [number, number];
  field: keyof LamellaSettings;
  sign: number;
  rate: number;
}

/** Where the stages the settings write sit on the lamella's FIB image, in its pixels. */
export interface Outlines {
  width: number;
  height: number;
  pixel_size: number;
  point: [number, number];
  stages: { name: string; colour: string; polygons: [number, number][][] }[];
  handles: Handle[];
}

export interface SimpleSite {
  settings: LamellaSettings;
  image: string | null;
  outlines: Outlines | null;
}

export type Step = "place" | "through" | "all";

const json = (method: string, body: unknown): RequestInit => ({ method, body: JSON.stringify(body) });
export const lamellaPath = (name: string) => `/app/simple/items/${encodeURIComponent(name)}`;

export function useSimple() {
  return useQuery({ queryKey: ["app/simple"], queryFn: () => api<SimpleState>("/app/simple") });
}

export function useSite(name: string | null) {
  return useQuery({
    queryKey: ["app/simple", "site", name],
    queryFn: () => api<SimpleSite>(lamellaPath(name!)),
    enabled: !!name,
  });
}

/** The acts: each reads the state again after. */
export function useSimpleActs() {
  const client = useQueryClient();
  const after = { onSettled: () => client.invalidateQueries({ queryKey: ["app/simple"] }) };
  const start = useMutation({
    mutationFn: (step: Step) => api<S["RunStarted"]>("/app/simple/start", json("POST", { step })),
    ...after,
  });
  const decide = useMutation({
    mutationFn: ({ name, decision }: { name: string; decision: "approve" | "skip" | "clear" }) =>
      api<SimpleState>(`${lamellaPath(name)}/decide`, json("POST", { decision })),
    ...after,
  });
  const settings = useMutation({
    mutationFn: ({
      name,
      values,
      dx = 0,
      dy = 0,
    }: {
      name: string;
      values: Partial<LamellaSettings>;
      dx?: number;
      dy?: number;
    }) => api<SimpleSite>(`${lamellaPath(name)}/settings`, json("PUT", { values, dx, dy })),
    ...after,
  });
  const defaults = useMutation({
    mutationFn: (values: Partial<LamellaSettings>) => api<SimpleState>("/app/simple/settings", json("PUT", { values })),
    ...after,
  });
  const stop = useMutation({
    mutationFn: () => api("/app/workflow/stop", json("POST", {})),
    ...after,
  });
  return { start, decide, settings, defaults, stop };
}

/** The settings *values* would make, saving nothing. */
export const previewSite = (name: string, values: Partial<LamellaSettings>) =>
  api<SimpleSite>(`${lamellaPath(name)}/preview`, json("POST", { values }));

const TONE_CLASS: Record<Tone, string> = {
  quiet: "text-muted-foreground",
  active: "text-primary",
  attention: "text-[var(--fibsem-semantic-warning-color)]",
  ok: "text-[var(--fibsem-ok-color)]",
  bad: "text-destructive",
};

export const toneClass = (tone: Tone) => TONE_CLASS[tone] ?? TONE_CLASS.quiet;
