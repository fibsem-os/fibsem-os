import { ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { ImageInfoBar, ScaleBar } from "@/components/image-info";
import { type ImageKeys, LayerImage } from "@/components/layer-image";
import {
  type MarkEditor,
  MarkPanel,
  MarkToolbar,
  MarkingLayer,
  toolForKey,
  useMarkEditor,
  verdictForKey,
} from "@/components/mark-for-agent";
import { MarkLayer } from "@/components/marks";
import { Stepper } from "@/components/stepper";
import { type StackView, useFileRead } from "@/lib/files";
import * as fmt from "@/lib/format";
import { AGENT_MARK, type Mark } from "@/lib/marks";
import type { ImagePayload, StackFacts } from "@/lib/types";
import { cn } from "@/lib/utils";

const BEAM: Record<string, string> = { ELECTRON: "SEM", ION: "FIB" };
const WHOLE: StackView = { z: null, channels: null };

/** SEM / FIB / FM, from the file's own record, else its name. */
export function imageKind(path: string, beam?: unknown): string {
  if (typeof beam === "string" && BEAM[beam]) return BEAM[beam];
  if (/\.ome\.tiff?$/i.test(path)) return "FM";
  if (/_eb\.tif/i.test(path)) return "SEM";
  if (/_ib\.tif/i.test(path)) return "FIB";
  return "Image";
}

function clock(iso: unknown): string {
  if (typeof iso !== "string") return "";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

/** One line under a preview, as the Qt image bar says it: the beam or the
 * channels, field width, pixel size, dwell or exposure, the time, and for FM
 * the z planes and their step. */
export function metaLine(path: string, summary: Record<string, unknown> | undefined): string {
  if (!summary) return "";
  const shape = summary.shape as number[] | undefined;
  const pixel = summary.pixel_size as number | null | undefined;
  const width = (summary.hfw as number | null | undefined) ?? (pixel && shape ? pixel * shape[1] : null);
  const fm = summary.fm as StackFacts | undefined;
  const parts: string[] = [];
  if (fm) {
    const exposures = [...new Set(fm.channels.map((c) => c.exposure_time).filter((e): e is number => e != null))];
    parts.push(
      fm.channels.map((c) => (c.excitation_wavelength != null ? `${c.excitation_wavelength} nm` : c.name)).join(", "),
      fmt.length(width),
      pixel ? `${fmt.length(pixel)}/px` : "",
      exposures.length === 1 ? `${fmt.seconds(exposures[0])} exposure` : "",
      `${fm.z_planes} ${fm.z_planes === 1 ? "plane" : "planes"}${fm.z_step != null ? ` × ${fmt.length(fm.z_step)}` : ""}`,
      clock(fm.acquired_at),
    );
  } else {
    const beam = (summary.beam ?? {}) as Record<string, number | null>;
    parts.push(
      fmt.length(width),
      pixel ? `${fmt.length(pixel)}/px` : "",
      beam.dwell_time ? `${fmt.seconds(beam.dwell_time)} dwell` : "",
      clock(summary.acquired_at),
    );
  }
  return [imageKind(path, summary.beam_type), ...parts.filter((p) => p && p !== "–")].join(" · ");
}

function planeLine(fm: StackFacts, z: number | null) {
  if (z == null) return `Max projection of ${fm.z_planes} ${fm.z_planes === 1 ? "plane" : "planes"}${fm.z_step != null ? ` · ${fmt.length(fm.z_step)} step` : ""}`;
  const from = fm.z_positions ? Math.abs(fm.z_positions[z] - fm.z_positions[0]) : fm.z_step != null ? z * fm.z_step : null;
  return `Plane ${z + 1} of ${fm.z_planes}${z > 0 && from != null ? ` · ${fmt.length(from)} from plane 1` : ""}`;
}

/** The stack's channels, and what of it is shown. With *view*, each channel is
 * a checkbox, at least one stays on. */
export function Legend({ fm, view, setView }: { fm: StackFacts; view?: StackView; setView?: (v: StackView) => void }) {
  const shown = (name: string) => !view?.channels || view.channels.includes(name);
  const toggle = (name: string) => {
    if (!view || !setView) return;
    const on = fm.channels.map((c) => c.name).filter((n) => (n === name ? !shown(n) : shown(n)));
    if (on.length) setView({ ...view, channels: on.length === fm.channels.length ? null : on });
  };
  const pick = !!setView && fm.channels.length > 1;
  return (
    <div className="flex flex-col gap-1.5 text-[12px]">
      <div className={cn("flex gap-x-4 gap-y-1", pick ? "flex-col" : "flex-wrap items-center")}>
        {fm.channels.map((c) => {
          const label = (
            <>
              <span className="inline-block size-2.5 rounded-sm" style={{ background: c.color }} />
              {c.name}
              {c.excitation_wavelength != null && <span className="text-muted-foreground">{c.excitation_wavelength} nm</span>}
            </>
          );
          return pick ? (
            <label key={c.name} className="flex cursor-pointer items-center gap-1.5">
              <input type="checkbox" className="m-0 accent-[var(--primary)]" checked={shown(c.name)} onChange={() => toggle(c.name)} />
              {label}
            </label>
          ) : (
            <span key={c.name} className="flex items-center gap-1.5">
              {label}
            </span>
          );
        })}
      </div>
      <span className="text-muted-foreground">{planeLine(fm, view?.z ?? null)}</span>
    </div>
  );
}

/** Max projection or one plane, and which plane: the stack's z, as Qt's FM view steps it. */
function Planes({ fm, view, setView }: { fm: StackFacts; view: StackView; setView: (v: StackView) => void }) {
  const z = view.z ?? fm.channels.find((c) => c.sharpest_plane != null)?.sharpest_plane ?? 0;
  // How sharp each plane is in the channels shown, 1 the sharpest of them.
  const shown = fm.channels.filter((c) => c.sharpness && (!view.channels || view.channels.includes(c.name)));
  const sharpness = Array.from({ length: fm.z_planes }, (_, i) => Math.max(0, ...shown.map((c) => c.sharpness![i] ?? 0)));
  const go = (i: number) => setView({ ...view, z: Math.max(0, Math.min(fm.z_planes - 1, i)) });
  return (
    <div className="flex flex-col gap-2">
      <div role="group" aria-label="Planes" className="flex gap-1">
        {(
          [
            [true, "Max projection"],
            [false, "One plane"],
          ] as const
        ).map(([projection, label]) => (
          <button
            key={label}
            aria-pressed={(view.z == null) === projection}
            onClick={() => setView({ ...view, z: projection ? null : z })}
            className={cn(
              "cursor-pointer border-0 bg-transparent px-2 py-1 text-[12px]",
              (view.z == null) === projection
                ? "text-foreground shadow-[inset_0_-2px_0_var(--primary)]"
                : "text-muted-foreground hover:text-foreground",
            )}
          >
            {label}
          </button>
        ))}
      </div>
      <Stepper compact at={z} count={fm.z_planes} noun="plane" go={go} />
      {shown.length > 0 && (
        <div className="flex h-6 items-end gap-0.5" title="How sharp each plane is: pick one to show it">
          {sharpness.map((v, i) => (
            <button
              key={i}
              aria-label={`Plane ${i + 1}, sharpness ${v.toFixed(2)}`}
              onClick={() => go(i)}
              className={cn(
                "min-w-0 flex-1 cursor-pointer rounded-[1px] border-0 p-0",
                view.z === i ? "bg-[var(--primary)]" : "bg-border hover:bg-muted-foreground",
              )}
              style={{ height: `${20 + 80 * v}%` }}
            />
          ))}
        </div>
      )}
    </div>
  );
}

/** A small preview that opens the viewer. */
export function Thumb({ path, onOpen }: { path: string; onOpen: () => void }) {
  const read = useFileRead(path, 480);
  const p = read.data?.preview;
  const kind = imageKind(path, read.data?.summary?.beam_type);
  return (
    <figure className="m-0 flex min-w-0 flex-col gap-1">
      <button
        className="aspect-[3/2] cursor-zoom-in overflow-hidden rounded border-0 bg-black p-0"
        onClick={onOpen}
        title={path.split("/").pop()}
      >
        {p && <img className="block size-full object-contain" alt={kind} src={`data:image/jpeg;base64,${p.image_b64_jpeg}`} />}
        {read.error && <span className="text-[12px] text-muted-foreground">Not readable</span>}
      </button>
      <figcaption className="text-[12px] text-muted-foreground">{metaLine(path, read.data?.summary) || `${kind} Image`}</figcaption>
    </figure>
  );
}

/** The image as the server draws it, for a browser without WebGL2: a JPEG of the
 * plane or projection *view* names, the scalebar on it, the bar under it. */
function JpegImage({
  read,
  name,
  marking,
  marks,
}: {
  read: ReturnType<typeof useFileRead>;
  name: string;
  marking: boolean;
  marks: ReactNode;
}) {
  const last = useRef<ImagePayload | undefined>(undefined);
  const p = read.data?.preview;
  // The last image stays up, dimmed, while the next is read, so the box keeps its size.
  if (p) last.current = p;
  const shown = p ?? (read.error ? undefined : last.current);
  const fullWidth = shown?.full_width ?? shown?.width ?? 1;
  const fullHeight = shown?.full_height ?? shown?.height ?? 1;
  return (
    <>
      <div className="relative flex min-h-[240px] items-center justify-center bg-black p-2">
        {shown && (!p || read.isPlaceholderData) && (
          <span className="absolute top-3 left-3 z-10 bg-black/70 px-2 py-0.5 text-[12px] text-white">Reading…</span>
        )}
        {shown ? (
          <div
            className={cn("relative", marking && "outline outline-1 outline-[#50a6ff]")}
            style={{
              aspectRatio: `${fullWidth} / ${fullHeight}`,
              // the dialog's height less its header, the toolbar and the bar
              width: `min(100%, calc((84vh - 150px) * ${fullWidth / fullHeight}))`,
            }}
          >
            <img
              className={cn("absolute inset-0 block h-full w-full", (!p || read.isPlaceholderData) && "opacity-50")}
              alt={name}
              src={`data:image/jpeg;base64,${shown.image_b64_jpeg}`}
            />
            <ScaleBar info={read.data?.info} />
            {marks}
          </div>
        ) : (
          <span className="text-[13px] text-muted-foreground">{read.error ? read.error.message : "Reading…"}</span>
        )}
      </div>
      <ImageInfoBar info={read.data?.info} />
    </>
  );
}

/** The agent's picture the operator answers by marking: its marks on the image, the
 * plane they are on, and its evidence id. */
export interface Reply {
  marks: Mark[];
  plane?: number | null;
  answers?: string;
}

/** A review item opened in the viewer: its title over the image, the agent's marks
 * on the image it marked, and *panel*, the item and its answer, in the side
 * panel; the operator's marks go with the answer. */
export interface ReviewSlot {
  title: string;
  /** What the button that starts marking says ("Mark for the agent"). */
  markLabel?: string;
  agentMarks?: (path: string) => Mark[] | undefined;
  panel: (ctx: { editor: MarkEditor; path: string; channels: string[] | null }) => ReactNode;
}

/** Marks to draw over the image when it is only looked at: an operator's picture's. */
export interface Shown {
  marks: Mark[];
  color: string;
  plane?: number | null;
}

/** The viewer: one image large with its metadata, previous and next through *paths*.
 * The browser draws it from its raw planes (`LayerImage`); without WebGL2, the
 * server's JPEG with the legend and planes in the side panel. Given *reply*, it
 * opens marking, with the agent's marks drawn under the operator's; with
 * *startMarking* false it opens with the agent's marks shown, and "Mark for the
 * agent" starts marking. Given *shown*, those marks are drawn over it. With
 * *inline*, it is drawn in place, inside a page or another modal, not as its own. */
export function ImageViewer({
  paths,
  at,
  onClose,
  reply,
  startMarking = true,
  shown,
  review,
  inline = false,
}: {
  paths: string[];
  at: number | null;
  onClose: () => void;
  reply?: Reply;
  startMarking?: boolean;
  shown?: Shown;
  review?: ReviewSlot;
  inline?: boolean;
}) {
  // The open image by its path, so images added to *paths* while it is open don't move it.
  const [path, setPath] = useState(at == null ? null : (paths[at] ?? null));
  const [opened, setOpened] = useState(at);
  if (at !== opened) {
    setOpened(at);
    setPath(at == null ? null : (paths[at] ?? null));
  }
  const index = Math.max(0, path ? paths.indexOf(path) : 0);
  const [webgl, setGl] = useState(true);
  // A PNG or JPEG (a drawn picture, the agent's marks in colour) is shown as it
  // is: drawn from its planes, it was read as one grey channel.
  const gl = webgl && !(path && /\.(png|jpe?g)$/i.test(path));
  const [view, setView] = useState<StackView>(WHOLE);
  const [viewOf, setViewOf] = useState(path);
  const [marking, setMarking] = useState(false);
  const [shownChannels, setShownChannels] = useState<string[] | null>(null);
  // Drawn in the browser, the file is read for its facts and bar only.
  const read = useFileRead(path, gl ? 64 : 1600, gl ? undefined : view);
  const shape = read.data?.summary?.shape as number[] | undefined;
  const editor = useMarkEditor(shape?.[1] ?? 1, shape?.[0] ?? 1);
  if (path !== viewOf) {
    setViewOf(path);
    setView(WHOLE);
    setMarking(!!reply && startMarking);
    setShownChannels(null);
    editor.clear();
    editor.setPlane(undefined);
  }
  const fm = read.data?.summary?.fm;
  const stack = fm && fm.z_planes > 1 ? fm : undefined;
  const pixelSize = read.data?.summary?.pixel_size as number | null | undefined;
  // in answer to the agent's picture: a beam image, an FM stack's planes or max projection, or the picture itself
  const markable = (!!reply || !!review) && !!read.data?.preview;
  // the agent's marks on this image: its picture's when it answers one, else the review item's
  const agentMarks = reply?.marks ?? (path ? review?.agentMarks?.(path) : undefined);
  const keys = useRef<HTMLDivElement>(null);
  const imageKeys: ImageKeys = useRef(null);
  const mark = (on: boolean) => {
    setMarking(on);
    if (on && view.z != null) setView({ ...view, z: null });
    // the tools' keys go to the viewer, not the button
    if (on) keys.current?.focus();
  };
  const step = (by: number) => setPath(paths[(index + by + paths.length) % paths.length]);
  const plane = (by: number) => {
    if (!stack) return;
    const from = view.z ?? stack.channels.find((c) => c.sharpest_plane != null)?.sharpest_plane ?? 0;
    setView({ ...view, z: Math.max(0, Math.min(stack.z_planes - 1, view.z == null ? from : from + by)) });
  };
  const name = path?.split("/").pop() ?? "";
  // (height, width), with a colour axis after for a stack's composite.
  const bytes = read.data?.size;
  const size = shape ? `${shape[1]} × ${shape[0]} px${bytes ? ` · ${fmt.bytes(bytes)}` : ""}` : "";
  const marks = (
    <>
      {(agentMarks || shown) && !marking && (
        <MarkLayer
          marks={agentMarks ?? shown!.marks}
          width={editor.width}
          height={editor.height}
          color={agentMarks ? AGENT_MARK : shown!.color}
          pixelSize={pixelSize}
          plane={editor.plane}
        />
      )}
      {marking && <MarkingLayer editor={editor} pixelSize={pixelSize} picks={agentMarks} />}
    </>
  );
  // The viewer's keys, wherever focus is in the page while it is open, so they keep
  // working after a click on the image or a menu that closes.
  const onKey = useRef<(e: KeyboardEvent) => void>(() => {});
  onKey.current = (e) => {
    const t = e.target;
    if (t instanceof HTMLTextAreaElement) return;
    if (t instanceof HTMLInputElement && !["checkbox", "radio", "button"].includes(t.type)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.toLowerCase();
    const picked = marking && toolForKey(key);
    const said = marking && verdictForKey(key);
    if (picked) editor.setTool(picked);
    else if (said) {
      // the pick asked about, else the mark picked, else what new marks are
      if (editor.choosing != null) editor.judge(editor.choosing, said);
      else if (editor.selected != null) editor.rate(editor.selected, said);
      else editor.setVerdict(editor.verdict === said ? undefined : said);
    }
    else if (marking && (e.key === "Delete" || e.key === "Backspace") && editor.selected != null)
      editor.remove(editor.selected);
    else if (gl && imageKeys.current?.(e)) {
      // the image's own: zoom, tools, planes
    } else if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else if (!gl && e.key === "ArrowUp" && stack) plane(1);
    else if (!gl && e.key === "ArrowDown" && stack) plane(-1);
    else return;
    e.preventDefault();
  };
  const open = at != null;
  useEffect(() => {
    if (!open) return;
    const listener = (e: KeyboardEvent) => onKey.current(e);
    addEventListener("keydown", listener);
    return () => removeEventListener("keydown", listener);
  }, [open]);
  const channels = gl ? shownChannels : view.channels;
  // Escape leaves marking (or a move) first; only then does it close.
  const escape = (e: { preventDefault: () => void; stopPropagation?: () => void }) => {
    if (!marking) return;
    e.preventDefault();
    e.stopPropagation?.();
    if (editor.choosing != null || editor.moving != null) {
      editor.startMoving(null);
      return;
    }
    mark(false);
  };
  // Inline, the modal around it would close on Escape: catch it before that modal does.
  const onEscape = useRef(escape);
  onEscape.current = escape;
  useEffect(() => {
    if (!inline || !open) return;
    const listener = (e: KeyboardEvent) => e.key === "Escape" && onEscape.current(e);
    addEventListener("keydown", listener, true);
    return () => removeEventListener("keydown", listener, true);
  }, [inline, open]);
  const body = (
        <div
          ref={keys}
          tabIndex={-1}
          className={cn(
            "grid min-h-0 gap-4 outline-none",
            marking ? "md:grid-cols-[minmax(0,1fr)_320px]" : "md:grid-cols-[minmax(0,1fr)_240px]",
          )}
        >
          <div className="flex min-w-0 flex-col self-start">
            {markable && <MarkToolbar editor={editor} marking={marking} mark={mark} label={review?.markLabel} />}
            {gl && path && read.data ? (
              <LayerImage
                key={path}
                path={path}
                read={read.data}
                marking={marking}
                marks={marks}
                keys={imageKeys}
                onNoWebGL={() => setGl(false)}
                onVisible={(names) => setShownChannels(fm && names.length < fm.channels.length ? names : null)}
                onPlane={editor.setPlane}
                planeTo={editor.goTo}
                plane={reply?.plane ?? shown?.plane}
              />
            ) : gl ? (
              <div className="flex min-h-[300px] items-center justify-center bg-black text-[13px] text-muted-foreground">
                {read.error ? read.error.message : "Reading…"}
              </div>
            ) : (
              <JpegImage read={read} name={name} marking={marking} marks={marks} />
            )}
          </div>
          <div className="flex min-h-0 flex-col gap-3 overflow-y-auto px-4 pb-4 md:max-h-[calc(84vh-60px)] md:pt-2 md:pl-0">
            {!gl && fm && <Legend fm={fm} view={view} setView={setView} />}
            {!gl && stack && !marking && <Planes fm={stack} view={view} setView={setView} />}
            {review && path && review.panel({ editor, path, channels: fm ? (channels ?? fm.channels.map((c) => c.name)) : null })}
            {!review && marking && path && (
              <MarkPanel
                editor={editor}
                image={path}
                pixelSize={pixelSize}
                channels={fm ? (channels ?? fm.channels.map((c) => c.name)) : null}
                answers={reply?.answers}
                picks={reply?.marks}
                // back to the chat, where the message shows with its marks
                onSent={onClose}
              />
            )}
            <div className="flex flex-col gap-0.5 text-[12px] text-muted-foreground">
              <span className="break-all">{path}</span>
              {size && <span className="tabular-nums">{size}</span>}
            </div>
            {paths.length > 1 && (
              <div className="mt-auto flex items-center gap-2">
                <Button onClick={() => step(-1)} aria-label="Previous image">
                  <ChevronLeft size={14} />
                </Button>
                <span className="flex-1 text-center text-[12px] text-muted-foreground tabular-nums">
                  {index + 1} of {paths.length}
                </span>
                <Button onClick={() => step(1)} aria-label="Next image">
                  <ChevronRight size={14} />
                </Button>
              </div>
            )}
          </div>
        </div>
  );
  if (inline) return body;
  return (
    <Dialog open={at != null} onOpenChange={(open) => !open && onClose()}>
      <DialogContent title={review?.title ?? name} className="w-[min(1280px,calc(100vw-32px))]" onEscapeKeyDown={escape}>
        {body}
      </DialogContent>
    </Dialog>
  );
}
