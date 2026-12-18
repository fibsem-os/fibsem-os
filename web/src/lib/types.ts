// The answers the pages read. Each is the server's class from schema.ts, which
// `bun run types` writes from /openapi.json; where the class says less than the
// page needs (a dict, or text that is one of a few words), the field is narrowed
// here. Routes that declare no class yet are typed by hand.

import type { Marks } from "./marks";
import type { components } from "./schema";

type S = components["schemas"];
/** *T* with the fields of *K* as *K* types them. */
type Narrow<T, K> = Omit<T, keyof K> & K;

export interface Capabilities {
  api_version: string;
  routers: { microscope: boolean; services: boolean; app: boolean };
  app_name?: string;
  level?: string;
  // whether this install serves an agent at all (fibsem.unreleased)
  agent?: boolean;
  connected?: boolean;
  // the kind of each instrument served now, the microscope's first ("fibsem")
  instruments?: string[];
  // the optional /app parts the app serves (fibsem.api.parts)
  parts?: string[];
  fibsem?: { version: string; path: string };
  // the gateway on this computer; given to this computer's operator only
  gateway?: string | null;
}

/** The microscope connection, as the operator sees it (`/microscope/connection`). */
export type Connection = Narrow<
  S["ConnectionView"],
  { run: Narrow<S["RunAnswer"], { error: { message?: string } | null }> | null }
>;

/** Measurable progress on the microscope, as the Qt status bar says it. */
export type ProgressLine = S["ProgressLine"];

export type WorkflowStatus = Narrow<
  S["AppStatus"],
  {
    workflow: Narrow<
      S["WorkflowState"],
      {
        /** Where the run is. */
        phase: "idle" | "starting" | "running" | "waiting" | "held" | "stopping";
        last_run: Narrow<S["RunEnded"], { ended: "completed" | "cancelled" | "stalled" | "failed" }> | null;
      }
    >;
  }
>;

export type SystemInfo = S["SystemInfo"];

export type MicroscopeInfo = Narrow<S["MicroscopeInfo"], { system: { info: SystemInfo } }>;

export type ParameterSpec = Narrow<
  S["ParameterDescription"],
  { display: { label?: string; scale?: number; unit?: string; decimals?: number; advanced?: boolean } | null }
>;

// /microscope/devices writes its class inline in /openapi.json, so it has no name in schema.ts.
export interface DeviceSpec {
  name: string;
  class: string;
  driver: string;
  type: string;
  parameters: Record<string, ParameterSpec>;
  /** `safety`: a command that makes the instrument safe, named as its button reads. */
  commands?: Record<string, S["CommandDescription"]>;
}

export type DeviceListing = Record<string, DeviceSpec>;

export type DeviceValues = S["Values"];

export type ImagePayload = Narrow<S["ImagePayload"], { info: ImageInfo | null }>;

export type DisplayImages = Narrow<
  S["DisplayImages"],
  {
    sem: ImagePayload | null;
    fib: ImagePayload | null;
    fm: ImagePayload | null;
    devices?: Record<string, ImagePayload>;
  }
>;

export interface PairedComputer {
  id: string;
  name: string;
  paired_at: number; // Unix seconds
  role: PairingRole;
  grants: string[];
}

export type PairingRole = "operator" | "agent" | "hub";

export interface Pairing {
  open: boolean;
  role: PairingRole | null;
  grants: string[];
  code: string | null;
  expires_in_s: number;
  computers: PairedComputer[];
  /** Agents on the microscope computer that ask to connect are allowed without a click. */
  always_allow_local: boolean;
}

export type AgentLevel = "off" | "watch" | "assist" | "drive";

export type LevelChoice = Narrow<S["LevelOption"], { level: AgentLevel }>;

export interface Evidence {
  evidence_id: string;
  [key: string]: unknown;
}

export type RequestAction = Narrow<S["ActionView"], { details: { columns?: string[]; rows?: string[][] } | null }>;

export type AgentRequest = Narrow<
  S["AgentRequestView"],
  { actions: RequestAction[]; results: { ok?: boolean }[]; evidence: Evidence | null }
>;

/** An agent on this computer asking to connect, on the gateway's GET /gateway/connections. */
export type ConnectAsk = {
  id: string;
  /** as it names itself */
  client: string;
  /** "this computer", or an address over SSH */
  origin: string;
  /** the computer user it runs as */
  user: string;
  asked_at: number;
  /** what the allowed agents' list will call it */
  name: string;
  /** what allowing it means at the level now, in the card's words */
  if_allowed: string;
  /** the allowed agent that allowing this one unpairs: one per microscope */
  replaces: string | null;
};

/** GET /app/agent: the agent as the chip and card show it. */
export type AgentState = Narrow<
  S["AgentView"],
  {
    level: AgentLevel | null;
    request: AgentRequest | null;
    pictures: Partial<Record<"request", S["PictureInfo"]>>;
    levels: LevelChoice[];
    /** What the agent said it can do, as [name, value] rows. */
    facts: [string, string][];
  }
>;

/** One of the agent's tools, as GET /app/agent/customisation lists it. */
export type ToolRow = Narrow<S["ToolRow"], { level: "watch" | "assist" | "drive" }>;

export type SkillRow = S["SkillRow"];

/** GET /app/agent/customisation: what the agent runs with. */
export type AgentCustomisation = Narrow<S["AgentCustomisation"], { tools: ToolRow[] }>;

/** A reminder of a playbook or of one of its optional skills. */
export interface PlaybookReminder {
  when: string;
  label: string;
  say: string;
}

/** The playbook a session runs, as it loaded it: what the agent follows,
 * whatever its file says now. */
export interface PlaybookAbout {
  name: string;
  hash?: string;
  description?: string;
  /** The playbooks it builds on, the base first. */
  extends?: string[];
  instrument?: string;
  source?: "shipped" | "lab" | "plugin";
  /** The skills always read. */
  skills?: string[];
  /** The skills read when needed: when, and the subagents and reminders on while loaded. */
  optional?: { skill: string; when: string; agents?: string[]; reminders?: PlaybookReminder[] }[];
  reminders?: PlaybookReminder[];
  rules?: string[];
  agents?: string[];
  mcp?: string[];
  /** The fibsem tools loaded from the first turn. */
  tools?: string[];
}

/** One of the session's MCP servers: "connected", "failed", "pending", ... */
export interface McpServer {
  name: string;
  status: string;
  tools?: number;
  about?: string;
}

/** GET /app/agent/session: what the agent reported of its session. */
export interface ReportedSession {
  /** The fibsem session's id: its transcript lines carry it. */
  session_id?: string | null;
  /** The reminders on now. */
  hooks?: { when: string; label: string; say: string }[];
  /** The skills it has read, in order. */
  skills?: string[];
  /** The playbook it runs ({} for none): who chose it and its optional skills. */
  playbook?: {
    name?: string;
    hash?: string;
    chosen_by?: string;
    skills?: { skill: string; state: "not loaded" | "loaded" | "done" | string; summary?: string }[];
  };
  /** The playbook it runs, whole, as the session loaded it. */
  playbook_about?: PlaybookAbout;
  /** Its MCP servers, as its CLI last said. */
  servers?: McpServer[];
  /** When the server first heard of it, as an ISO time with its offset. */
  started?: string;
  goal?: string;
  budget_usd?: number;
  /** The budget the operator set while it ran (PUT /app/agent/budget). */
  budget_set_usd?: number;
  spent_usd?: number;
  /** What its model calls used this run, in tokens. */
  tokens?: { input: number; output: number; cache_read: number; cache_write: number };
  /** How full its context is, in tokens: a fresh context suggested at
   * `suggest_at` and due at `due_at` (the playbook's context_suggest and
   * context_ceiling), compacted at `compact_at`; `parts` as the CLI's /context
   * names them, when the harness reports them. */
  context?: {
    used: number;
    window?: number;
    suggest_at?: number;
    due_at?: number;
    compact_at?: number;
    parts?: { name: string; tokens: number }[];
  };
  /** How many contexts the session has had: 1, one more per fresh context. */
  contexts?: number;
  /** When the operator last asked for a fresh context, and in which context. */
  reset_asked_at?: string;
  reset_asked_in?: number;
  /** The plan's Rules that give a time; `by` is an ISO time with its offset. */
  deadlines?: { text: string; by: string }[];
  checklist?: { text: string; state: "open" | "done" | "always" }[];
  ended?: boolean;
}

/** GET /app/agent/plan: the session's plan.md, "" before the agent writes one. */
export interface AgentPlan {
  session_id: string | null;
  markdown: string;
  sections: { name: string; text: string }[];
  sample: string | null;
  /** The Steps' boxes; group is the ### line above, "" for none. */
  steps: {
    group: string;
    text: string;
    done: boolean;
    // the record's task the box names, "(task: Name)" at its end
    task?: string;
    // that task's items done and left in the experiment record
    progress?: { done: number; left: number };
  }[];
  done: number;
  updated: string | null;
  updated_by: "agent" | "operator" | null;
}

/** One item of GET /app/agent/review: the agent's finished work, a check or a wait. */
export interface ReviewItem {
  id: string;
  at: string;
  level: "done" | "check" | "wait";
  state: "done" | "to_check" | "waiting" | "answered" | "closed";
  title: string;
  text: string;
  about: string;
  /** Images inside the experiment, the key one first. */
  images: string[];
  /** The agent's marks, by the path of the image they are on. */
  marks: Record<string, Marks>;
  facts: { label: string; value: string }[];
  options: string[];
  /** The kind of result it scores (one of the session playbook's `scores`), when it is a scored item: Accept is a pass, Reject a fail. */
  score?: string;
  /** The lamella and task run it is about, as the server resolved them from the names the agent gave. */
  item_id?: string;
  item_name?: string;
  task_id?: string;
  task_name?: string;
  answer?: { choice: string; note: string; evidence: string | null; at: string } | null;
  /** Answers the operator changed, oldest first: the answer above counts. */
  earlier?: { choice: string; note: string; evidence: string | null; at: string }[];
  closed?: { reason: string; at: string } | null;
}

/** A kind of result the session's playbook scores its runs on, in the run's order. */
export interface ScoreKind {
  /** Its score, a dash and its part ("milling-polishing"). */
  name: string;
  /** The score it is a part of: grid, site or milling. */
  score: string;
  /** Its name within its score ("polishing"). */
  part: string;
  /** Its short name on the review page. */
  label: string;
  /** What a fail asks the operator to mark, so the right answer is kept with it. */
  on_fail: string;
  /** Scored per grid, the grid in about; else per item, in item_name. */
  per_grid: boolean;
  /** Its item's about names the item's grid. */
  grid_in_about: boolean;
}

/** GET /app/agent/review. */
export interface ReviewList {
  session_id: string | null;
  items: ReviewItem[];
  /** The kinds the session's playbook scores; none for one that scores nothing. */
  kinds?: ScoreKind[];
  counts: {
    waiting: number;
    to_check: number;
    rejected: number;
    all: number;
    /** Per kind scored, one score per grid or lamella: its first answer passes
     * (Accept) or fails (Reject); later answers for it are after_help. A lamella
     * the run took through the step with no item is missing, and a fail; one
     * whose items the agent closed unanswered is closed, and a fail too. */
    scores?: Record<
      string,
      {
        passed: number;
        failed: number;
        open: number;
        after_help?: number;
        missing?: string[];
        closed?: string[];
      }
    >;
    /** Per score (grid, site, milling), one per grid or lamella: failed when any
     * part there failed, open while one waits, passed when all passed. */
    by_score?: Record<string, { passed: number; failed: number; open: number }>;
  };
}

/** One row of GET /app/agent/recent. */
export type RecentRow = Narrow<
  S["RecentRow"],
  { evidence: Evidence | null; kind: "you" | "message" | "note" | "action" }
>;

/** One line of GET /app/agent/transcript: what fibsem-agent printed. */
export interface TranscriptLine {
  t: string;
  /** context: what fibsem-agent says of the session, "Playbook set: autolamella, ...".
   * done: the step it names finished, so it no longer shows as running.
   * picture: an image a lab's tool answered the step with, at *path*. */
  kind: "said" | "step" | "done" | "failed" | "context" | "picture";
  text: string;
  verb?: string;
  seq?: number;
  /** For "done", "failed" and "picture": the step it was. */
  step?: number;
  /** For "picture": where it is, under the agent folder ("pictures/<session>-<seq>.png"). */
  path?: string;
  /** For "done" and "failed": how long the step took, in seconds. */
  took_s?: number;
  /** A subagent's line: the seq of the Agent call that started it. */
  run?: number;
  /** For the Agent call that starts a subagent: the subagent's name. Its "done"
   * line's text is the subagent's answer. */
  subagent?: string;
  /** For the Agent call that starts a subagent: the brief it was given. */
  brief?: string;
  /** For the Agent call that starts a subagent: the call's id, which a message
   * to its run names. */
  call?: string;
  /** For the Agent call that starts a subagent: the lead carried on while it
   * ran, and its answer came on its own. */
  background?: boolean;
  /** On a subagent call's "done": whether it agreed with the decision it checked. */
  verdict?: "agree" | "concern";
  /** On a subagent call's "done": the subagent says someone should look before going on. */
  attention?: boolean;
  /** On a step: its run ended (stopped, crashed, or the session resumed)
   * before it answered, so it no longer runs. */
  ended?: boolean;
  session_id: string;
}

export type EvidenceAnswer = Narrow<
  S["EvidenceView"],
  {
    preview: ImagePayload | null;
    marks: Marks | null;
    by: "operator" | "agent";
    /** The marks drawn on *source*, when it is not this image. */
    source_marks: Marks | null;
    verdict: "good" | "bad" | null;
    judged:
      | { kind: string; index: number; label?: string; verdict?: "good" | "bad"; moved_to?: { x: number; y: number } }[]
      | null;
    /** What the operator last said of this whole picture. */
    said: "good" | "bad" | null;
  }
>;

/** One experiment in /app/experiment/recent. */
export type ExperimentEntry = S["ExperimentEntry"];

/** The session's log (`GET /app/log`): records newest last, and the `until`
 * that reads the page before. */
export type LogRead = S["LogRead"];
export type LogRecord = S["LogRecord"];
export type FileEntry = Narrow<S["FileEntry"], { kind: "folder" | "text" | "image" | "other" }>;

export type FolderListing = Narrow<S["FolderListing"], { entries: FileEntry[] }>;

export interface StackFacts {
  channels: {
    name: string;
    color: string;
    excitation_wavelength: number | null;
    emission: string | null;
    exposure_time?: number | null;
    // per plane, 1 the sharpest; absent for a single plane
    sharpness?: number[];
    sharpest_plane?: number;
  }[];
  z_planes: number;
  z_step: number | null;
  z_positions?: number[] | null;
  acquired_at?: string | null;
}

/** GET /app/experiment/files/{path}: a text file's text, or an image's preview. */
export type FileRead = FileEntry & {
  text?: string;
  truncated?: boolean;
  preview?: ImagePayload;
  summary?: { fm?: StackFacts; [key: string]: unknown };
  info?: ImageInfo | null;
};

/** One value on an image's bar: `HFW 80 µm`, its *title* said in full on hover. */
export interface ImageField {
  key: string;
  label: string;
  title: string;
  value: string;
}

/** What the bar under an image says (fibsem.server.image_payloads.fields_info). */
export interface ImageInfo {
  kind: string;
  header: ImageField[];
  fields: ImageField[];
  time: string | null;
  scalebar: { length: number; label: string; fraction: number } | null;
}

/** GET /app/experiment: one row per item; Volume's positions add the slices planned and cut. */
export type ItemSummary = S["LamellaRow"] & { iterations?: number; slices_cut?: number };

/** One image of an item's stack: a slice, by the iteration that cut it. */
export type StackSlice = S["StackSlice"];

/** GET /app/experiment/items/{name}/stack?role=: the item's images of one role, in iteration order. */
export type ItemStack = S["ItemStack"];

export interface Defect {
  verdict: string;
  actor: string;
  reason: string;
  at_task: string;
}

/** GET /app/experiment/items/{name}: the facts the cards use. */
export type ItemDetail = Narrow<S["LamellaDetail"], { defect: Defect | null }>;

export interface HistoryOperation {
  kind: string;
  label: string;
  status: string;
  detail: string;
  started_at: number | null;
  ended_at: number | null;
  facts: [string, string][];
  figure: string | null;
  stages: {
    name: string;
    text: string;
    strategy: string;
    said: string;
    figure: string | null;
    monitors: { name: string; said: string; figure: string | null }[];
    drift: HistoryOperation[];
  }[];
}

export interface HistoryRun {
  task_id: string;
  task_name: string;
  status: string;
  status_message: string;
  started_at: number | null;
  ended_at: number | null;
  duration: number | null;
  images: string[];
  images_replaced_by: string | null;
  outside_task: boolean;
  decided_by: string[];
  operations_summary: string;
  operations_open: boolean;
  operations: HistoryOperation[];
}

export interface HistoryFilter {
  show: "all" | "images" | "operations";
  status: "all" | "failed" | "cancelled";
  task: string | null;
  decided_by: "anyone" | "agent" | "operator";
  order: "oldest" | "newest";
}

/** GET /app/experiment/items/{name}/history */
export type ItemHistory = Narrow<S["ItemHistory"], { filter: HistoryFilter; runs: HistoryRun[] }>;

/** GET /app/experiment/grids: one row per grid. */
export type GridSummary = S["GridSummary"];

/** GET /app/experiment/grids/{name} */
export type GridDetail = S["GridDetail"];

/** GET /app/experiment/grids/{name}/outputs/{file}/markers */
export type GridMarkers = Narrow<
  S["GridMarkers"],
  {
    image: {
      width: number;
      height: number;
      pixel_size?: number | null;
      hfw?: number | null;
      beam_type?: string;
    } | null;
  }
>;

/** One recorded action of the experiment replay. */
export type ReplayRow = S["ReplayRow"];

/** GET /app/experiment/replay: every recorded action, in time order. */
export type ReplayTimeline = S["ReplayTimeline"];

/** A replay image and what is drawn over it, in fractions of the image (+y down). */
export type ReplayImage = S["ReplayImage"];

/** GET /app/experiment/replay/{index}: the instrument at one recorded action. */
export type ReplayView = Narrow<S["ReplayView"], { stage_position: Record<string, number | string | null> | null }>;

/** A named place on a stage map, in metres on the map's plane (+y down). */
export type MapPlace = S["MapPlace"];

/** What a stage map draws (fibsem.geometry.stage_places.StageMapPlaces). */
export type StageMapPlaces = S["StageMapPlaces"];

/** The stage at a moment, as the stage card draws it; angles in degrees. */
export type StageDrawing = S["ReplayStage"];

/** This instrument's Slack notifications (`/app/notifications`); the token is never served. */
export type NotificationSettings = S["NotificationSettings"];
