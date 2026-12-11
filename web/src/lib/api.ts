// The App Server, as this browser reaches it. The token keys are the ones the
// old /chat page used, so a browser it paired stays paired.
import { createContext, type ReactNode, useCallback, useContext } from "react";

const OPERATOR_KEY = "fibsem-operator-token";
const PAIRED_KEY = "fibsem-paired-token";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly errorType?: string,
  ) {
    super(message);
  }
}

let token: string | null = null;

// Where every call goes: this server, or on the Hub's page one instrument's
// gateway through the Hub ("/hub/instruments/<name>"), for a whole page of
// that instrument's (its Agent page) served by the Hub.
let base = "";

// On the Hub's page of an instrument whose agent keeps its record on the hub
// computer: where the agent's own calls go, its Agent Server there.
let agentBase: string | null = null;

/** Send every call of this page through *prefix*. Set before the page renders. */
export function setApiBase(prefix: string) {
  base = prefix;
}

/** Send the agent's own calls (its chat, plan, record, events and library)
 * to *prefix*, the rest still through `setApiBase`'s; null for none. A request
 * the agent made and a level change stay the instrument's: its gateway
 * decides them. */
export function setAgentBase(prefix: string | null) {
  agentBase = prefix;
}

const AGENT_SERVER = /^\/app\/(agent|events|library)(\/|$|\?)/;
const INSTRUMENTS = /^\/app\/agent\/(requests|connect)(\/|$|\?)/;

function baseFor(path: string, method: string = "GET"): string {
  if (agentBase === null || !AGENT_SERVER.test(path) || INSTRUMENTS.test(path)) return base;
  if (/^\/app\/agent\/level(\/|$|\?)/.test(path) && method !== "GET") return base;
  return agentBase;
}

/** *path* as this page reaches it, for a fetch made outside `api`. */
export const apiPath = (path: string) => baseFor(path) + path;

/** fetch, with no answer at all (the server down, the network gone) an ApiError
 * that says so, status 0, rather than the browser's "Failed to fetch". */
async function reach(path: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(path, init);
  } catch {
    throw new ApiError(0, "Can't reach the microscope computer.", "unreachable");
  }
}
const listeners = new Set<() => void>();

function stored(store: () => Storage, key: string): string | null {
  try {
    return store().getItem(key);
  } catch {
    return null;
  }
}

/** The token from the URL fragment, this tab, or this browser's pairing. */
export function loadToken(): string | null {
  const fragment = new URLSearchParams(location.hash.slice(1)).get("token");
  if (fragment) {
    // The window's link carries the operator token; it is kept for this tab.
    history.replaceState(null, "", location.pathname + location.search);
    setToken(fragment, "operator");
    return token;
  }
  token = stored(() => sessionStorage, OPERATOR_KEY) || stored(() => localStorage, PAIRED_KEY);
  return token;
}

export function getToken() {
  return token;
}

/** A paired token stays in this browser; the operator token, in this tab only. */
export function setToken(value: string, kind: "paired" | "operator") {
  token = value;
  try {
    if (kind === "paired") localStorage.setItem(PAIRED_KEY, value);
    else sessionStorage.setItem(OPERATOR_KEY, value);
  } catch {
    // storage off: for this page load only
  }
  listeners.forEach((listener) => listener());
}

/** Why the token was last forgotten: refused by the server, or unpaired here. */
export let forgotten: "refused" | "unpaired" = "refused";

export function forgetToken(why: typeof forgotten = "refused") {
  forgotten = why;
  token = null;
  for (const store of [() => sessionStorage, () => localStorage]) {
    try {
      store().removeItem(OPERATOR_KEY);
      store().removeItem(PAIRED_KEY);
    } catch {
      // storage off
    }
  }
  listeners.forEach((listener) => listener());
}

export function onTokenChange(listener: () => void) {
  listeners.add(listener);
  return () => void listeners.delete(listener);
}

async function answer<T>(response: Response): Promise<T> {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = body?.detail;
    const message = (typeof detail === "string" && detail) || detail?.message || detail?.error || response.statusText;
    throw new ApiError(response.status, message, detail?.error_type);
  }
  return body as T;
}

// A read of the instrument waits behind whatever it is doing. The server is
// asked to answer its last value after READ_WAIT_S (with its age), and a read
// that still has no answer after READ_TIMEOUT_MS is given up as busy.
const READ_WAIT_S = 1;
const READ_TIMEOUT_MS = 10000;
export const BUSY_MESSAGE = "The microscope is busy. Readings resume when it is free.";

const isInstrumentRead = (path: string, init: RequestInit) =>
  (init.method ?? "GET") === "GET" && /^\/microscope(\/|$|\?)/.test(path);

async function call(path: string, init: RequestInit, at: string = baseFor(path, init.method)): Promise<Response> {
  const read = isInstrumentRead(path, init);
  const headers: Record<string, string> = { Authorization: `Bearer ${token}`, "Content-Type": "application/json" };
  if (read) headers["X-Fibsem-Read-Wait"] = String(READ_WAIT_S);
  const timeout = read && !init.signal ? AbortSignal.timeout(READ_TIMEOUT_MS) : undefined;
  try {
    const response = await reach(at + path, { ...init, headers, signal: init.signal ?? timeout });
    if (response.status === 401) forgetToken();
    return response;
  } catch (error) {
    if (timeout?.aborted) throw new ApiError(0, BUSY_MESSAGE, "busy");
    throw error;
  }
}

/** A call with this browser's token. A 401 forgets the token, so the app asks to pair again. */
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  return answer<T>(await call(path, init));
}

/** The same call, of the server that serves this page itself, wherever
 * `setApiBase` sends the page's other calls. */
export async function ownApi<T>(path: string, init: RequestInit = {}): Promise<T> {
  return answer<T>(await call(path, init, ""));
}

/** The response itself, for an answer that is not JSON (a file, an array of
 * planes); the server's detail as an ApiError when it fails. */
export async function apiResponse(path: string, init: RequestInit = {}): Promise<Response> {
  const response = await call(path, init);
  if (!response.ok) await answer(response);
  return response;
}

/** A file route's bytes, of the server that serves this page itself. */
export async function ownFile(path: string): Promise<Blob> {
  const response = await call(path, {}, "");
  if (!response.ok) await answer(response);
  return response.blob();
}

/** An instrument read, with how old its value is: null when read just now,
 * else the seconds since, while the microscope is busy. */
export interface Reading<T> {
  value: T;
  age: number | null;
}

export async function reading<T>(path: string): Promise<Reading<T>> {
  const response = await call(path, {});
  const age = response.headers.get("X-Fibsem-Read-Age");
  return { value: await answer<T>(response), age: age === null ? null : Number(age) };
}

/** An image route's bytes as an object URL, for an <img> that can't send the token. */
export async function imageUrl(path: string): Promise<string> {
  const response = await reach(base + path, { headers: { Authorization: `Bearer ${token}` } });
  if (response.status === 401) forgetToken();
  if (!response.ok) throw new ApiError(response.status, response.statusText);
  return URL.createObjectURL(await response.blob());
}

/** POSTs *body* to a route that answers a file, and saves it under the name the
 * server gives (Content-Disposition), else *fallback*. */
export async function download(path: string, body: unknown, fallback: string): Promise<void> {
  const response = await reach(base + path, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (response.status === 401) forgetToken();
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new ApiError(response.status, detail?.detail?.message ?? response.statusText, detail?.detail?.error_type);
  }
  const named = /filename\*=UTF-8''([^;]+)/.exec(response.headers.get("Content-Disposition") ?? "");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await response.blob());
  a.download = named ? decodeURIComponent(named[1]) : fallback;
  a.click();
  URL.revokeObjectURL(a.href);
}

/** The pairing routes, which take no token. */
export async function unauthed<T>(path: string, body?: unknown): Promise<T> {
  const response = await reach(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return answer<T>(response);
}

/** What this browser calls itself in the paired list: "Firefox on Linux". */
export function browserName(): string {
  const ua = navigator.userAgent;
  const browser = /Edg\//.test(ua)
    ? "Edge"
    : /Firefox\//.test(ua)
      ? "Firefox"
      : /Chrome\//.test(ua)
        ? "Chrome"
        : /Safari\//.test(ua)
          ? "Safari"
          : "A browser";
  const os = /Windows/.test(ua)
    ? "Windows"
    : /Mac OS X/.test(ua)
      ? "macOS"
      : /Android/.test(ua)
        ? "Android"
        : /iPhone|iPad/.test(ua)
          ? "iOS"
          : /Linux/.test(ua)
            ? "Linux"
            : "";
  return os ? `${browser} on ${os}` : browser;
}

/** Which server a card's calls reach: the one that serves the page, or, on the
 * hub's page, one instrument's gateway through the hub (*prefix*). *pc* is how
 * the card names the computer its agent runs on. */
export interface Reached {
  prefix: string;
  pc: string;
  /** Where an agent for this instrument can run, when there is a choice
   * (the Hub's page). A place with *start* is started at that route, as it
   * is, with *sent* added to what the form sends; one without, at the
   * gateway's own start. */
  places?: { key: string; label: string; start?: string; sent?: Record<string, unknown> }[];
  /** For a start at a place with *start*: more fields for its form, and what
   * they add to what is asked ("settings"). */
  more?: ReactNode;
  settings?: Record<string, unknown>;
}

const ReachedContext = createContext<Reached>({ prefix: "", pc: "this computer" });
export const ReachedProvider = ReachedContext.Provider;
export const useReached = () => useContext(ReachedContext);

/** `api`, for the server this part of the page reaches. */
export function useApi(): typeof api {
  const { prefix } = useReached();
  return useCallback(
    (path: string, init?: RequestInit) => api(prefix + path, init),
    [prefix],
  ) as typeof api;
}
