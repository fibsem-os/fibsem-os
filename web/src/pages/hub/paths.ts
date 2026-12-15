const AT = "/ui/hub/agent/";
const SESSION_AT = "/ui/hub/session/";

function named(path: string, at: string): string | null {
  if (!path.startsWith(at)) return null;
  const name = decodeURIComponent(path.slice(at.length).replace(/\/$/, ""));
  return name || null;
}

/** The instrument an Agent page at the Hub is for, from its path; null on any other page. */
export const agentInstrument = (path: string) => named(path, AT);

/** Where the Hub serves *name*'s Agent page. */
export const agentPagePath = (name: string) => AT + encodeURIComponent(name);

/** The session with no instrument an Agent page at the Hub is for, from its
 * path; null on any other page. */
export const agentSession = (path: string) => named(path, SESSION_AT);

/** Where the Hub serves the Agent page of a session with no instrument. */
export const sessionPagePath = (id: string) => SESSION_AT + encodeURIComponent(id);

/** Where the calls of that session's Agent page go: its own Agent Server on the hub computer. */
export const sessionApiBase = (id: string) => `/hub/agent-server/${encodeURIComponent(id)}`;

/** A part of the Hub's own page. */
export type Tab = "instruments" | "sessions" | "pairing" | "customise" | "settings";
const TABS: Tab[] = ["instruments", "sessions", "pairing", "customise", "settings"];

/** Where the Hub's sidebar leads: a part of the Hub's page (an instrument's,
 * with its name; the overview of all of them with *overview*), or one of its
 * two New forms. */
export type Go = { tab: Tab; instrument?: string; overview?: boolean; ask?: Ask } | { add: "instrument" | "agent" };

/** What an instrument's page opens asking, from its sidebar menu: End's
 * confirmation, or the form that resumes its last session. */
export type Ask = "end" | "resume";

/** The Hub's page, opened at *to*. */
export function hubPath(to: Go): string {
  const query = new URLSearchParams();
  if ("add" in to) query.set("new", to.add);
  else {
    if (to.tab !== "instruments") query.set("tab", to.tab);
    if (to.instrument) query.set("instrument", to.instrument);
  }
  const text = query.toString();
  return text ? `/ui/hub?${text}` : "/ui/hub";
}

/** What `hubPath` asked for, read back from the page's address. */
export function askedOfHub(search: string): {
  tab: Tab;
  instrument: string | null;
  add: "instrument" | "agent" | null;
} {
  const query = new URLSearchParams(search);
  const tab = query.get("tab") as Tab | null;
  const add = query.get("new");
  return {
    tab: tab && TABS.includes(tab) ? tab : "instruments",
    instrument: query.get("instrument"),
    add: add === "instrument" || add === "agent" ? add : null,
  };
}
