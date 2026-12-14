import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardTitle } from "@/components/ui/card";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { FIELD, SlackText } from "@/shell/Settings";

interface HubSlackSettings {
  enabled: boolean;
  channel: string;
  channel_id: string;
  agent: boolean;
  events: string[];
  wait_minutes: number;
  link: string;
}

interface HubSlackView {
  settings: HubSlackSettings;
  token_set: boolean;
  token_name: string;
  events: { name: string; label: string }[];
  at_this_pc: boolean;
}

const KEY = ["hub/slack"];

/** The Hub's own Slack messages: only what no instrument can say about itself
 * (fibsem.hub.slack). Each instrument sets its own on its own Settings. */
export function HubSlackCard({ badge }: { badge?: ReactNode }) {
  const client = useQueryClient();
  const slack = useQuery({ queryKey: KEY, queryFn: () => api<HubSlackView>("/hub/slack"), retry: false });
  const put = useMutation({
    mutationFn: (change: Partial<HubSlackSettings>) =>
      api<HubSlackView>("/hub/slack", { method: "PUT", body: JSON.stringify(change) }),
    onSuccess: (answer) => client.setQueryData(KEY, answer),
  });
  const test = useMutation({
    mutationFn: () => api<{ channel_id: string }>("/hub/slack/test", { method: "POST", body: "{}" }),
    onSuccess: () => client.invalidateQueries({ queryKey: KEY }),
  });
  if (!slack.data) return null;
  const { settings: s, token_set, token_name, events, at_this_pc: here } = slack.data;
  const set = (change: Partial<HubSlackSettings>) => {
    test.reset();
    put.mutate(change);
  };
  const box = (checked: boolean, onChange: (on: boolean) => void, label: ReactNode) => (
    <label className="flex items-center gap-2">
      <input
        type="checkbox"
        className="accent-primary"
        disabled={!here}
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
      />
      {label}
    </label>
  );
  return (
    <Card className="flex flex-col gap-3 text-[13px]">
      <CardTitle className="flex items-center gap-2">
        Slack
        {badge}
      </CardTitle>
      {box(s.enabled, (enabled) => set({ enabled }), "Send the Hub's messages to Slack")}
      <div className="grid grid-cols-[110px_minmax(0,1fr)] items-center gap-x-3 gap-y-2">
        <span className="text-muted-foreground">Bot token</span>
        <span>
          {token_set ? "Set" : "Not set"}
          {!token_set && (
            <span className="text-muted-foreground">
              {" "}
              · fibsem-cli key set {token_name} on this computer, then start the Hub again
            </span>
          )}
        </span>
        <span className="text-muted-foreground">Channel</span>
        <span className="flex items-center gap-2">
          <SlackText
            value={s.channel}
            save={(channel: string) => set({ channel })}
            placeholder="#lab-agents"
            aria-label="Channel"
            disabled={!here}
          />
          <span className="text-muted-foreground">one thread per session</span>
        </span>
        <span className="text-muted-foreground">Open links at</span>
        <SlackText
          value={s.link}
          save={(link: string) => set({ link })}
          placeholder={`${location.origin}/ui`}
          aria-label="Open links at"
          disabled={!here}
        />
      </div>
      {box(s.agent, (agent) => set({ agent }), "Agents with no instrument may notify")}
      <span className="text-xs font-semibold text-muted-foreground">Tell me when</span>
      {events.map(({ name, label }) => (
        <label key={name} className="flex items-center gap-2">
          <input
            type="checkbox"
            className="accent-primary"
            disabled={!here}
            checked={s.events.includes(name)}
            onChange={(e) =>
              set({ events: e.target.checked ? [...s.events, name] : s.events.filter((n) => n !== name) })
            }
          />
          {label}
          {name === "agent_waiting" && (
            <>
              <span className="text-muted-foreground">for</span>
              <input
                key={s.wait_minutes}
                type="number"
                min={0}
                aria-label="Minutes"
                disabled={!here}
                defaultValue={s.wait_minutes}
                className={cn(FIELD, "w-16 tabular-nums")}
                onBlur={(e) => {
                  const minutes = Number(e.target.value);
                  if (e.target.value !== "" && minutes >= 0 && minutes !== s.wait_minutes)
                    set({ wait_minutes: minutes });
                }}
              />
              <span className="text-muted-foreground">min</span>
            </>
          )}
        </label>
      ))}
      <span className="flex items-center gap-3">
        <Button disabled={!here || !token_set || !s.channel || test.isPending} onClick={() => test.mutate()}>
          Send test
        </Button>
        {test.isSuccess && <span className="text-muted-foreground">Sent to {s.channel}</span>}
        {(test.error || put.error) && (
          <span className="text-destructive">{((test.error || put.error) as Error).message}</span>
        )}
      </span>
    </Card>
  );
}
