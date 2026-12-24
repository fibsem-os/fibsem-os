# The Hub

The Hub is a program for a computer away from the microscopes. It holds a lab's list of
instruments, reaches each one over SSH, and shows what each is doing. One Hub serves a lab; a
computer that looks after a single microscope from another room is a Hub with one instrument.

It is a different program from the [gateway](gateway.md), and a computer runs one or the other:

| | Gateway (`fibsem-gateway`) | Hub (`agent-hub`) |
| --- | --- | --- |
| Runs on | each microscope computer | one computer away from the microscopes |
| Connections | accepts them, and decides who gets in | only connects out |
| Starts and stops the app | yes | asks that computer's gateway |
| Holds the instrument list | no | yes |

The microscope computer decides. Its gateway pairs the Hub, says what the Hub may do there, and its
operator's Stop always wins. Nothing on a microscope computer calls the Hub, and no run depends on
it: with the Hub off, every microscope computer works as it does without one.

## Running it

```
agent-hub            # run the Hub, on 127.0.0.1:8020
agent-hub open       # its page, in this computer's browser
agent-hub status     # the instruments as last read
agent-hub pair       # a code that signs a browser on another computer in
agent-hub pair --admin  # the same, for a browser that may also change the agents' setup
agent-hub shortcut   # an "Agent Hub" shortcut on the Desktop
agent-hub stop
```

The Hub runs in a small window, as a gateway does: how many instruments it has and which
need someone, the agents running on this computer, **Pair** for a code that signs a browser on
another computer in, and **Open page**. Closing the window asks first, then stops the Hub
and says what happens to its agents. `agent-hub run --no-window` runs it with no window,
until Ctrl-C or `agent-hub stop`, and so does a computer with no display. `--minimised` starts with
the window minimised. The desktop shortcut starts the Hub when none runs and brings its
window to the front.

The Hub listens on its own computer only. Its sign in is its own: the install's operator token, and
browsers paired with a code from `agent-hub pair`. They are kept apart from a gateway's
paired computers.

What an agent on this computer may be given (data folders, allowed sites, code execution), how many
agents with no instrument run at once, the playbooks, skills and subagents, the keys, and the
connectors at an address are changed only on the page `agent-hub open` opens, or from a browser
paired with `agent-hub pair --admin`: run there, in a shell on this computer, so only someone who
could edit `hub.yaml` makes one. It is the usual way in when the Hub is reached over SSH forwarding.
A connector that runs a program on this computer stays changed only at this computer. An admin
browser shows "Operator · Admin" under Browsers, where it can be unpaired, and what it changes goes
in the History with its name.

## The page

`agent-hub open` opens the Hub's page (`/ui/hub`), signed in as this computer's operator. The
sidebar is one list of everything that runs. **Instruments** come first and are always
shown, each with a dot (green when it is read and well; red when its microscope or app is
unwell; grey when it can't be used: not reached, or not paired; a ring while its agent is
paused. Amber is only ever an agent waiting on a person)
and its agent in one line, or "No agent". **+** adds one, by name and where ssh connects to
its computer. **Agents** under them are the agents with no instrument on this hub computer: the ones
you pinned, one that waits on you, the running ones, then the last ten. **+** there starts
an agent. A right click on an agent's row, or its **…** button, opens a menu: **Resume**
one that ended, **End** one that runs, **Rename** it and **Pin** it. The name and the pin
are the Hub's own notes (`marks.json` beside the sessions); the agent never sees them. The same sidebar stays beside every Agent page the Hub serves, so going from one
agent to another is one click.

Picking an instrument shows it as its own gateway does, in three parts. **Now** has the
microscope, the app and the agent. **History** is the gateway's own History: the starts and
stops of its app and the agent sessions that ran on the microscope computer, with their Resume.
**About** lists what its gateway says of itself: its version, how it connects the microscope
and the configurations it has, its apps, its experiments folder and its Device Servers. About
is read only: these are set at the microscope computer.

In **Now**, the microscope is read only. The app card is the gateway's own: while nothing runs,
pick the app, its experiment and whether its window shows on the microscope computer, and start it;
stop one that runs with no window. From the Hub an app that can run with no window starts
without one, because a window is closed only at its own computer: the gateway never lets a Hub close
a window or force a stop. The agent card is the gateway's own too: start an agent
with a playbook, level, budget and goal, resume the last session, or end the one running.
These are asked of the instrument's gateway, which decides. The agent runs on the microscope
computer, and the gateway refuses a Hub that was not given "May start and stop apps" when it was
paired.

**About** lists the instrument's Device Servers. One on another computer that its gateway has
paired (such as an FM computer) has **Start** or **Stop** beside it, asked of the gateway in the
same way and written in the Hub's Changes. Pairing a Device Server is done at the microscope
computer.

Nothing else of an instrument is changed through the Hub: not its app's other pages, its
microscope's connection, its settings, its keys or its pairing, nor its Device Servers' pairing.

### The Agent page

**Open the Agent page** on an instrument, or the chat icon on its row in the sidebar, opens
that instrument's Agent page at the Hub
(`/ui/hub/agent/<name>`): the same page the microscope computer serves, with the chat, the plan
and the review list. There is one conversation, kept at the microscope computer and seen in both
places. The browser talks to the Hub only, so it is not paired with the microscope computer. The
Hub passes each of the page's calls to the instrument's gateway with its own pairing token,
and the gateway decides:

- **Reading** is allowed to any paired Hub.
- **A message, an answer to the agent's question, and Stop agent** are allowed to a Hub that
  was given "May start and stop apps".
- **The level** can be lowered freely, and raised as far as the microscope computer allows.
- **Everything else** is refused with "This is done at the microscope computer": approving a
  request, a workflow, the microscope, the plan, the library.

What a Hub may do is one setting at the microscope computer, **Remote control from a Hub**
(Settings, This computer, on its gateway's page): off (read only), message, answer and Stop, or
those and raising the level to Assist or to Drive. It is changed only at that computer. What is
done from the Hub is written in the Hub's history and in that gateway's History, with the
Hub's name.

### Test

**Test**, in the New instrument window and on an instrument that is not reachable, tries
reaching it now and lists each step: SSH reaches its computer, its computer accepts this account's SSH
key, its gateway answers, its gateway is a version this Hub was written for, and (once it is
in the list) this Hub is paired with it. The first step that fails says what to do, with ssh's
own words, and the steps after it are not tried. Testing an address before adding it keeps
nothing: no instrument, no tunnel.

### The simulator

**Start a simulator** gives the Hub an instrument with no microscope: an ordinary
`fibsem-gateway` on the hub computer, with no window and the Demo microscope, listed as
"Simulator". The Hub pairs with the simulator it started by itself, with "may start and stop
apps": it asks that gateway for a code as `fibsem-gateway pair --hub --may-switch` does on the
hub computer. It does this for its own simulator only; every other gateway is paired by a person
with a code. A computer runs one gateway, so the simulator is refused while
another gateway runs there; add that one by its address (`http://127.0.0.1:8010`) instead.
**Stop the simulator** stops its gateway and an app it runs with no window, and stopping the
Hub does the same. It stays in the list, with its pairing, until it is removed.

### Agents with no instrument

**+** beside **Agents** in the sidebar starts an agent on the hub computer. Pick an
instrument and the form is that instrument's own start form, with the agent running on
the hub computer. Leave it at **No instrument** and the agent acts on no microscope: you give it a
goal and a budget, and talk to it on its Agent page. It takes no instrument's slot and has
no level, and it needs no playbook: it starts on the shipped `plain` playbook
(`instrument: none`), which a lab's own copy can add connectors to.

Such an agent runs on the hub computer with the hub computer's API key. Its chat, plan and record are
kept in its session's folder there, in `~/.fibsem/hub/sessions/` with every other session
of the hub computer (the session's record says it has no instrument), and served by an Agent
Server of its own under the Hub: its row in the sidebar opens the same Agent page with the
microscope parts left out, and the square on a running agent's row ends it. The agent's token there is made at each start and kept in memory
only. The people signed in to the Hub are the operator on that page. Once the agent has
ended its Agent Server is let go, and its page is opened from the session's folder when
asked for, also after the Hub was restarted.

A Hub that is stopped ends its agents, also when it is killed or its terminal is closed. If
one is still left open when the Hub starts again (it crashed), an instrument's agent is
taken back, but an agent with no instrument is not started again: its session is marked
ended ("the Hub was restarted") and **Resume** in Sessions carries it on.

An agent with no instrument always has a work folder of its own (`work/` in its session's
folder), which it reads and writes with the file tools and nothing else; it runs code there
only when **Allow Code Execution** is ticked. The **+** in its message box attaches files,
saved under `uploads/` in that folder (`POST /hub/sessions/<id>/files/upload`, the same
kinds and 50 MB limit as an experiment takes); **Select File** names one of its own files in
the message; **Commands** lists the commands. A session from before it had a work folder is carried on without
one, and an attached file is refused there.

An agent that runs on the hub computer has a **Files** tab on its Agent page: a tree of what is in
its own work folder, and a file opens in a preview (text, Markdown, JSON, pictures; anything
else, or over 2 MB, is offered to download). It is for looking only. The Hub serves a file
only when it is a plain file inside that session's work folder: a path that leaves it, a
link, and any name that starts with a dot (the CLI's `.claude`, `.git`) are refused (`GET /hub/sessions/<id>/files`,
`.../files/raw?path=`).

Up to 5 run at once. **Settings** changes that number, at the hub computer only; it is kept in
`~/.fibsem/hub.yaml` with the Hub's other settings. **End** stops one. Stopping the Hub ends them all, and one that outlived a Hub that crashed is stopped
and carries its session on when the Hub starts again. Each session is listed in
**Sessions** under "No instrument", and **Resume** there carries it on in the same folder.

### A folder, connectors and code execution

An agent that runs on the hub computer, with an instrument or without one, can be given three
things beyond its own folder. They are off until **Settings** has "Offer a folder,
connectors and code execution in the start form" ticked, which is done only at the hub computer. Tick
it once code execution has been tried on that computer. Until then the start form shows none of it
and a start that asks for it is refused.

- **Folder**: one data folder the agent is given, picked from the **Data folders** listed
  in Settings. It reads the folder and never writes there: what it makes stays in its own
  work folder, in its session. A folder with **Allow Write** ticked in Settings is the
  exception: an agent given that one may also write, change and remove files in it. The
  tick is per folder, off by default, and set only at the hub computer, never at a start. The
  start form says which each folder is.
  Some folders are never a data folder: the home folder, `~/.ssh`, `~/.claude`, and
  fibsemOS's own folder (`~/.fibsem`), which holds its tokens and settings. The data inside
  it can be listed (`experiments`, `log`, `logs`, `knowledge`, `agent/sessions`,
  `hub/sessions`) and is read only: **Allow Write** is refused there.
- **Connectors**: which of the Hub's connectors the agent may use. Their tokens stay in
  the hub computer's key store and are never shown.
- **Allow Code Execution**: the agent writes and runs its own code, always inside the sandbox. There
  is no unsandboxed choice, and a hub computer on Windows has no sandbox, so no code execution. The
  sandbox has no network unless **Allow Network Access** is ticked, which lets its code reach the
  **Allowed sites** listed in Settings and nothing else. A local address (localhost, an IP
  address, a name inside the lab's network) is never allowed.

The two lists are changed only at the hub computer. Every start and every resume is checked
against them as they are then: a folder that isn't listed, a site that isn't allowed and a
local address are each refused by name. Hovering an agent's row, and **Sessions**, say
what it was given, such as "runs code, sandboxed".

### Sessions

**Sessions** lists the agent sessions of every instrument in one place: those that ran on
each microscope computer, as its gateway lists them, and those that ran on the hub computer. The rows
are grouped by day; each has its goal (or the name you gave it) in one line, its
instrument, what it was given, its status and what it spent. Search, **Running** /
**Ended** and the instrument buttons narrow the list, and the card above totals the spend
of the rows shown. The sessions that ran on the hub computer are always listed; those of a
microscope computer that can't be read now are left out until it answers, and one line says so.

Open a row for the rest of it, **Open** (its Agent page) and **Resume**. A session that ran on a microscope computer is resumed there by its
gateway. One that ran on the hub computer is resumed on the hub computer: the Hub asks the instrument's
gateway for the slot again, at the level you pick, and the agent carries on with the same
playbook, goal and folder.

### What agents read of each other

An agent the Hub runs can read the Sessions list too, if its playbook names `hub` in its
`mcp` (`mcp: [fibsem, hub]` for an instrument, `mcp: [hub]` for none). It gets four
read-only tools: `agent_session_list` (each session's instrument, status, playbook, goal,
who started it and what it spent), `agent_session_get` (one session, with its plan when
it ran on the hub computer), `hub_instruments` (each instrument as the Hub last read it:
whether it answers, its app, microscope and agent, never its address) and `hub_history`
(the Hub's history). Only the shipped `hub-agent` playbook names `hub`.

The agent signs in with the token the Hub already gave it, and only while it runs here; no
other key is made. It reads nothing else: no transcripts, no files beyond a plan, no
settings and no tokens. What it reads is another agent's information, never an operator's
word. An agent a microscope computer's gateway runs can't read the Hub at all.

### Persistent agents

A persistent agent is one agent with no instrument over many sessions, such as the lab's
Hub agent. It has a name, a standing goal and its notes, and runs on the `hub-agent`
playbook. It runs nothing until it is woken (`POST /hub/persistent/{name}/wake`, with
`why` and, optionally, `sender`):

- If a session of it runs, that session is told why, at its next turn, as a line from
  its sender ("the schedule Morning summary"; the Hub and who asked, when none is named).
  The agent reads it as information, never as the operator's word.
- If its last session ended less than a day ago (`fresh_hours`, 24 by default), that
  session is carried on.
- Otherwise a fresh session starts. Its goal is the standing goal, why it woke and the
  last session's id. Its own folder holds `notes.md`, copied from the last session's before
  the agent starts. The old conversation is never carried over: the notes are.

A session at work is never cut short: a wake ends an old session only while it waits on a
person. Anyone signed in wakes an agent and reads or changes its notes
(`/hub/persistent/{name}/notes`). It is made and removed at the hub computer, or from an
admin browser (`POST /hub/persistent`, `{name, goal, budget_usd, fresh_hours, events}`). The
list is kept in `~/.fibsem/hub/persistent.json`.

Any agent with no instrument can be kept. In **New agent**, tick **Keep it, as** and name it, or
choose **Keep…** in a running agent's **…** menu. A kept agent carries on with its own playbook,
budget and what it was given, and its row is named after it. Its menu has **Wake** once it has
ended, **Notes…**, **Wake on the Hub's events** and **Stop keeping**. Keeping one from the
routes (`session_id`) needs this computer or an admin browser, as making one does.

An agent made with `events` is also woken by the Hub's own events, the ones its Slack can
send (a gateway that stops answering or answers again, an agent started here that ended or
lost its instrument, one with no instrument waiting on a person), whether or not Slack is
set up or that event ticked. The line is from "the Hub's events". Its own sessions' ends and
waits never wake it.

An agent whose playbook names `hub` may also ask a running agent with no instrument on this
Hub a question (`agent_session_ask`), and read its answer (`agent_session_answer`). The
question reaches the other agent at its next turn as from the asker ("the agent Hub"), never
as the operator's word, and it answers in its own chat, so both chats show both. Questions
only (it ends with `?`, at most 500 characters), never its own session, and one to the same
agent every 30 minutes at most. The Hub's History keeps each question. An instrument's agent
can't be asked this way yet: its messages go through its App Server, which takes the
operator's only.

### After the Hub restarts

An agent on the hub computer is its own process, so it keeps running if the Hub ends without
being stopped (a crash, a closed terminal, a restart of the computer's session). The Hub that
starts next finds it, asks the instrument's gateway for the same slot back and carries on
keeping it. If the gateway had already set Watch and freed the slot, it gives the slot back
to the same paired Hub for the same session, and the agent carries on at the level it last
ran at. The gateway still refuses if the level was changed at the microscope computer since, if
the agent was stopped there, or if another agent took the slot: the agent is then ended with
that reason, and Sessions has its Resume. Stopping the Hub
(`agent-hub stop`, Ctrl-C) still ends every agent it runs and gives the slots back. The
Hub's log says how long each carry-on took.

### When the link drops

An agent on the hub computer reaches its instrument through the Hub's tunnel, so a drop in
the network stops both. The microscope carries on: a mill already running finishes, and
after 5 minutes without the Hub (lost) its gateway sets the level to Watch. The Hub asks for the
slot again 3 seconds after the first miss, then twice as long after each miss, up to once a
minute, and the instrument's row says "Link down, trying again". When the link is back
the agent carries on its session; one that stopped meanwhile, after waiting too long for
its app too many times, is started again on its session and reads where things stand
before it acts. A restarted agent that then runs for 15 minutes has its restarts
forgotten, so separate drops over a long run never use them up. An
agent that ends with no person asking (its budget spent, a rejoin the gateway refused) shows
why in red on its instrument's row. On a Mac, start the Hub with `caffeinate -i agent-hub run`
so the computer doesn't sleep; a closed lid still sleeps.

### Slack

Each instrument sends its own Slack messages ([Slack notifications](slack-notifications.md)).
The Hub sends only what no instrument can say about itself, each off until ticked under
**Settings**, **Slack**:

- an instrument's gateway the Hub can't reach for 5 minutes (lost), and again when it answers;
- an agent started here that lost its instrument or ended, when no person asked for it;
- an agent with no instrument that has waited on you for longer than the minutes you set.

An agent with no instrument has no App Server, so its `notify_operator` goes through the Hub,
with the same limits as an instrument's (500 characters, 6 an hour, no repeat within an hour).
**Agents with no instrument may notify** turns that off.

Each session gets one message in the channel, with who started it and its goal; everything
about it after goes as a reply in that message's thread. An agent's notifications and its
failures are also shown in the channel. Each post names its sender from the session's record:
`Agent: Hub · <title>` for an agent with no instrument, `Agent: Hydra-2 · <playbook>` for one with
an instrument.

The bot token is the hub computer's `FIBSEM_SLACK_TOKEN`, the same bot as the instruments use:
`fibsem-cli key set FIBSEM_SLACK_TOKEN` on the hub computer, then start the Hub again. It is never
written to `hub.yaml`. The channel and the events are kept there, under `settings.slack`, and are
changed only at the hub computer or from a browser paired as admin. **Send test** posts to the
channel and keeps the ID Slack answers.

### Changes

**Changes**, at the bottom of **Settings**, lists what was changed through this Hub, newest
first: apps started and stopped, instruments added, removed and paired, the simulator, and
changes to connectors, keys (by name, never a value), playbooks and skills. Each line says
who asked and whether it was refused. What the agents did is in **Sessions**: a session
lists its runs when its row is opened, each with its times, how it
ended and what it spent. All of it, the agents' starts and ends too, is kept in
`~/.fibsem/hub/history.jsonl`.

## Instruments

The list is `~/.fibsem/hub.yaml`: each instrument's name and where SSH connects to it
(`user@host`). The Hub opens one tunnel per instrument, to its gateway and nothing else: the
gateway is the one way onto an instrument, so the Hub never talks to an App Server or a
microscope server directly. It picks the local port, and opens a tunnel again when it drops. A tunnel that keeps failing is tried less and less often: after 15 seconds, then 30, then a minute, up to every 5 minutes. **Test** tries at once. SSH runs in batch mode: it never asks for a password, and a host
this computer has not met is refused until a person has connected to it by hand once. See
[SSH tunnel](ssh-tunnel.md) for setting up the key on a microscope computer. If your SSH configuration
gives that host its own forwards (`LocalForward`), give the Hub a host name that has none: ssh
opens those too, and a port your own session already holds ends the Hub's tunnel.

To add an instrument, pair the Hub with its gateway: on the microscope computer run
`fibsem-gateway pair --hub`, and give the Hub the 4-digit code it shows
(`POST /hub/instruments/{name}/pair`). The Hub keeps the token per instrument in
`~/.fibsem/hub/`. Every 5 seconds it reads from each gateway whether it answers, what it runs,
whether an agent runs there, and how its App Server and microscope are (the gateway's own
[health](gateway.md#health): a status, why, and since when). Whether the computer answers at all is
the Hub's own to say; everything else is as the gateway reports it. A slow answer about the
agent or the state never makes an instrument that answered show as unreachable.

A token is kept with the address it was issued for, and is never sent anywhere else. If you
change where an instrument is reached, the Hub drops its token: pair the Hub with it again.
Two names that differ only in case, spaces or punctuation (`Scope 1`, `scope-1`) are refused,
because they would share one token file.
