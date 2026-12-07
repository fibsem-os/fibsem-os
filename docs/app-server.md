# The App Server and the Agent, Explained

What the AutoLamella App Server is, what an AI agent can see and do through
it, and how to connect one — locally or from another machine.

(Setup commands for the `fibsem-mcp` MCP server live in
[fibsem/ai/agent/mcp/README.md](../fibsem/ai/agent/mcp/README.md); this guide is the *what* and
the *why*.)

## What it is

When you enable the App Server, AutoLamella hosts a small, token-protected
API on your machine while a microscope is connected. An AI agent (Claude,
Codex, or anything that speaks MCP or plain HTTP) can connect to it and watch
your session: the workflow, the queue, the images on screen, the proposals the
workflow is stopped on. Raise its level to Drive and it can also act — decide
those proposals, start and stop workflows, change supervision, edit task
parameters.

Nothing about your workflow changes when the feature is off, and nothing about
it changes when the feature is on but no agent is connected. The server is an
observer with a doorbell, not a second driver.

## Turning it on

1. **Tools → App Server**: tick *Serve this session*. It is saved, so the
   next launch starts the same way. The App Server (one process
   per microscope) serves with or without a microscope; until one is
   connected, `/microscope` answers *not connected* and the web app's
   Microscope page shows a Connect card.
2. Connect a microscope, from the window or the web app. The server follows
   the connection; it does not restart.
3. **Tools → App Server** also shows the server: whether it is running, which
   services it serves, when the agent was last heard from, and the
   event log. *Serve the microscope* there also serves the routes that
   reach the instrument, everything under `/microscope`: who it is, its
   state, its devices and its services (milling, stage movement, spot burn,
   sample handling, imaging, alignment), reads included. It is saved too, and changing
   it restarts a running server; a connected agent carries on. It starts
   off, because a read of the instrument is hardware access, not
   monitoring. Only the agent's level resets at every launch.
4. The **Agent chip** in the status bar shows and sets the agent's level
   (below). Its card links to the web app's **Agent page**, where you answer
   the agent, message it and connect one (*Connect an agent…*). A message
   waits until the agent's current turn ends, marked *Not read yet* until
   then. To have it read at once, press *Interrupt now* on the waiting
   message, or start the message with `/now` ("/now wrong lamella, go
   back to 02"): the agent's turn is cut short and it reads the message
   straight away. That stops the turn, not the run, and leaves the level
   as it is; the Stop button is still the brake. Type `/` in the message
   box for the commands: `/now`, `/btw` and `/status` (a side question asking
   where things stand, answered with a short table below it of each task's
   items done and left, the item count, what runs now and the plan's steps
   done, counted from the experiment record rather than by the agent), `/note` (a note on the session's record that wakes
   the agent for nothing; it sees it with its next turn) and
   `/level off|watch|assist|drive`. Start a
   message with `/btw` to ask a quick side question ("/btw what does the 0.72
   mean?"): the answer comes back in the same chat, marked *Side answer*,
   without interrupting what the agent is doing, and neither the question nor
   the answer joins the agent's conversation. It answers only from what the
   agent already knows, so it can't look anything up or act; an instruction
   sent with `/btw` is not acted on, so send instructions as ordinary messages.
   Both go on the session's record. Side answers need `fibsem-agent`; an agent
   run another way gets a `/btw` message as an ordinary one.

## The agent's level

One knob, on the Agent chip in the status bar, set in two clicks:

| Level | The agent can |
|---|---|
| **Off** | nothing: every request is refused |
| **Watch** | see everything below and add notes; never act |
| **Assist** | also stop what it started itself, suggest decisions on proposals, and ask you to approve anything else it wants done |
| **Drive** | also decide proposals, start and stop (a run, or a mill it didn't start), change supervision, re-queue, and edit configuration; with the microscope served, use it too |

Every launch starts at **Watch**. The level lasts the session: nothing in any
file raises it. Changing it is recorded on the event stream, with you as the
actor.

While the agent is at Assist or Drive the chip's card has **Stop agent**. It drops
the agent to Watch at once, with no confirmation, and the agent is told it was
stopped. If the agent is using the microscope, Stop agent also stops what it
is doing: a mill, a spot burn, an auto focus or live imaging. A stage move
already under way finishes. A running workflow keeps running; its own Stop is
beside the chip.

Using the microscope directly (moving the stage, acquiring, milling) needs
Drive and *Serve the microscope*. At Assist the agent asks for it.

## Approving the agent's requests (Assist)

At Assist the agent asks before it acts. When it does, the Agent chip turns
amber ("Agent asks") and its card says what it asks in one line. You decide
on the web Agent page (*Open in Agent page* on the card). Each action is shown with
what it acts on and what it changes (a setting shows old → new). These
lines are written by the app from the actions themselves, not by the agent.
Under them is the agent's reason. The picture beside it is the image the agent
judged from, its evidence, with any points or areas it marked: a beam image has
the actions' values drawn on it too, while an image the agent drew itself is
shown as it is. Without evidence the picture is the image the values were
measured on, and "No evidence" shows under the reason. Evidence is kept in the
experiment as a drawn picture (`drawn/<name>-<time>.png`, its marks in the note
beside it), and the Agent page's record has an "evidence" link on each row that
cites some.

- **Approve** runs the actions in order, each checked as if the agent had
  made the call at Drive. The block shows each one's progress. If one is
  refused (a run has the microscope, a setting changed since the agent read
  it), the rest are not run, and the status bar's failure line says how far
  it got and why.
- **Reject…** runs nothing. You can tell the agent why; it gets your words.

One request waits at a time. Changing the level or pressing Stop agent
cancels a waiting request, and stops an approved one before its next action.

Each request is saved in the experiment's event record (`events.jsonl`): what
the agent asked and why, who approved or rejected it and why, or why it was
cancelled, and each action's result. A request still waiting when the app
closes is never run, and the record shows it was not decided.

## What the agent can see (Watch and above)

Reading is the point of the feature:

- **Status and queue** — what is running, which item, what is next.
- **The protocol** — task list, supervision settings, schedules.
- **What your screen shows** — the SEM/FIB images on display, as small
  previews, with when they were acquired. Not a fresh acquisition: the agent
  sees what you see.
- **Pending proposals** — when a supervised task stops on a proposal (a
  position, a point of interest, a detection, a mill's pass), the agent sees
  the same proposal, with the image its values sit on.
- **Events** — task starts and finishes, milling progress, proposals asked
  and decided (and by whom), as a live feed.
- **Run history** — the run summary and each item's produced files.
- **Each item's details** — status, failure flag, point of interest,
  alignment area, milling angle, and where its poses put the stage.
- **Grids** — each grid the experiment records, its quality verdict and task
  history, its SEM/FIB/FM overviews as previews, and where your items fall on
  an overview (computed in the app, in that image's pixels, with each item's
  status). Records only: which slot a grid is in is a live hardware fact the
  agent does not get here.

Every image travels as a downscaled preview that carries its own scale: the
preview's size, the source image's size, the field width, and the physical
size of a source pixel. Positions are never left to guesswork — a point
proposal states its convention in the payload (metres, origin at the image
centre, +y up), detected features are in source-image pixels, and alignment
areas are fractions of the frame. An agent drawing on or measuring against a
preview should always use the scale in the payload it arrived with — the live
view's field width can differ from the acquisition's.

## What the agent may do (Drive)

At Drive the agent may:

- **decide proposals** — through the same decision as your Continue. The
  first decision wins: you can always decide first. Every decision is
  attributed to whoever made it, in the History tab and on the record. A
  decision on a position, an alignment area or a detection can carry the
  agent's own values; out-of-bounds values are refused before anything is
  written;
- **start and stop workflows** — the same as your Run and Stop buttons, and
  stop milling. Stopping a run, or a mill the workflow or you started, needs
  Drive or a request you approve at Assist; at Assist the agent stops only its
  own command. Every stop carries the agent's reason, which the record keeps.
  At Watch it cannot stop anything: a watching agent that sees trouble tells
  you, and the Stop button is yours;
- **change supervision** — flip a task between automated and supervised,
  mid-run;
- **re-queue a task** — "run 03's fiducial again" during a run.

It may also edit an item's details
(point of interest, alignment area, description, defect verdict), schedule
tasks ("start polishing at 6am"), and edit task parameters — an
item's milling depths, currents, imaging settings — as targeted patches
against exactly the state it last read (a concurrent edit of yours makes the
agent's write stale, and it is refused, never merged). A task already
running has copied its settings and is refused outright; pending tasks pick
changes up when they start. Every applied change is recorded on the
timeline, old value and new. Supervision and what a task requires are not
parameters: a parameter edit that names them is refused, and they change
only through their own requests, which leave the agent's parameter edits
current.

At Drive the agent can also start a **grid screening run** — the Grids
view's Run or Screen all grids, remotely — over the grid tasks in your
protocol. It is refused while any run is going, and a good agent shows you
the plan (every grid, its load, its tasks) before it starts one.

## Using the microscope (Drive, microscope served)

With *Serve the microscope* on, an agent at Drive may also use the
microscope directly: move the stage, acquire images, change beam and detector
settings, and mill. Each command is in control of the microscope while it
runs, so it never acts beside anything else:

- while a workflow run or a microscope script is in control, the command is
  refused with `409 microscope_busy`, naming who is in control;
- while the run waits on a proposal, the run lends control: whoever decides
  it may act, one command at a time, and the run carries on when it ends;
- stopping never takes control, so a stop is never refused by whoever is in
  control. The agent stops its own command at Assist; anything else (a mill
  the workflow or you started) needs Drive. A stop when nothing is milling
  answers 409 `NothingToStop`.

Your own buttons don't take control yet, so nothing stops an agent's command
running beside something you started by hand. Set the agent to Watch while
you work at the microscope yourself.

The app follows: a stage move shows in its stage position like one of yours
would. With the microscope not served, every `/microscope` route answers 404
`microscope_off`, saying so, at any level from Watch up (at Off, every
request answers 403 `agent_off`).

## Supervised tasks and the agent

A supervised task's proposal goes to you and to any connected agent alike.
The first decision wins, and you can always decide first. The window shows the
ordinary orange border, attention button and sound whether or not an agent is
connected, and the record keeps who decided. At Watch the agent sees the
proposal and can tell you what it would decide. At Assist it can suggest a
decision: a request whose only action is the decision. The Agent chip says
"Agent suggests", and the web Agent page shows the agent's reason and the
suggested value drawn on the proposal's image. Approve decides the proposal as
suggested: the record has the agent's decision, approved by you. Reject drops
the suggestion, with an optional reason that goes back to the agent, and the
proposal stays up for you; deciding it yourself cancels the suggestion. At
Drive it may decide it, or suggest a decision that is yours to make.

## The event log

**Event log** in Tools → App Server, and on the agent card, opens the web
app's Events page in your browser: what the agent, the operator and the run
did, as one filterable table that follows the event stream live. The page is
also under Events in the web app's rail.

The web app is served by the gateway (`fibsem-gateway`, on this computer's port 8010),
which passes the page's calls to the App Server; the button starts the gateway
first if it isn't running. It hands the page the operator's token in the URL
fragment, which stays in the browser (fragments are never sent over the network
or written to server logs). The agent's level doesn't affect it.

## Connecting an agent

**On the same machine**, use *Connect an agent…* on the web Agent page and
paste the text into Claude Code. The agent
registers the MCP server by its absolute path, checks the connection with
`fibsem-mcp --check`, and reports its level. For Claude Desktop the text says
which entry to merge into `mcpServers` in its config file. The agent connects
through the gateway (`fibsem-gateway`), which pairs every agent on this computer
([Pairing](gateway.md#pairing)). The token isn't in the text: the gateway writes
`~/.fibsem/gateway.json`, which the `fibsem-mcp` MCP server finds by itself. Its token
only asks to connect: the first time, the gateway's Overview and the Agent page show
**Agent wants to connect**, naming the
client, where it connects from and the computer user it runs as. **Allow** gives it a
token of its own, kept in `~/.fibsem/agent/`, so later connections don't ask;
it is listed under **Pairing** on the gateway's page with Unpair. **Deny…**
refuses it, with your reason, and it can ask again after a minute. With
**Always allow agents logged in to this computer** ticked under **Pairing**, an ask
that reaches the gateway from the computer itself, over SSH too, is
allowed without asking; it still acts only at the level you set. An ask from
another computer's address still asks. One agent per microscope: allowing or
pairing a new agent unpairs the one before. By hand, registering the MCP server is:

```bash
claude mcp add -s user fibsem -- fibsem-mcp
```

`-s user` registers it for all your projects; without it, `claude mcp add`
covers only the current directory's project.

**From another machine**, go through an SSH tunnel to the microscope computer:
[Running the agent on another computer](ssh-tunnel.md) sets it up. Show a code
for an **Agent** under **Pairing** on the gateway's page, run `fibsem-mcp pair <code>`
on that machine, and point the MCP server at the tunnel's end, the gateway's port:

```bash
claude mcp add -s user fibsem -- fibsem-mcp --url http://localhost:8010
```

(Or set `FIBSEM_SERVER_URL`.) The server binds to localhost by default and
speaks plain HTTP: anyone who can read the traffic can read the token, so
don't serve it on a network address instead of using the tunnel.

Any MCP-speaking agent works, and so does anything that can send HTTP with a
bearer token — the MCP server is convenience, not a requirement.

## The security model, briefly

- **A token per agent.** An agent on this computer asks to connect and you allow it;
  one on another computer pairs with a code. Either gets a token of its own,
  listed with Unpair, all at the gateway. `gateway.json`'s token only asks. The event log has
  its own token, which reads the monitoring routes and nothing else. No
  token, no access.
- **Access fails closed.** Reading needs a valid token and a level above Off;
  acting needs Drive; using the microscope needs Drive and the microscope
  served.
- **The level lasts one session** — set by whoever is at the microscope,
  back to Watch when the app restarts. A microscope reconnect or a services
  change restarts the server but not the session: the level and the agent's
  token stand, so a connected agent carries on. There is nothing in any
  config file that raises it.
- **Localhost by default.** Out of the box, only processes on the same
  machine — running as someone who can read your files anyway — can even
  attempt to connect. A program running as the operator's own account is
  trusted as the operator (see [Who is trusted on this computer](gateway.md#who-is-trusted-on-this-pc)).
- **One server per machine.** A second AutoLamella refuses
  to start its own while one is alive. A program set on it can still start
  one with another discovery file; another program connected to the same
  microscope shows as **Shared** on the gateway page.
- **Everything is attributed.** Decisions carry who made them; the event stream
  and the log keep the record.

## When something is off

- *The dialog says "Not running"* — *Serve this session* is off, or the
  server did not start (the dialog says so; see the log).
- *The MCP server exits with "no server found"* — it waited for a server that
  never appeared; start AutoLamella (with the feature on) first, or pass
  `--url` explicitly.
- *A tool says "Waiting for the operator to allow this agent"* — the web
  Agent page shows **Agent wants to connect**: click Allow, and the agent's
  next call goes through.
- *The agent says it can't act* — it is at Watch. Raise it from the Agent chip
  if you want it to: to Assist, where it asks you before each action, or Drive; refusals name the level (`level`, or `ask_first` at Assist),
  a stop (`agent_stopped`) or Off (`agent_off`).
