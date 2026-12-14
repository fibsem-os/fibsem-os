# The Gateway

The gateway (`fibsem-gateway`) is a small, always-on program on a microscope computer. It starts
and stops the app there, so a hub on another computer, or a browser, can do it without
anyone at the computer. The app is either **off** (nothing holds the microscope) or **running**:
the app's host, with its window at this computer (as a desktop launch opens it) or without one
(as `fibsem-autolamella-server` runs it).

It never touches the microscope itself; the app it starts does. Without the gateway
installed, nothing changes: desktop launches work as they always have.

A computer runs one App Server at a time, and the gateway runs one app at a time. Clients on the
computer (`fibsem-agent`, `fibsem-cli`, the `fibsem-mcp` MCP server program, the gateway itself) find it
through its discovery file, `~/.fibsem/app-server.json`. A second app's App Server is
refused while a live one runs, and says which one (its pid and address).

## Installing it

```
fibsem-gateway install
```

On Windows this puts a "fibsemOS Gateway" shortcut in your Startup folder, so the gateway
starts when you log on, with its window minimised and no console. It needs no admin rights.
`fibsem-gateway uninstall` removes it. To run it once by hand: `fibsem-gateway run`.

To stop the gateway, close its window, or run `fibsem-gateway stop`.
`fibsem-gateway restart` stops it and starts it again with the same flags. A gateway that doesn't answer is ended by its process id.

The app starts with no microscope. Connect one in the window, or on the gateway's page once
the app is up (**Connection**, with the configurations saved on this computer). To have the app
connect as it starts, give connection flags to `install` or `run` (`--manufacturer`,
`--ip-address`, `--config`): every start then connects with them.

The gateway listens on this computer only (`http://127.0.0.1:8010`). Another computer reaches it
over an SSH tunnel: see [Running the agent on another computer](ssh-tunnel.md).

The gateway's port also serves the App Server's routes: a call to `/app/...`,
`/microscope/...`, `/services/...` or `/capabilities` on 8010 goes to the App Server running
on this computer, and its answer comes back unchanged (status, headers and body, streamed). The
caller's token goes on as it came and the App Server checks it as ever, so one tunnel to 8010
is enough for a client. With no app running the gateway answers 503 `no_app`; a client reads
that, and an app that stops answering mid-call (504 `app_lost`), as the App Server not
answering, as it would calling the App Server directly. A stop (the workflow's, a task's, the
agent's, or a device's stop or halt command) goes through connections of its own, so it never
waits behind other calls.

The gateway is the one place this computer pairs, and it serves the web app (`/ui`). The App
Server serves neither: it checks each call's token against the paired computers the gateway
keeps (`~/.fibsem/paired.json`) and the operator's token, and nothing else. Its own port
stays for now, for a program on this computer that names it.

### Pairing

Every browser, computer, agent and hub pairs at the gateway, with a 4-digit code from
**Pairing → Pair a computer…** on its page (or Tools → Host in AutoLamella, which opens the
page). Pick what pairs: **Operator** (a browser or
another computer, which acts as you), **Agent** (`fibsem-mcp pair <code>` on the agent's
computer; one agent per microscope, so it replaces the one paired before) or **Hub**. The
same list unpairs one.

An agent on this computer asks instead: a program here reads the connect token in the gateway's
`gateway.json` (readable by this computer's user only) and asks to connect. The ask shows on the
gateway's Overview and on the Agent page, with **Allow** and **Deny**; Allow pairs it as the
agent, listed with the rest. **Always allow agents logged in to this computer**, under Pairing,
allows an ask from this computer at once.

One agent holds the microscope's slot at a time: the one the gateway started, or one paired
another way. Taking the slot from an agent in use is always the operator's choice. Start
asks before it disconnects an agent paired another way. The Allow card says when allowing
ends the agent the gateway started, and Allow then ends it as its End does. Always allow
never replaces an agent in use (the gateway's running agent, or one the app heard from
before it was lost: 5 minutes): the ask waits on the card instead. Every Allow and Deny, by the
operator or by the setting, goes on the History.

An allowed agent (Claude Code on a laptop, say) holds the slot while it stays paired and the
app has heard from it in the last 5 minutes (until it is lost). The page says "Not answering"
from 30 seconds; only the slot and the level wait for the 5 minutes. When it stops holding it, the gateway sets
the level to Watch, as it does for a hub's agent. If it comes back, it carries on at Watch
until the operator raises the level.

An App Server run alone, with no gateway (tests, live evals, scripts), pairs nothing: its
agent token is the one its launcher sets in `FIBSEM_SERVER_TOKEN`, sent by the client the
same way.

## The window and the page

The gateway runs in a small window, on the taskbar (the Dock on a Mac). The window only says
that it runs and how: one line each for the app, the microscope, the Device Servers and the
agent, and how many asks wait on the page (a computer asking to pair, an agent asking to
connect, the role question). Starting, stopping, pairing and answering are all on the page:
**Open page** opens it, and **Restart** and **Stop** restart or stop the gateway. The desktop
shortcut brings the window to the front, starting the gateway first if none runs.
Its icon's badge shows the app: grey for off, blue with its window, purple without one. Closing the window asks,
then stops the gateway. Stopping it also stops an app without its window that isn't running a
workflow; an app with its window keeps running. A restart leaves the app running, and the
new gateway takes it back as it starts, so Stop and the app's state work again.
`--no-window` runs the gateway without it. On Linux the gateway first checks that Qt can open a
window there (a display, and libraries such as `libxcb-cursor0`); where it can't, the gateway
runs without a window, says so, and its log says why. Use its page instead.

### What this computer is for

The first time the page opens, it asks **What is this computer for?**: a microscope computer,
a device computer, or a lab hub. The likely one is picked to start with (a device computer
when it has a `device-server.yaml` and no microscope configuration). Until someone answers,
the gateway runs as it did before roles, with every part on, and the question waits on the
page.

The role is a starting point for four switches in **Settings → This computer**:

- **App**: start and stop the apps, and connect the microscope.
- **Agent**: the Agent Server, and agents started here or by a hub.
- **Device computers**: watch, pair with and start the Device Servers the microscope
  configuration names on other computers.
- **Devices**: this computer's own Device Server, from its `device-server.yaml`.

A microscope computer turns on App, Agent and Device computers (and Devices when it has a
`device-server.yaml`); a device computer only Devices; a lab hub none, and its page offers
**Open the Hub** instead. A part that is off isn't started, its section is hidden, and its
starts are refused (409 `part_off`). Turning Devices or Device computers off stops that Device
Server or that watching (closing its SSH tunnels) at once; an app or an agent already running
carries on until it ends. Only the operator at this computer changes the role and the
switches (`PUT /gateway/role`, `PUT /gateway/parts`); they are kept in the install
preferences.

The page (`/ui/gateway`) is a launcher: it starts and stops the app and the agent on this
computer. What a running agent is doing, and its questions, are on the app's Agent page. The list
on the left has four pages:

- **Overview.** A card each for the **Microscope**, the **App**, the **Device computers** and
  the **Agent**. While nothing runs, the Microscope card says whether the app connects as it
  starts and has the configuration picker (the default first), with **Edit configurations**
  in its title; the App card has the app, then the experiment folder, then one row of start
  choices (**Show the window on this computer**, **Connect to the microscope**, and **Also
  start device computers** when one is down) beside **Start**. An app
  shows only what its start takes: an app for an instrument that isn't a FIB-SEM may open
  no experiment, take no microscope connection, have no window of its own (it then runs
  without one), and have settings of its own (its server, a folder), passed to it as
  `--<name> <value>`. While it
  runs: the Microscope card is one row, with Connect or Disconnect, and the App card one
  row, with **Open the app** and **Stop app** (it asks first in a dialog; with its window,
  it closes the window). The Device computers card lists every Device Server, with how many
  are up in its title, and **New**. A running agent is one row too: its goal, what it runs
  with, **Open the Agent page** and **End**.
  Beside them, on the right (on top in a narrow
  window): **Waiting for you**, every ask that waits for someone at this computer in one
  list (what this computer is for, until someone picks; a computer asking to pair with
  its Device Server; an agent asking to connect), and **Recent events**, the last lines of
  History with a link to all of it. The count of what waits shows beside Overview.
- **History.** Every start and stop of the app, with who made it and from where, the
  agent sessions, and what the gateway noticed itself (a Device Server coming up or going
  down, a pairing ending), newest first. **All**, **App**, **Agent** and **Gateway** filter it, and **Show older**
  reads further back, so every session on this computer can be opened and resumed. A session
  opens to show its playbook, spend, how it ended and what it last said, and **Resume**.
- **Pairing.** The paired computers, agents and hubs, and a code to pair another
  (see [Pairing](#pairing)).
- **Customise.** The agent's setup: each row opens the Agent page's **Knowledge** window on
  that part. Through the gateway, its playbooks, skills, subagents, tools and connectors work
  with no app running (the gateway's Agent Server serves them); its entries need the app.
  - **Playbooks, Skills, Subagents:** what fibsemOS ships and the lab's own, each with its
    form or its file. Editing a shipped one saves the lab's copy. Editing is the operator's,
    and each save, new one or removal made through the gateway is in History.
  - **Connectors:** the lab's MCP servers (`~/.fibsem/agent/mcp.yaml`), each with
    **Test** (the tools it offers, asked as the agent asks), **Edit** and **Remove**, and
    its token's key. A connector is checked as the agent reads it, so one that wouldn't
    load can't be saved; the file before is kept as `mcp.yaml.bak`. A command connector
    runs a program on this computer at each agent start: it is added, changed, removed and
    tested only at this computer, and a new or changed command is saved only once you confirm
    its command line.
- **Settings.**
  - **Keys:** whether each key fibsemOS reads (and each connector's token) is set on this
    computer, and where from (the environment or the key store). Keys are write-only: the
    operator at this computer sets, replaces or removes one, and the page never shows it back.
    A computer paired as operator, a hub or an agent never changes a key; it gets
    **Copy command** (the `fibsem-cli key set` command to run on the computer). A connector's
    token is stored with where it may go (the scheme and host of its address, or its
    command line), and is sent nowhere else: edit a connector's address and its token
    must be set again. Add the connector before its token: until a connector names it,
    `fibsem-cli key set` refuses the name and says how to add one. A `fibsem-cli` that
    answers `invalid choice` for a connector's token is from before connectors could
    hold tokens (the 0.6 release, or main before 25 Nov 2026): update fibsemOS first.
  - **This computer:** whether a new app session lets agents use the microscope, whether an
    agent on this computer connects without your click (set at this computer only), the gateway's
    port (used from its next start), and the update check.
  - **Defaults:** what Overview fills in for the microscope, the app and the agent, kept in
    `~/.fibsem/gateway-defaults.json`, for each app: choosing an app shows its own, so one
    app's playbook and settings don't replace another's. Only the operator saves them.
  - **Gateway:** the version, **Restart** and **Stop**. Stopping the gateway from the page
    stops the app and any agent run. Start it again at the computer.

### Health

The gateway asks the App Server how it is every 5 seconds (its `/health`, timed), and how
its microscope is every 15 seconds and as soon as the app comes up or goes (its
`/microscope/health`: the connection, a Safety Halt, and when each device and service was
last heard from). Neither reaches the hardware: both are what the App Server already holds,
so asking never takes the microscope's locks or switches its imaging channel. "Last heard
from" is kept from the calls a run already makes: when one last came back, the last that
failed in the driver (a refusal such as a value out of range doesn't count), and the calls
running now. A call running over 2 minutes is slow, and once stuck, over 20 minutes, not answering (a long
command, such as a mill, never is); a driver error in the last 30 minutes with no call back
since is a fault. Noting a call never raises into it or holds it up. Each answers in one shape, at `GET /gateway/health` and in `GET /gateway`'s
`health`: a status (`ok`, `slow`, `not_answering`, `stopped`, `starting`, and for the
microscope also `not_connected`, `connecting`, `halted`, `fault` or `unknown` while the
app doesn't answer), why in a line, how long the answer took, and since when. A hub reads
the same. A piece that isn't well turns its dot amber on Overview, with the reason and for
how long under its row. The gateway only reports: it restarts nothing.

An app the gateway started is `starting` from its launch until its App Server first
answers (up to 3 minutes, for a slow first start), not `stopped` or `not_answering`; an
agent's Start in that time says the app is still starting.

Every fibsem program answers `GET /health` the same way, open to anyone: `{"status": "ok",
"program", "version", "api_version", "state"}`. The program is `fibsem-gateway`,
`fibsem-app-server` or `fibsem-agent-server`; `version` is fibsemOS's; `api_version` is the
version of that program's own routes (the gateway's are versioned apart from the App
Server's it passes on), so a hub can tell a gateway it is too old or too new for.

The bottom of the list says when there is newer code: "fibsemOS 0.6.3 available" when a
newer release is on PyPI, or "Update available" for a source checkout behind GitHub's
`main` (hover it for how many changes). The gateway asks when it starts and once a day after. Offline, or with a commit that
was never pushed, it shows nothing.

### Lost and stuck

One rule decides when a part has gone, everywhere:

- **Lost**: no answer for 5 minutes, so we can't reach it. A hub's agent whose link dropped, or
  an allowed agent the app no longer hears, then loses the slot and the level goes to Watch.
- **Stuck**: nothing moving for 20 minutes, though we reach it. A device call running that long
  makes the microscope not answering, and an agent turn its CLI never answers ends.

Pages say "not answering" at once; only the consequences wait. Each computer may change both, in
its preferences:

```yaml
install:
  liveness:
    lost_min: 5
    stuck_min: 20
```

A playbook may still give its own slow work longer (`call_limit_min`, `quiet_min`).

### The Device Server

On a computer with a `~/.fibsem/device-server.yaml` (a METEOR's or an AFM's computer, or a microscope computer
whose device needs a vendor's Python), the gateway also runs that computer's Device Server, as it
starts. It runs it with the Python the file names under `server.python` (another environment
on this computer, for a vendor's SDK), else its own:

```yaml
server:
  port: 8765
  python: C:\vendor\envs\sdk\python.exe
```

Overview shows it in the Device computers card, a row for each Device Server (running,
starting or stopped, and since when) and whether each device it serves answers (from its
`/health`, read with this install's Device Server token).
One that ends is not started again by itself: it shows stopped with its last
log lines, until Start. Stop ends it by its stop file, so it switches its devices off as it
ends. Only the operator starts and stops it; a hub reads it at `GET /gateway/device-server`.
Its log is in `~/.fibsem/logs/gateway/device-server-<time>.log`. Without the file, nothing
changes.


### Device Servers on other computers

The microscope reaches a device on another computer (a METEOR's FM, an AFM) through that computer's
Device Server, named by a `remote: <address>:<port>` entry in the microscope configuration.
The gateway reads those entries from the configuration the app connects with (the app's own,
else the one chosen on Overview, else the default), so there is no second list, and asks
each Device Server how it is every 10 seconds, with the token this computer was paired with there.
Overview lists them in the Device computers card, beside this computer's own: running, not
answering, not paired, another version (its routes are another minor version's), or tunnel
down, and whether each of its devices answers. `GET /gateway` has the same list in
`device_servers`, which is what a hub reads.

An entry can name an SSH tunnel to its computer, and the gateway opens and keeps it open:

```yaml
hardware:
  devices:
    - name: fm
      driver: Odemis
      remote: 127.0.0.1:8765
      tunnel: meteor@meteor-pc
```

The Device Server then stays on its own computer's 127.0.0.1, and the gateway brings its port to
the same port here. The gateway runs this computer's own `ssh` as the same user, with their SSH key
and settings, and never asks for a password: setting the key up is a one-time step by a
person (`ssh-keygen`, then `ssh-copy-id meteor@meteor-pc`, then `ssh meteor@meteor-pc` once to
accept its host key). The gateway stores no secret and makes no key; when ssh can't connect,
the row says what ssh said. A port that already answers here, such as a tunnel opened by
hand, is used as it is.

New, in the Device computers card's title, points one device at a Device Server (its name, the address and port, and
the tunnel if any), and Remove, in a Device Server row's menu (**…**), takes it off. Each changes only that
device's entry in the configuration (its `remote:` and `tunnel:`), keeping the file as it was
beside it the first time (`<name>.yaml.bak`), and counts from the app's next connect. Only the
operator adds and removes them.

Each Device Server row is named by the devices it serves and the computer they are on (the
`info: name` in that computer's `device-server.yaml`, else its own name, once its Device
Server has answered; until then where it is reached). Under it is one status line, how it is
connected and since when ("Connected since 3:51 PM"), whose dot matches it (green up, amber
waiting, red down, grey not paired); a device that is not well takes that line. Beside it is
one action: Start, Stop, Pair or Cancel. A click on the row shows the rest: how it is
reached (SSH tunnel or direct link) and its address, the version that answers, and why it
is down with its last log lines.

#### Pairing a Device Server

Every Device Server row has **Pair**, with a tunnel or without one. Pair asks the Device
Server itself, the way its devices are reached: through its SSH tunnel, or on the lab
network when its `device-server.yaml` listens there. The Device Server passes the ask to the
gateway on its own computer (`POST /pair/ask`, then `/gateway/peers/ask` with the Device
Server's token), so nothing new listens on the network. Nothing comes back until the
operator at the device computer allows it: the ask shows there under **Waiting for you**,
with Allow and Deny, and lapses after 10 minutes. Meanwhile the row says "Asking… Allow it
at the device computer", with how long is left, and **Cancel** stops asking.

Allow pairs this computer twice there: with the Device Server (as `--pair` would), and with
that gateway, which then lets this computer start and stop its Device Server and nothing
else. Both tokens go only to the gateway that asked, and this computer keeps them in
`~/.fibsem/remote/` (user-only files, where `fibsem-cli pair-device` keeps its own). The
Device Server's token is the one the row's health is read with and the one that makes the
row **Paired**, so the two never disagree. How a pairing ended (paired, denied, lapsed)
stays on the row for 2 minutes and goes into Recent events.

**Pair with a code instead**, in the row's menu, is the fallback when nobody can allow it at
the device computer, or no gateway runs there: start the Device Server with `--pair` and
type the code it shows. A code pairs the devices only, so Start and Stop stay off for that
row. Start and Stop go through the device computer's gateway, which listens on its own
computer only, so they need the entry's `tunnel:`; a direct row that doesn't answer says to
start its Device Server at the device computer.

Unpairing that gateway in the device computer's Pairing ends its Device Server pairing too,
and Remove of the Device Server's last device here forgets both tokens.

#### Connections

**Connections**, at the top of the Overview, draws this computer and everything it is
connected to: the microscope, each Device Server (through a tunnel or direct, paired or
asking, up or down), the agent, and each paired hub or gateway. Beside it, **Who can reach
this computer** lists each paired browser, agent, hub and gateway with its role and grants,
when it paired and whether it is connected now (it called in the last 30 seconds) or when it
was last seen, with Unpair; the microscope computers paired with this computer's own Device
Server are listed there too. **What this computer is paired with** lists the Device Servers
and whether it can start them. "Last seen" is kept in memory, so it starts empty when the
gateway starts.

## The agent

The gateway can run the agent on this computer, next to the app. The agent reaches the app
through the gateway's port. The **Agent** card on the page
starts it with:

- a **playbook** (the default in Settings, else `fibsem-agent`, the general one);
- a **level** (Watch, Assist or Drive): the default in Settings, else the playbook's
  session `level`, else Watch;
- an optional **budget**, in place of the playbook's (the default in Settings is picked
  first);
- a **goal** for the session.

Under the goal, the playbook's `description` says what it is for. Beside it, **N rules**
opens the rules the agent follows every turn (the playbook's and those it builds on)
unless the goal or the operator says otherwise, so the goal need only say what is new
this session. Under them, **Edit the playbook** opens the playbooks to change them (editing a shipped playbook
saves the lab's own copy).

**Show configuration** lists what the playbook runs with: the model, budget, skills and
reminders.

Start needs:

- **The app running**, with its window or without, for the agent to act on the microscope.
  A microscope needn't be connected: without one the agent can still read and review an
  experiment. With no app, Start runs the agent on the gateway's Agent Server (below): it can
  talk, plan and keep its review list, and reaches the microscope once the app runs.
- **An API key**, stored once with `fibsem-cli key set ANTHROPIC_API_KEY` (see below).
- **A playbook that doesn't run code.** Windows has no sandbox for the agent's code.

If another agent is already connected, such as Claude Code from another computer, Start asks
first. **Disconnect and start** replaces it.

While it runs, the card shows the goal, and the playbook, level, spend and start time on one
line, with **Open the Agent page** and **End**. It says so when the agent is waiting for the
app or has restarted.

- **If the app restarts,** the agent waits for it and resumes the same session. That's at
  most 3 times an hour after the app restarts, and once an hour after a crash; once a
  restarted agent has run for 15 minutes, its earlier restarts no longer count. The gateway
  sets the level again each time, because the app starts at Watch: the level you last set
  while the agent ran (**Stop agent** counts as Watch), else the Start level. If the app
  kept running, its level is left as it is.
- **If the gateway closes,** the agent isn't started again by itself. A gateway that was
  closed on purpose (Quit) leaves its unfinished session for the operator: the Agent card
  shows "Last session ...: did not finish (the gateway closed) · Resume", and Resume
  offers the level you last set in that session. The same goes for a session not heard
  from for more than 15 minutes before the gateway started. After a gateway crash or a
  restart from its page, a session that was running a moment ago carries on.
- **End** asks first, then stops the agent and keeps the app, back at Watch. The app goes
  back to Watch whenever the gateway's agent ends: End, replaced by an **Allow**, or
  restarts used up. The session keeps the level you last set, for its Resume.
- **Start with no app running** starts the agent at once on the Agent Server, at the level you
  picked. When the app answers, the agent's calls go to it and the gateway sets the app to
  the level the agent runs at; nothing restarts. Resume works with no app the same way.
- **Stopping the app** from the gateway (Stop or a new start) leaves the agent running on the
  Agent Server, still paired, at the level you last set. When the same app and experiment
  answer again, it carries on there. A new start of another app or experiment ends it
  (the gateway compares the app and experiment it started; one opened by hand in the app
  isn't seen). End ends it. Quit leaves it for Resume, as above.
- **With no Agent Server** (it couldn't start), Start with no app leaves the agent waiting, and
  it starts once the app answers; stopping the app stops the agent first and leaves it
  waiting, carrying on once the next app answers, never on the app being stopped. A start
  still waiting for its app ends on Quit, since it never ran.

The page has **End** while one runs. A hub with "may start and stop apps" can start and
end the agent too. Each session's record and log are in
`~/.fibsem/agent/sessions/<date>-<session id>/`: its plan, transcript, review list and
handoff notes go in its `agent/` folder there, not in the experiment, so the experiment
holds only what the experiment made. The two name each other: `agent/experiment.json` in
the session's folder, and an `agent_session_joined` event on the experiment's record.
History lists the latest sessions, each with its status (running, waiting for its app,
ended, left unfinished when the gateway closed, or stopped without saying why) and the
experiment it worked on, and the Agent card shows the last one with **Resume**. The list
comes from `fibsem.gateway.records`, which reads the session folders and keeps no copy.

Running `fibsem-agent` by hand still works as before. The gateway doesn't need to be running
for it.

While the gateway runs, an agent never goes to the App Server directly: an App Server address
(an old `FIBSEM_SERVER_URL`, an MCP setting, a token kept for port 8001) is sent to the gateway
instead, so the one-agent slot, the Allow card and History apply to every agent. Without a
gateway, a client still finds an App Server running alone (tests, scripts).

The servers enforce it too. Each time the gateway starts the App Server (with or without its
window) or the Agent Server, it makes a new secret and hands it through that server's
environment (`FIBSEM_GATEWAY_SECRET`), never on disk. The server takes it out of its
environment as it starts, so the programs it starts in turn (the agent, a code sandbox) never
see it, and the gateway adds it to every call it makes or passes on (`X-Fibsem-Gateway`).
While the gateway runs, such a server refuses every call without it, whoever makes it, the
operator's token included (`401 through_gateway`, naming the gateway); the caller's token is
still checked after. Its `/health` and the stops are never refused, and a server left running
after its gateway closed answers as before.

An App Server the gateway didn't start (its window opened by hand) makes its own secret and
writes it into its `app-server.json` (this user's alone); the gateway adds that to the calls
it passes on, and while a gateway runs an agent's call without it is refused. The operator's
token and the App Server's own (an App Server run alone: tests, evals, scripts) never need
it, and giving control up is never refused. Only the App Server with this computer's usual
`app-server.json` makes one, so a second App Server with its own file (an eval) is never
refused, and websockets (which the gateway doesn't pass on yet) aren't checked. Any program
running as this user can read the file, so the secret guards against a mistake (an old
address or token), not against a program set on getting around the gateway.

### Who is trusted on this computer

The gateway guards the agent's way in. It does not guard the computer against its own user.
Anything that runs as the operator's account on the microscope computer is trusted as the
operator: it can read the files in `~/.fibsem` (the operator token, the Device Server token,
an allowed agent's token, `gateway.json`), and with them reach everything the operator can.
It can also start a second App Server with its own discovery file and port, which the
gateway doesn't see, or use the vendor's SDK directly. None of this is a hole in the
gateway: it is the boundary the design draws.

What the gateway does enforce, for every program that comes in through it:

- **One agent at a time.** Allowing, starting or giving a hub the slot pairs a new agent
  token and unpairs the one before; Start refuses while another agent runs.
- **Through the gateway only.** A server the gateway started refuses calls that skip it.
- **The level.** Every agent call is checked against the level the operator set.
- **One controller per App Server.** Control of the microscope is a lease, one holder at a
  time.

So keep anything that is not the operator out of that account:

- **The gateway's own agent** is already kept out: its code sandbox reads nothing outside its
  working folder, so it never sees `~/.fibsem`.
- **An agent on another computer**, the hub's included, holds only its own token. Give its
  SSH key port forwarding only, or its own Windows account: a key that logs in as the
  operator's account is a shell as the operator.
- **A tool someone runs at the computer** (Claude Code, a script) is the operator as far as fibsem
  can tell. Run it under another Windows account to keep it apart.
- **An agent with a shell outside a sandbox counts as the operator.** Claude Code, or any
  other agent run in the operator's account, can read `~/.fibsem` like any program there.
  `fibsem-agent --code` runs its commands in a sandbox kept to its own folder, and its
  `--read` and `--write` refuse `~/.ssh`, `~/.claude` and fibsemOS's tokens and settings in
  `~/.fibsem`. fibsemOS's experiments, logs and sessions may be given to read, never to write.
- **A shared Windows account counts as one operator.** When several people log in to the
  microscope computer as the same account, each of them, and anything each of them runs, is
  the operator. History can't tell them apart. Give each person their own account where who
  did what matters.

History says where each of the operator's calls came from. **page** means the gateway's own
page, which the browser marks as asked from the same site. **program** means anything else
holding the operator's token. It is a label, not a check: a program can send the same mark.

Another program on this computer connected to the same microscope is never refused, because
secondary connections are normal. It is shown instead: the gateway page reads the microscope
as **Shared**, with who else is connected, and the agent is told (`microscope_shared`). Only
programs under this account are seen, and the Demo is never counted.

The gateway runs the Agent Server (`fibsem-agent-server`) itself, with no window, from its start until it closes,
and starts it again if it ends (its log is in `~/.fibsem/logs/gateway/agent-host-*.log`). An
Agent Server already started by hand is used as it is and never stopped by the gateway. It
serves the agent's own routes: its events, session, plan, transcript, messages, level and
Stop. While no App Server runs the gateway passes calls to it, so the gateway's agent, and the
Agent page, work with no app; a call only the app serves (the microscope's, a workflow's) is
answered 503 `no_app`. The Agent Server keeps its own level, which the gateway sets as it does the
App Server's.

An agent with no App Server (no instrument, or an instrument served by something else) runs
against the same host. It sits behind the gateway the same way: it serves no pages and
pairs nothing, checks tokens against the gateway's `paired.json`, and the gateway passes calls
to it while no App Server runs. `fibsem-agent --host` asks to connect at the gateway, and the
operator allows it on the gateway's Agent page. Agents allowed on a host before this have to
ask again.

### The API key

Store it once on this computer, on the gateway's page (**Settings**, **Keys**, **Set…**) or with:

```
fibsem-cli key set ANTHROPIC_API_KEY
```

It asks for the key without showing it and keeps it in Windows Credential Manager (the
Keychain on a Mac), encrypted to this Windows login. The gateway reads it at each Start, so
there's nothing to restart, and passes it only to the agent, never to the app.
`fibsem-agent` run by hand reads it too. It's never shown, logged or sent anywhere else.
`fibsem-cli key status ANTHROPIC_API_KEY` says whether one is stored, and `fibsem-cli key
remove ANTHROPIC_API_KEY` removes it. An `ANTHROPIC_API_KEY` environment variable, if set,
is used instead.

Anyone using this Windows login can read the key, so use a key for this microscope alone, in
its own Console workspace with a monthly spend limit. To retire a key, disable it in the
Console first: that stops it everywhere. Then remove it here. To replace one, store the new
key, check the agent starts, then disable the old one.

### The MCP at /mcp/fibsem

The gateway serves the fibsem MCP over streamable HTTP at `/mcp/fibsem` on its own port,
so an agent on another computer needs only an MCP client and the SSH tunnel, not fibsem
installed ([Running the agent on another computer](ssh-tunnel.md)). It is the same MCP server
`fibsem-mcp` runs, in a child process of the gateway (`fibsem.ai.agent.mcp.served`),
started the first time something calls `/mcp` and stopped with the gateway. Its log is in
`logs/gateway/mcp-*.log`. Without the `mcp` extra on this computer, `/mcp` answers 503
`no_mcp`.

It takes the tokens the gateway already takes: an agent paired with a code, or the
operator's. Each MCP session calls the gateway's own port with its caller's token, so every
tool call meets the same checks as any agent's call: the slot, the level, and a connect
token's 403 `connect_first`. The child holds no token of its own, and it refuses any call
that didn't come through the gateway. Nothing is read or written on this computer for a caller: a
fetched file comes back in the answer.

`/mcp/fibsem/watch` streams the lines `fibsem-mcp watch` prints, for an agent to run in the
background; a watch started again carries on after the last event the caller's last one
read. The agent gets its watch's address from the `app_watch_link` tool: a code in the
link stands in for its token, opens that caller's watch and nothing else, and ends once
unused for 30 minutes. The `app_wait` tool answers the same lines, for a client that can't run commands in
the background. Agents the gateway or a hub start still run their own `fibsem-mcp` over
stdio.

Limits: a call with no token the gateway takes is refused 401 before the child starts; a
request that opens no MCP session is checked with the gateway whatever its method; at most
16 sets of address options are served at once (429 `too_many` after), 64 sessions each,
and 4 watches per token. Each session keeps its own answers for a dropped stream, at most
1,000 events or 64 MB, until it has been idle 30 minutes. The served MCP reaches into the
`mcp` SDK to keep those answers, so `pyproject.toml` asks for at least the version
tested (`mcp>=2.3,<3`), and an SDK that changes what it relies on fails at the first call
(`SdkChanged`) rather than silently; the dropped-stream test fails with it.

## The desktop shortcut

```
fibsem-gateway shortcut
```

This puts a "fibsemOS Gateway" shortcut on the desktop; AutoLamella's **Tools → Create Desktop
Shortcut → fibsemOS Gateway...** makes the same one. It starts the gateway if it isn't running
and opens its page signed in as the operator, so this browser needs no pairing. Nothing else
starts: pick the microscope, the app and the agent on the page. `fibsem-gateway open` does the
same from a terminal.

## Pairing a hub

A hub is a separate program on another computer, [`agent-hub`](hub.md). The gateway is the door
to this microscope computer: a hub reaches it only after it is paired here.

Pair a hub with a 4-digit code from `fibsem-gateway pair --hub --may-switch`, or pick
**Hub** under **Pairing → Pair a computer…** on the page. With **May start and stop apps** a
hub can also connect and disconnect the microscope, and start and stop a Device Server on
another computer that this gateway has paired (Pair, then Allow there); pairing one stays the
operator's. Without that grant a hub can only read
the gateway. Untick **May start and stop apps** on the page to take it back, or unpair the
hub. A hub can never force a stop past a running workflow; only the operator at the computer
can.

### An agent the hub runs

A hub with **May start and stop apps** can run an agent on its own computer for this instrument. It
asks the gateway for the instrument's one agent slot (`POST /gateway/agent/slot` with the
session, playbook, goal and level). The gateway runs the instrument's checks: the level, an
App Server or Agent Server to act through, and no other agent holding the slot. It then makes
the agent's token as it does for its own agent (kept only hashed), sets the level, and gives
the token to the hub in that answer, once. The agent's calls come back through the hub's SSH
tunnel to the gateway, so the Agent page here shows it as it shows the gateway's own agent,
under the name "playbook via hub". End on the page ends it.

The hub renews the slot every 10 s (`/gateway/agent/slot/renew`). If it goes quiet until it is
lost, 5 minutes (`install.liveness.lost_min` in the preferences), the gateway sets Watch, unpairs the
token and frees the slot. The same session can come back with the token it was given, at the
level it last ran at. A hub that was restarted no longer has that token: the same paired hub
gets the slot back for the same session without it, and a new token. It doesn't come back if the level was changed here since, if the agent
was stopped here, or if another agent took the slot. A different session never gets the old
level. A restarted gateway ends a hub's slot it doesn't know. The API key and the playbook's
code mode are the hub computer's concern, not this computer's.

A paired hub can also serve this computer's Agent page to a person at the hub computer. The hub's calls
for it come here with the hub's token, and the gateway passes on what a hub may ask as the
operator, with the hub's name beside it: a read of what the Agent page shows (the agent and
its record, the experiment, the workflow, events, knowledge, the library, and the microscope's
devices and services; never the text that connects an agent, and no other route),
and from a hub with "May start and stop apps" a message to the agent, an answer to it, Stop
agent, and a level change. The level is lowered freely and raised only as far as **Remote
control from a Hub** allows (Settings, This computer; `install.gateway.hub_remote`: `off`, `watch`,
`assist` or `drive`, set only at this computer). `off` leaves a hub its reads. Everything else a
hub asks of the app is refused, 403 `not_from_a_hub`. Each thing a hub does is in History
with its name.

## At the scope

Double-click the AutoLamella desktop shortcut as usual.

- With the gateway off, the window opens and the gateway shows the app running with its
  window until you close it.
- With the app running without its window, you're asked first: **Take over** stops it (and
  any workflow it is running), then opens the window; **Cancel** leaves it running.

Only the operator closes a window: on the gateway's page, or at the computer. A hub
can't. The window closes as its own close button does, so it saves and disconnects first. If
it asks a question as it closes, the gateway leaves it open to be answered at the computer and says
so. It is never killed.

Two things never hold the microscope at once: while a host the gateway didn't start is
running (a hand-run `fibsem-autolamella-server`), the gateway refuses every start.
