---
name: using-the-hub
description: How people use the Hub (agent-hub) and its pages - starting, ending, resuming, renaming and pinning agents, Sessions, Files, Settings, pairing, Test, the simulator, and what happens when the link drops. Read it when someone asks how to do something on the Hub, or an agent's own page there, before you answer.
---

# Using the Hub

People ask you how to do things on the Hub. Answer from this skill, naming the
button or menu as the page shows it. If this skill doesn't say, tell them you
don't know rather than guess, and point them to `docs/hub.md`. You can't press
anything for them: say what to click.

## What the Hub is

A program on a computer away from the microscopes (`agent-hub`). It lists the
lab's instruments, reaches each over SSH through its gateway, and runs agents
of its own. The microscope computer always decides: its gateway says what the
Hub may do there, and its operator's Stop wins.

The page has a sidebar: **Instruments** first (a dot each: green well, red
unwell, grey not reached or not paired, amber an agent waiting on a person),
then **Agents** (agents with no instrument on the hub computer), then
**Sessions**, **Browsers**, **Customise** and **Settings**.

## Agents

| To | Do this |
| --- | --- |
| Start an agent | **+** beside **Agents**. Pick an instrument, or leave **No instrument** and give a goal and a budget. |
| Open its chat | Click its row in the sidebar, or the chat icon on an instrument's row. |
| End one that runs | **…** on its row (or right click), then **End**. |
| Restart or carry on one that ended | **…** on its row, then **Resume…**. Or **Sessions**, open its row, then **Resume…**. It carries on in the same folder with the same goal; its chat history is kept. |
| Rename or pin | **…** on its row, then **Rename** or **Pin**. Names and pins are the Hub's own notes; the agent never sees them. |
| Give it a file | **+** in its message box. **Select File** names one of its own files in a message. |
| See its files | The **Files** tab on its page (look only; it can't be edited there). |
| Give a running agent a data folder | The **Files** tab on its page, then **Add folder** and pick one of the Hub's folders. It restarts with it once it is waiting on you; the chat carries on. Only folders listed in Settings can be given. If you need a folder you lack, ask for it in the chat with its full path: it then comes first in that menu. |

An agent with no instrument that has waited on a person for 2 hours ends by
itself, so it holds no place under the limit. A message on its page starts it
again; nothing else is needed.

After the Hub restarts, an agent with no instrument has ended ("the Hub was
restarted"): **Resume…** carries it on. An instrument's agent is taken back by
the new Hub on its own, unless the microscope computer changed the level,
stopped it, or gave the slot to another agent; then it ended, and its row says
why.

At most 5 agents with no instrument run at once; **Settings** changes that.

## An instrument

Picking an instrument shows **Now** (microscope, app, agent), **History** and
**About**. From **Now**, if the microscope computer allowed it: start or stop
the app, start, resume or end its agent. **Open the Agent page** shows the same
chat the microscope computer has. From the Hub a person may message the agent,
answer it, press **Stop agent**, and lower its level; raising it is limited by
**Remote control from a Hub**, set at the microscope computer. Approving a
request, a workflow, the microscope or the plan is done at the microscope
computer only.

## Sessions

**Sessions** lists every agent session, from the hub computer and from each
microscope computer, by day. **Running** / **Ended** and the instrument buttons
narrow it. Open a row for **Open** (its page) and **Resume…**. A session that
ran on a microscope computer resumes there.

## Setting up

- Add an instrument: **+** beside **Instruments**, with a name and where SSH
  reaches its computer (`user@host`). **Test** checks each step (SSH reaches
  it, the key is accepted, the gateway answers and its version, pairing) and
  says what to fix at the first one that fails.
- Pair: run `fibsem-gateway pair --hub` on the microscope computer and give the
  Hub the 4-digit code it shows.
- Sign in another browser: **Pair** in the Hub's window, or `agent-hub pair`
  (`agent-hub pair --admin` for one that may also change Settings). Paired
  browsers are listed, and unpaired, under **Browsers**.
- **Settings** (on the hub computer, or an admin browser): **Offer data folders and
  connectors** and **Offer code execution** switch those on in the start form.
  **Data folders**: **Add folder…** picks one, and **Allow Write** lets agents
  write there. **Allowed sites** are what code may reach when a start ticks
  **Allow Network Access**. Also the agent limit, connectors and keys.
  **Changes**, at its bottom, lists what was changed and by whom.
- **Start a simulator** gives the Hub an instrument with no microscope;
  **Stop the simulator** stops it.

## When something is wrong

- An instrument grey: not reached or not paired. **Test** on it says which.
- "Link down, trying again": the network to that computer dropped. The
  microscope carries on; after 2 minutes its gateway sets the level to Watch.
  The agent carries on when the link is back.
- An agent ended on its own: its row says why in red (budget spent, the
  gateway refused it). **Resume…** carries it on.
