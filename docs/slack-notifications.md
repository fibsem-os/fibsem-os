# Slack notifications

An instrument can post to a Slack channel, so someone who isn't at the microscope
computer hears about it. Each microscope computer sends its own messages, as one bot,
while its App Server is running. Nothing is sent until you turn it on.

Two kinds of message reach the channel:

- **From the agent.** The agent posts only when it decides you need to know and you
  aren't there: it needs you, or it has finished. It does this with its
  `notify_operator` tool. Its other messages, questions and requests stay on the Agent
  page and are never posted.
- **Events you tick.** The instrument posts when one of these happens:

  | Event | Name |
  | -- | -- |
  | A run failed | `run_failed` |
  | A run stalled on decisions | `run_stalled` |
  | A run is waiting for an answer (after the minutes you set) | `run_waiting` |
  | A run finished | `run_finished` |
  | An action of the agent's failed | `agent_action_failed` |
  | The agent's session ended | `agent_session_ended` |
  | The agent has nearly used its budget | `agent_session_budget` |
  | The microscope stopped answering | `microscope_not_answering` |

  None is ticked at first. The last one is sent by the gateway, so it arrives even
  when the App Server is stuck; so is a session ending because the agent stopped and
  was restarted too often.

Each message starts with who sent it: `Agent: <instrument> · <playbook>` for the
agent, `fibsemOS: <instrument>` for an event. Slack can only receive messages: a
reply in Slack doesn't reach the agent or the instrument.

## Making the Slack app

Do this once for the lab, in Slack, as someone who may add apps to the workspace.

1. Create an app at [api.slack.com/apps](https://api.slack.com/apps), "From
   scratch", in your workspace.
2. Under **OAuth & Permissions**, add two bot token scopes: `chat:write` and
   `files:write`. These let the bot post and upload pictures in channels it was
   added to, and read nothing.
3. Install the app to the workspace, and copy the **Bot User OAuth Token**
   (`xoxb-...`).
4. In the channel the instrument should post to, add the app (`/invite @<app name>`,
   or the channel's **Integrations** tab).

## Setting it up on a microscope computer

Store the bot token on the microscope computer, in its key store:

```
fibsem-cli key set FIBSEM_SLACK_TOKEN
```

It asks for the token without showing it. Setting the `FIBSEM_SLACK_TOKEN`
environment variable works too. The token is never written to the settings file and
never shown again. Start fibsemOS again after storing it.

Then name the channel and choose what is sent, either on the web app's **Settings**
page (**This instrument: Slack**) or from the command line:

```
fibsem-cli notify setup "#microscope-alerts"
```

`setup` names the channel, sends a test message, and turns notifications on. On the
Settings page, **Send test** does the same check. The other commands:

| Command | Does |
| -- | -- |
| `fibsem-cli notify test` | Send a test message to the channel again. |
| `fibsem-cli notify status` | Say whether notifications are on, the channel, whether the token is set, whether the agent may notify, and which events are ticked. |
| `fibsem-cli notify off` | Turn notifications off. |

The agent's notifications and the events are chosen on the Settings page:

- **The agent may notify** is on by default. It shows only on a computer where the
  agent is available.
- **Tell me when** has one box per event. **A run is waiting for an answer** waits
  the minutes you set first, so someone at the computer can answer before anyone is
  told.
- **Include images** attaches a picture to a message when there is one. It is off by
  default: a picture posted to Slack leaves your network.
- **Open links at** is the address the message's button opens. Leave it empty to
  open this computer's web app; set it to your end of the SSH tunnel (see [Running
  the agent on another computer](ssh-tunnel.md)) for a link that works away from the
  microscope computer.

## The agent's limits

The agent's `notify_operator` messages are kept short and rare:

- at most 500 characters each;
- at most 6 an hour from one instrument;
- the same text isn't sent again within an hour.

A message that isn't sent is still shown on the Agent page, with the reason (for
example, notifications are off on this computer, or the hourly limit was reached).
The agent is told the reason too, and leaves a message on the Agent page instead.

## When the test fails

The test names Slack's own reason. The common ones:

| Slack says | Meaning | Fix |
| -- | -- | -- |
| `not_in_channel` | The bot isn't in the channel. | Add the app to the channel, then test again. |
| `channel_not_found` | No channel with that name or ID, or a private channel the bot wasn't added to. | Check the spelling, or use the channel's ID (from the channel's details). |
| `invalid_auth` or `not_authed` | The token is wrong or was revoked. | Store the token again with `fibsem-cli key set FIBSEM_SLACK_TOKEN`, then start fibsemOS again. |
| `missing_scope` | The app lacks `chat:write` or `files:write`. | Add the scope, reinstall the app, and store the new token. |

"No Slack token" means the token isn't stored on this computer, or fibsemOS was
started before it was.
