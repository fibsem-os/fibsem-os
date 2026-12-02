"""The routes for the agent and its operator, in one place: the App Server's
(handed to it) and the Agent Server's (`host`).

- `session`: the agent's report of its session.
- `plan`, `transcript` and `files`: its plan.md and transcript, and where
  they are kept.
- `requests`: what it asks the operator to approve at Assist.
- `operator`: the operator's routes for the agent (message, level, stop,
  approve), behind the operator token.
- `setup`: the Connect an agent text.
- `customisation` and `library`: what the agent runs with: tools, skills,
  subagents and playbooks.
- `record`: the evidence it keeps and its calls cite.
- `unchecked`: a decision that asks for a second look, made with none.

`part.agent_part` is all of it as the App Server takes it
(`fibsem.server.agent_part`): handed to ``build_server`` when it starts,
never imported by it; `routes.mount_agent_routes` mounts the routes. The
level gate and the blocklist stay in `fibsem.server.auth`: every route goes
through them, not only these.
"""
