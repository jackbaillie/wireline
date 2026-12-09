# systemd user units (example)

These example systemd **user** units assume the checkout lives at `~/wireline`
(`%h/wireline`) and `/usr/bin/python3` is Python 3.12 or newer. Adjust `WorkingDirectory=`,
`ExecStart=` and `PATH` in the units for your installation. The processes load the checkout's
`configs/settings.env` and `.env` themselves; don't add `EnvironmentFile=`. The calendar times
below are UTC.

Each unit runs one stage of `python3 wireline.py run`, on its own timer:

| Unit | When | Does |
|---|---|---|
| `wireline-research.timer` | 06:30 UTC | Daily web research: one agent turn with web search and page reads behind Wireline's egress proxy; cited findings become items for the collector to score. Runs the sandbox self-test first on a new CLI version. Skips without `AGENT_CLI` (claude or omp), an analysis model or a passed self-test, and once today's run succeeded or failed twice |
| `wireline-agent-reports.timer` | 06:45 / 18:45 UTC | Pull the results repo and ingest scheduled web-agent findings ([guide](../../docs/scheduled-agents.md)); does nothing without `GROK_RESULTS_REPO` |
| `wireline-collect.timer` | 07:00 / 19:00 UTC | Built-in sources and X → store → condense and score → push digests and check source health |
| `wireline-collect-x.timer` | 12:00 UTC | Extra X-list poll with the same downstream processing |
| `wireline-inbox-analyze.timer` | 08:45 / 20:00 UTC | Selection, briefs, Inbox results, automatic filing into project repos and the newsletter (off with `BRIEFS_ENABLED=0`) |
| `wireline-triage.timer` | 09:30 / 21:15 UTC | Judge new evidence as a batch, admit proposals, file them and push urgent findings |
| `wireline-wiki.timer` | 10:00 / 22:00 UTC | Wiki update: write-ups, topic pages, dossiers, the index and the search mirror the MCP server reads |
| `wireline-ui.service` | always on | Review UI on 127.0.0.1:8300 (`CENTRE_PORT`) |

Complete `python3 wireline.py setup` and `python3 wireline.py doctor` before enabling the timers.
For a CLI-backed scoring or analysis role, put the selected CLI on the units' `PATH`. For
subscription access, run the units as the user who logged in to the CLI, with the same `HOME`
and CLI configuration directory. The collect unit calls the collect script directly: add `--no-x`
to its `ExecStart=` if you don't use X, and enable the extra X-list timer only with X lists configured.

The runner and UI services use `OnFailure=wireline-alert@%n.service`. This relays a failed unit's
status and recent error lines to Telegram (the Errors topic, `TELEGRAM_TOPIC_ERRORS`, or the push
chat without a Topics group), or to the Discord webhook when Telegram is off.

Install or refresh the pipeline timers:

```sh
systemctl --user link ~/wireline/ops/systemd/*.service ~/wireline/ops/systemd/*.timer
systemctl --user daemon-reload
systemctl --user enable --now wireline-collect.timer wireline-inbox-analyze.timer \
  wireline-triage.timer wireline-wiki.timer wireline-research.timer wireline-agent-reports.timer
```

For a persistent UI, first install its environment with `uv sync --project ~/wireline/ui`, then
run `systemctl --user enable --now wireline-ui.service`. The service uses `ui/.venv/bin/python`.
See the [UI guide](../../ui/README.md) for bind settings.

Enable `wireline-collect-x.timer` the same way when you use X lists. To keep user units running
while you are logged out, enable lingering once: `loginctl enable-linger "$USER"`. List what is
scheduled with `systemctl --user list-timers`. If you use another scheduler, run
`python3 wireline.py run --hours 24` from the checkout instead of enabling these timers.

The UI's Ops page reads these user units only — `CENTRE_OPS_UNITS`, `wireline-ui.service` and any
`CENTRE_EXTRA_UNITS` — through `systemctl --user` and `journalctl --user`, and its Run-now
button calls `systemctl --user start`. No root or sudo rule is needed; other units on the host
are not shown.
