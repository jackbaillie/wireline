# Wireline UI

A small Flask app for browsing what the Wireline pipeline in the parent directory has stored:

- **Home** (`/`): the newest proposals filed into your project repos, recent urgent alerts and
  saves, the Inbox queue and today's brief. `/dashboard` redirects here.
- **Projects** (`/projects`): each project from `configs/projects.json` with its indexed facts,
  its open and done proposals from `docs/WIRELINE.md`, and the routing map.
- **Library** (`/library`): items, briefs, saves, kept references and collections, with search.
  `/reference` redirects to its kept shelf.
- **Wiki** (`/wiki`): topic pages, dossiers and source notes from the wiki folder, rendered and
  linked.
- **Inbox** (`/inbox`): results to act on (send to a project, keep as reference, dismiss), the
  worth-knowing list (`/inbox/worth-knowing`) and a read-only archive.
- **Daily Brief** (`/today`): the daily brief, its past editions and the items behind it.
- **System** (`/ops`): Wireline's own systemd user units, their timers, state and recent errors,
  with a Run-now button per stage.
- **Settings** (`/config`): the editable config files and the prompts Wireline sends the models.

The UI reads the pipeline's SQLite store, its wiki folder and project lists, and calls its `intel`
package directly; it does not ingest or score anything itself. Coding agents read the same data
over MCP.

## Run

From the checkout root, with [uv](https://docs.astral.sh/uv/) installed:

```sh
python3 wireline.py ui
```

Or run `uv run python -m centre.serve` from `ui/`. For a persistent systemd user service, see
the [unit guide](../ops/systemd/README.md).

Settings load the same way as the pipeline's. Highest first: the process environment, then
`ui/.env` if present, then the checkout's `configs/settings.env`, then the checkout's `.env`. See
the UI section of [`.env.example`](../.env.example).
The app listens on `127.0.0.1:8300` (`CENTRE_PORT`); `CENTRE_BIND_EXTRA` adds one more specific
address (wildcards such as `0.0.0.0` are refused). The UI has no authentication: anyone who can
reach that address can use it. Requests must name a loopback address or that extra address in
`Host`, and every form post carries a per-session token and must come from the UI's own origin.
Set `CENTRE_SECRET` to keep form tokens valid across restarts.

Pipeline paths default to the checkout containing `ui/`; set `WIRELINE_ROOT` or the individual
path overrides to point elsewhere. Project discovery uses `PROJECTS_ROOT` if set, then
`PROJECTS_DIR`, then the pipeline checkout's parent. The UI's own `CENTRE_DB` must be a
file-backed SQLite database; it does not support `:memory:`. The Wiki page reads `WIKI_DIR`, else
`wiki/` in the state directory (`INTEL_STATE_DIR`), the same folder the pipeline writes.

## Test

```sh
cd ui
uv run pytest -q
```

Tests build their own temporary config and never touch a real store.
