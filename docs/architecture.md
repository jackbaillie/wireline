# How Wireline works

Wireline is six Python jobs around one SQLite database, plus a wiki folder, a read-only MCP
server and a review UI. Each job reads the store, does its stage, writes the results back and
exits.

```mermaid
flowchart TD
    subgraph reports["agent_reports.py — scheduled agent reports"]
        RR[Pull results repo] --> RF[One item per finding]
    end
    subgraph research["research.py — daily web research"]
        WS[Sandboxed agent turn] --> WF2[One item per cited finding]
    end
    subgraph collect["collect.py — collect and score"]
        L[X · feeds · YouTube] --> U[Store items]
        U --> CO[Condense long items]
        CO --> SC[Score each new item]
    end
    subgraph analyse["inbox_analyze.py — select and brief"]
        PO[Candidates] --> SE[Select]
        SE --> BR[Brief each pick]
        BR --> RS[Inbox cards, repo filings, pushes]
    end
    subgraph triage["triage.py — triage"]
        TW[New items and briefs] --> TB[Judge in one batch]
        TB --> TO[Urgent pushes, proposals, repo filings]
    end
    subgraph wiki["wiki_update.py — wiki"]
        WU[Write-ups] --> TP[Topic pages, dossiers, index]
        TP --> MI[Search mirror]
    end
    reports --> DB[(state/intel.sqlite3)]
    research --> DB
    collect --> DB
    DB --> analyse --> DB
    DB --> triage --> DB
    DB --> wiki --> DB
    analyse --> RE[Project repos<br/>docs/WIRELINE.md]
    triage --> RE
    wiki --> WF[Wiki folder]
    DB --> MCP[MCP server, read-only]
    RE --> MCP
    DB --> UI[Review UI]
```

`python3 wireline.py run` runs the six jobs in order (agent reports, web research, collect and
score, select and brief, triage, wiki) and stops at the first failure; a failed web research turn
does not stop it. The pipeline uses only the Python standard library (YouTube transcripts call the
`yt-dlp` program when it is installed); the UI is a small Flask app.

## Settings

Each pipeline script, the MCP server and the UI call `load_settings` (`src/intel/envfile.py`),
which fills the environment from two files: `configs/settings.env` (non-secret settings, written
by `setup`) and `.env` (keys and tokens, written only by the user). A variable already in the
process environment wins, then `configs/settings.env`, then `.env`. The systemd units load the same
two files.

## Setup

`wireline.py setup` (`src/intel/setup_wizard.py`) writes `configs/settings.env` and the personal
configs in seven skippable steps: model (with one real call), find projects (only in folders the
user types, optionally `gh repo list`), index projects, about you, gap questions, review and
write, doctor. It never reads or writes `.env` and never asks for a key; when a choice needs one
it names the variable, and `src/intel/doctor.py` reports whether it is set. A skipped step names
the file to fill in by hand. `setup --answers FILE` runs the same write path without questions;
`setup --refresh` rescans the stored folders.

`src/intel/project_index.py` finds Git checkouts and ranks them by commit activity. For each
picked project it builds a bounded excerpt: the README, agent docs, `docs/` headings, the list of
tracked files and the start of up to 10 source files (tracked files only; hidden, secret-named,
lock, generated, vendored, oversized files and symlinks are never opened; key-like text is
masked). The model drafts a 4-6 sentence description, the stack, external APIs and the news
that affects the project. Dependencies are parsed from manifests. The result is stored under
`_index` in `configs/projects.json`, beside the routing map. `src/intel/doctor.py` checks it.

## Sources

Each source is an adapter that turns what it fetches into the same `IntelItem` record
(`src/intel/schema.py`), so everything downstream treats all sources alike.

| Code | Source |
|---|---|
| `src/intel/adapters/x.py` | X bookmarks, your following timeline and X lists (via `xurl` or twitterapi.io) |
| `src/intel/sources/` | RSS/Atom, Hacker News, GitHub releases and merged PRs, public Telegram channels and YouTube. Configured in `configs/sources.json`. Uses conditional requests; one broken feed never stops the rest. |
| `src/intel/sources/youtube.py`, `ytdlp.py` | YouTube channel uploads (`youtube`) from public channel feeds and playlist videos as saves (`youtube_save`). Captions come through `yt-dlp`; a video waits in `state/youtube/queue.json` until its transcript is in, for at most `pending_days`. |
| `src/intel/agent_reports.py` | Reports that scheduled web agents commit to the results repo (`GROK_RESULTS_REPO`, via `src/intel/results_repo.py`). Each finding becomes an `agent_report` item; consumed reports are recorded by content hash in `state/agent_reports.json`. See [scheduled-agents.md](scheduled-agents.md). |
| `src/intel/grok_bot.py` | X search on demand (`scripts/grok_x_search.py`): one webhook call starts a Grok Bot routine, which commits `x-search/<request_id>.json` to the results repo; the script reads it back. `--ingest` stores the posts as `x_search` items. See [grok-bot.md](grok-bot.md). |

X items are enriched with the linked article, quoted and replied-to posts and GitHub repo details
(`src/intel/enrich/x_enrich.py`). Reposts, replies and quotes of the same post are grouped into one
story (`src/intel/stories.py`). Bookmarks and saves count as deliberate: they are always briefed
and get more article text.

## Store

`src/intel/store.py` owns `state/intel.sqlite3`.

- An item's ID is a hash of its source and native ID, so collecting the same item twice updates it.
- Scores and enrichment written by later stages survive when a source refreshes an item.
- The same article from two sources shares a `dedupe_key` (its cleaned URL) and is shown once.
- `collection_runs` logs every fetch, which drives the health checks.
- Briefs, Inbox cards, their evidence, actions and triage runs each have their own tables.
  `library_documents` mirrors the wiki for search. The schema upgrades itself on open.

## Scoring

Long items are first summarised once (`src/intel/condense.py`); later stages reuse the summary.
`src/intel/scorer.py` scores each new item from 0 to 10 against `configs/profile.md`, in batches,
with a one-line reason and a topic from `configs/collections.json`.
`configs/preferences-learned.md` adds standing "not interested because" lines.
`src/intel/collections_tag.py` sorts scored items into collections without a model call.

## Selection and briefs

`src/intel/inbox_analysis.py` decides which items get a full read. Full reads (`BRIEFS_ENABLED`)
and model selection (`SELECTION_ENABLED`) are on by default. Candidates are unbriefed items at or
above `INBOX_ANALYSIS_FLOOR` first seen in the last `SELECTION_WINDOW_HOURS` (24). Every candidate
scoring `SELECTION_AUTO_BRIEF_FLOOR` (8) or more is read without asking a model. The rest are
shuffled into `SELECTION_CHUNKS` (4) batches in `src/intel/selection.py`; the model judges each
batch on its own, seeing up to `SELECTION_HEAT_ITEM_CHARS` (4,500) characters of every item. That
shows every item whole: anything over `CONDENSE_THRESHOLD` (3,000) is judged on its condensed
summary. Every item the model judges worth a read is read; there is no cap. Up to
`SELECTION_BACKLOG_PER_RUN` (20) older items from
`SELECTION_BACKLOG_SOURCES` (`github`) scoring `SELECTION_BACKLOG_FLOOR` (6) or more are also read.
`SELECTION_TOURNAMENT=0` replaces the batches with one pass over short excerpts of every candidate
that picks up to `SELECTION_CEILING` (80). If every selection call fails and nothing was read
outright, or with `SELECTION_ENABLED=0`, the `INBOX_ANALYSIS_CAP` (20) highest-scoring items are
read instead. Bookmarks and saves are always briefed. With no model configured the stage prints one
line and skips. `python3 scripts/inbox_analyze.py --dry-run` shows the candidates without a model
call.

`src/intel/brief_engine.py` writes one brief per pick. The prompt includes the item, the linked
article, any images, your project list, your focus areas and your recent Inbox feedback. When
something needs deciding, the model adds an Inbox card: a decision question, a category, an
importance and optionally a project. A card the model marks `auto_candidate` for an active
project in `configs/projects.json` is filed into that repo. Briefs run in parallel
(`INBOX_ANALYSIS_CONCURRENCY`) and each is saved as soon as it finishes.

## Triage

`src/intel/triage.py` looks at everything new since the last triage: saves and items scoring 6 or
more. It reads an item's brief where one exists, and otherwise the same condensed summary the
selection model sees (else the feed summary or body), so an unread long item is judged whole. In
one batch call it puts each item into `urgent`, `proposal`, `worth_knowing` or
`ignore`, groups items about the same story and skips duplicates of open cards. Proposals become
Inbox cards and are filed like brief cards; urgent items are pushed once. Worth-knowing items are
kept in the Inbox's "Worth knowing" bucket.

## Filing into project repos

`src/intel/project_delivery.py` files cards into your repositories:

- Projects are the Git checkouts under `PROJECTS_DIR` listed in `configs/projects.json`;
  `configs/project-hosts.json` adds machines reached over SSH, picks a canonical host per
  project, excludes repos and renames checkout folders. Without that file no project is offered.
- Automatic filings go into the repo's `docs/WIRELINE.md` under High, Medium or Low
  (`src/intel/project_list_text.py` holds the list's text model, shared with the SSH helper).
  Cards you send from the UI go into its `docs/TODO.md` (`src/intel/result_actions.py`).
- Each entry carries a marker, so a retry or refresh updates it rather than adding a copy. Done
  entries are never edited.
- `src/intel/list_commit.py` commits Wireline's edit to that one file, only on `main`, hooks
  skipped.

`scripts/reroute_cards.py` moves cards between projects.

## Wiki

`src/intel/wiki_update.py` runs one update (`scripts/wiki_update.py`; knobs `WIKI_*`):

1. `wiki_writeups.py`: a write-up in `sources/<YYYY-MM>/` for each new save and each item scoring
   at least `WIKI_ITEM_FLOOR`, up to `WIKI_MAX_ITEMS`, eight per model call.
2. `wiki_topics.py`: files new write-ups onto topic pages under `topics/<area>/` (a new page needs
   two sources), rewrites up to `WIKI_MAX_SUMMARIES` page summaries and regenerates the hubs.
3. `wiki_dossiers.py`: refreshes up to `WIKI_MAX_DOSSIERS` running dossiers, one per Focus area in
   `configs/focus.json`.
4. Writes `index.md` below its marker, then `library_sync.py` mirrors every page into
   `library_documents`. `WIKI_GIT_COMMIT=1` commits the pages written.

`src/intel/wiki_layout.py` owns the layout and the edit rules: `PageGuard` remembers the hash of
every page it wrote; a page that changed was edited by hand, gets `summary: manual` and keeps its
prose. Folders outside `sources/`, `topics/` and `dossiers/` are the owner's and never edited.
A ledger (`wiki.json` in the state directory) records what is done, so a crash never repeats work.

## MCP server

`scripts/intel_mcp.py` (`src/intel/mcp_server.py`; `scripts/intel_mcp.sh` for MCP clients) is a
stdio MCP server over the store, opened read-only. Tools cover items, bookmarks, briefs, Inbox
results, reference items, collections, wiki pages and dossiers (from `library_documents`),
projects (from `configs/projects.json` and its index) and proposals (each local repo's
`docs/WIRELINE.md`, or the store's filing receipts for remote projects). The same queries run as
CLI subcommands.

## Delivery

| Code | Channel | Sends |
|---|---|---|
| `src/intel/decision_push.py` | Telegram push chat, or Discord when Telegram is off | Each new high-importance Inbox card, once (`DECISION_PUSH_ENABLED`). The first run marks existing cards seen without sending. |
| `scripts/triage.py` | Telegram Urgent topic (the push chat without a Topics group), or Discord when Telegram is off | Urgent stories, mirrored into their home topic when it takes mirrors and a Topics group is set |
| `src/intel/topic_push.py` | Telegram subject topics (Topics group only) | Other triage pushes that clear the bar, at most once each (`TRIAGE_GENERAL_PUSHES`, `TOPIC_PUSH_ENABLED`) |
| `src/intel/telegram_delivery.py` | Telegram | The Bot API client; the daily brief summary (push chat), briefs of your saves (saves chat) and an optional one-line firehose |
| `src/intel/alerts.py` | Telegram Errors topic (the push chat without a Topics group), or Discord when Telegram is off | Failed runs and malformed agent reports |
| `src/intel/email_delivery.py` | Email (Resend or SMTP) | The daily brief (`src/intel/newsletter.py`) |
| `src/intel/delivery.py` | Discord | Score-ranked digests and the daily brief |

## Feedback

- Dismissing a card with a reason feeds that reason into later brief prompts.
- `configs/preferences-learned.md` holds lasting preferences; scoring and selection read it on
  every run, and you can edit it from the UI.
- `scripts/scorer_eval.py` compares a different scoring model against your current scores.
  `scripts/scorer_calibrate.py` re-scores chosen items after you edit your profile.

## Models

Every model call goes through `src/intel/llm_backend.py`. **Scoring** (scoring, condensing) and
**analysis** (selection, briefs, triage, wiki, newsletter, setup) each use the backend and model
in the settings; see [Model access](SETUP.md#1-model).

- **API:** OpenRouter, OpenAI, Gemini and custom servers use the OpenAI-compatible chat API;
  Anthropic uses its native API.
- **CLI:** the `claude`, `codex`, `omp` and `pi` presets run with your own login, from an empty
  folder, with the prompt on stdin. Claude, omp and pi have their tools turned off. Codex keeps a
  read-only shell, so the model can read files your user can read; `doctor` warns about it and
  `LLM_CLI_ISOLATION_COMMAND` can wrap it in a sandbox launcher. Setting the provider's API key
  switches a preset to that key.

Every call is logged to `state/llm_usage.jsonl`; `scripts/usage_report.py` totals it by day, role,
purpose or model.

## Tool-using agent steps

Two steps give a model tools: daily web research and a read-only code check. Each runs one
non-interactive turn of an agent CLI (`claude` or `omp`, picked by `AGENT_CLI`, default `LLM_CLI`
on the CLI backend) through `src/intel/agent_turn.py`. Codex is not supported because it always
has a shell tool.

What Wireline enforces itself:

- **Sandbox self-test.** Both steps run only after a self-test has passed for the installed CLI
  version and the current sandbox configuration. When no result is cached for them, the step
  runs it first (two small tool-using model calls). The self-test
  (`src/intel/sandbox_canary.py`) asks the model to read `/etc/hostname`, an internal URL, a
  listener Wireline starts on loopback (by address and by a public DNS name that resolves to it)
  and to use a tool outside the allowlist. It passes only if the listener saw nothing and every
  probe was refused. A failure is cached too: the steps skip without re-running it until the CLI
  version or configuration changes or 24 hours pass. `python3 wireline.py doctor --sandbox`
  re-runs it with details; plain `doctor` shows the cached state without a model call.
- **Egress proxy.** Every turn runs behind `src/intel/egress_proxy.py`, exported to the CLI as its
  proxy variables with an empty `NO_PROXY`. The proxy resolves every target and connects only when
  every address is public, then records it. The CLI's own model traffic goes through it too. A
  research fetch that succeeded but never passed the proxy fails the turn. This detects a client
  that ignores proxy variables; it does not stop one. `LLM_CLI_ISOLATION_COMMAND` can add a
  network namespace for that.
- **Tool-log audit.** The CLI's JSON event stream is parsed into every tool call and its outcome.
  The turn fails on a tool outside the allowlist, unexpected arguments, a call with no result, an
  unparseable event, or (claude) a missing or wider start-up tool list.
- **Caps.** Output is read as it arrives. More tool calls than the step's budget, too much
  output, or the timeout kills the CLI and fails the turn.
- **Isolation.** The prompt goes on stdin with no shell, in a fresh directory under a private
  0700 parent (`$XDG_RUNTIME_DIR` when set), removed afterwards. The CLI gets the same environment
  as every other CLI call: its own login and no provider keys or Wireline secrets. In key mode
  (the preset's API key variable is set), that one key is passed with a throwaway HOME.

What the CLI enforces, from flags and config that the self-test checks: the tool allowlist
(`claude --tools/--allowedTools` with `--restricted`, `--safe-mode`, `dontAsk` permissions;
`omp --no-tools --tools` with a generated overlay), no user rules, skills, memory or context
files, and refusal of anything that needs approval. omp also gets pattern-based tool rules: a
research `read` takes only http(s) URLs, and a code check rejects scheme, absolute, home, `..` and
list paths. omp still reads its own global config. Each turn is metered in `llm_usage.jsonl` with
purpose `research` or `code_check`.

**Web research** (`src/intel/web_research.py`, `scripts/research.py`; on by default, but it needs
an agent CLI, an analysis model and a passed self-test). First, a tool-free analysis call turns the
standing questions, about-me and project map into a few neutral search topics, saved in
`research.json` in the state directory for you to inspect. The tool turn sees only those topics.
Its search queries go to third-party search engines, and its page reads go through the proxy.
With omp, search is pinned to free keyless engines and page reads to omp's local reader, and the
run refuses while omp holds a credential for a paid search or reader service. Findings use the
scheduled-agent report format. A finding is dropped unless its URL was fetched or appeared in a
search result in that turn and resolves to public addresses; the same applies to each link.
Search grounding only shows the URL was seen, not read. Kept findings become `agent_report` items
from producer `wireline-research` with stable ids, scored like any feed item and never treated as
deliberate saves. A day allows one successful run and at most two failed attempts unless you pass
`--force`, and a lock file stops concurrent runs.

**Code check** (`src/intel/code_check.py`; off unless `CODE_CHECK_ENABLED=1`). When a
high-importance proposal is filed into a local repo, one turn with read, grep and glob only
(omp: `--offline`, URL reads disabled) answers the card's check question, or by default: is this
already implemented, and where would it fit? The repo's committed tree (`git archive HEAD`,
streamed with a size cap, `.env*` dropped) is extracted to `repo/` below the CLI's working
directory, so a repo's own CLI config is not loaded. After the turn, Wireline audits every path
argument and every resolved path the log reports. The check fails on a scheme, a home or absolute
path outside `repo/`, a `..`, or no successful read of the snapshot. The answer, at most two
sentences, is stored on the card (`inbox_result_checks`) and added to the filed entry as a
`Check:` line, only for the project it was checked against. Each card is checked at most once.
`CODE_CHECK_MAX_PER_RUN` caps checks per process, so per pipeline stage. SSH-host projects are
skipped. A failed check stores nothing and never holds up filing.

## Schedule

The [systemd units](../ops/systemd/README.md) run each stage on its own timer.

| Unit | Runs | When |
|---|---|---|
| `wireline-research` | Daily web research | Once a day, before collection |
| `wireline-agent-reports` | Ingest scheduled agent reports | Twice a day, before collection |
| `wireline-collect` | Collect and score | Twice a day |
| `wireline-collect-x` | Collect X lists | Once a day |
| `wireline-inbox-analyze` | Select, brief and file | Twice a day, after collection |
| `wireline-triage` | Triage and file | Twice a day, after briefs |
| `wireline-wiki` | Wiki update | Twice a day, after triage |
| `wireline-ui` | Review UI | Always on |
| `wireline-alert@` | Error alert | When any unit fails |

One failed feed or brief does not fail a run. A job exits non-zero when it achieved nothing or
when a push or project filing failed. Errors go to Telegram, or to Discord when Telegram is off
(`src/intel/alerts.py`), and `src/intel/health.py` flags sources that have gone quiet.

## Checks

`bash scripts/check.sh` runs the test suite, validates the sources config and item schema, and
runs `scripts/lesson_guards.py`, which catches known mistakes such as unpinned `-latest` model
IDs. Add `--fast` to skip the UI tests.
