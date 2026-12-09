# Setting up Wireline

`python3 wireline.py setup` asks you a few questions and writes the files described here. This
guide is the same setup done by hand: each step says which file to write and how to check it. A
coding agent can follow the same steps: tell it "Read docs/SETUP.md and walk me through setting
up Wireline".

Only the model, `configs/about-me.md` and the final check are required. Everything else is
optional.

## What `setup` does

`setup` has seven steps. Type `s` to skip any of them; it then tells you which file to fill in
yourself.

1. **Model.** Pick Claude, Codex, omp, pi or an API key. Setup makes one real call to check it.
2. **Find your projects.** Setup looks only in the folders you type. It lists the Git checkouts
   there, most recently active first, plus your GitHub repos if `gh` is logged in.
3. **Index your projects.** For each project you pick, setup shows what it will send, sends a
   short excerpt including a quick look at the code to your model, and shows you the description
   it drafts. See [step 3](#3-index-each-project-configsprojectsjson).
4. **About you.** Your role, interests, what is noise, what should interrupt you, extra feeds and
   delivery.
5. **Gap questions.** The model asks about anything your answers left unclear.
6. **Review and write.** You see every file before it is written. Existing values are replaced
   only after you say yes.
7. **Doctor.** Offers to run the checks.

`setup --refresh` rescans the folders you gave and shows new, changed and inactive projects.
`setup --answers FILE`, or flags such as `--model-access`, `--project PATH=PURPOSE` and
`--skip STEP`, runs without questions (see [Unattended setup](#unattended-setup)).

## Where settings live

- `configs/settings.env` holds settings that are not secret: model choice, chat IDs, email
  addresses, folders. `setup` writes it.
- `.env` holds keys and tokens. Only you write it. Wireline reads it and never writes it, and
  `setup` never opens it. When you choose something that needs a key, setup names the variable
  for you to add.
- Both files use one `KEY=value` per line. Comments go on their own line, starting with `#`.
  Every setting and its default is listed in [`.env.example`](../.env.example).
- When a variable is set in more than one place, your shell wins, then `configs/settings.env`,
  then `.env`.
- `python3 wireline.py doctor` tells you whether each needed key is set, without showing it.
- All these files are gitignored.

Work from the checkout folder:

```sh
cd wireline
mkdir -p configs
```

## 1. Model

Wireline uses a model for two jobs. **Scoring** reads every item and rates it 0–10.
**Analysis** picks what to read closely, writes briefs, triages and keeps the wiki. Both use the
model you choose here unless you set a separate scoring model.

| Choice | In `configs/settings.env` | Login or key |
|---|---|---|
| Claude subscription | `LLM_BACKEND=cli`, `LLM_CLI=claude` | Run `claude` once and log in. |
| ChatGPT/Codex subscription | `LLM_BACKEND=cli`, `LLM_CLI=codex` | Run `codex login`. |
| omp | `LLM_BACKEND=cli`, `LLM_CLI=omp` | Run `omp` and log in with `/login`. |
| pi | `LLM_BACKEND=cli`, `LLM_CLI=pi` | Run `pi` and log in with `/login`. |
| API key | `LLM_BACKEND=api`, `LLM_PROVIDER=<provider>`, `LLM_MODEL=<model id>` | The provider's key in `.env` (table below). |

The CLI must be on `PATH` for the user who runs Wireline. With a CLI, `LLM_MODEL` is optional:
empty uses the CLI's default model. With an API, `LLM_MODEL` is required and must be an exact
model ID, never a moving alias such as `-latest`.

Claude, omp and pi run with every tool turned off. Codex always keeps a read-only shell, so a
model misled by a hostile item could read any file your user can read. `doctor` warns when you
choose it, and `LLM_CLI_ISOLATION_COMMAND=<sandbox launcher>` can wrap it in a sandbox.

| `LLM_PROVIDER` | Key in `.env` |
|---|---|
| `openrouter` | `OPENROUTER_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `gemini` | `GEMINI_API_KEY` |
| `custom` (any OpenAI-compatible server) | `LLM_API_KEY`, only if the server needs one. Also set `LLM_API_BASE=<base URL>`. |

`LLM_API_KEY` works for any provider instead of the provider's own variable.

### Recommended setup

Scoring reads every item, so give it a cheap API model, for example DeepSeek or Claude Haiku.
Run the reading and writing steps on a stronger model through a CLI on your subscription:

```sh
LLM_BACKEND=cli
LLM_CLI=claude
SCORING_BACKEND=api
LLM_PROVIDER=openrouter
SCORING_MODEL=<scoring model id; pin the exact id>
```

Then add `OPENROUTER_API_KEY=...` to `.env`. What each part costs at a measured volume is in
[Models and costs](models-and-costs.md).

Other examples. A Claude subscription for everything:

```sh
LLM_BACKEND=cli
LLM_CLI=claude
LLM_MODEL=
```

OpenRouter for everything (add `OPENROUTER_API_KEY=...` to `.env`):

```sh
LLM_BACKEND=api
LLM_PROVIDER=openrouter
LLM_MODEL=<model id; pin the exact id>
```

Check it with one tiny model call:

```sh
python3 wireline.py doctor --ping
```

Full reads are on by default. Every item scoring 8 or more is read; the model judges the rest of
the day's items in a few batches and reads the ones it finds worth it. `BRIEFS_ENABLED=0` turns
full reads off.

Daily web research is also on by default, but it needs the `claude` or `omp` CLI. With
`LLM_CLI=claude` or `omp` it uses that; otherwise set `AGENT_CLI=claude` (or `omp`), or leave it
and the step skips with one line. `python3 wireline.py research --dry-run` shows what it would
use. Before first use of a CLI version, Wireline runs a sandbox self-test (two small tool-using
calls) and continues only if it passes; `python3 wireline.py doctor --sandbox` re-runs it.

To see what the model calls cost you:

```sh
python3 scripts/usage_report.py --by role
python3 scripts/usage_report.py --by day --days 30
```

## 2. Find your projects

Wireline files proposals into your own Git repositories. Decide which folder holds them, for
example `~/code`. To list the checkouts there, most recently active first:

```sh
for d in ~/code/*/; do [ -d "$d/.git" ] && echo "$(git -C "$d" log -1 --format=%cs 2>/dev/null) $d"; done | sort -r
```

The projects Wireline files into must all sit directly in one folder. Put that folder in
`configs/settings.env`:

```sh
PROJECTS_DIR=/home/<user>/code
```

Without `PROJECTS_DIR`, Wireline uses the folder that holds the Wireline checkout.

## 3. Index each project: `configs/projects.json`

To Wireline, a project is one Git checkout in `PROJECTS_DIR` that you want news about. Each
project has a short description. The models read that description to decide whether a piece of
news matters to the project, so it should say what the project is, what it is built with, what
it depends on and calls, and which upstream news would affect it. A vague description gets
vague proposals.

The minimum file maps each checkout folder name to its description:

```json
{
  "kiln-book": "A booking and membership web app for small pottery studios: students book wheel time and classes, and owners schedule kiln firings and take payments. It is a Django 5 monolith with htmx and PostgreSQL, with Celery workers on Redis for reminders. It runs as Docker containers on Fly.io, deployed by GitHub Actions. Payments go through Stripe and email through Postmark. Django and Celery security releases, Stripe API version changes and Fly.io platform changes would force a change."
}
```

- The key is the checkout's folder name inside `PROJECTS_DIR`.
- The value is the description, as one paragraph.
- Only projects listed here receive proposals.
- Start with your 5-10 most important projects. You can add more later.

To have the model draft the descriptions, run `python3 wireline.py setup`. For each project you
pick, it first prints what it will send, then sends your model:

- the README (up to 6,000 characters) and `AGENTS.md`/`CLAUDE.md` (up to 3,000 each);
- the headings of the Markdown files in `docs/`;
- the list of files tracked by Git;
- the first 3,000 characters of up to 10 source files, entry points first, then the largest;
- the dependency names from the root manifests.

That is typically 5-10k tokens per project, never more than about 12k. It reads only files
tracked by Git. It never opens hidden files or folders, `.env` files, key or certificate files,
files with secret-sounding names, lock or generated files, vendored folders, files over 256 KB
or symlinks. Anything in the text that looks like a key is masked before it is sent. The model
drafts one paragraph of 4-6 sentences, and you keep, edit or skip it before it is saved.

These keys are optional and normally written by setup:

- `_dormant`: projects to keep but never file into, as name → description. They still show in
  the UI.
- `_scan_roots`: the folders `setup --refresh` scans for new, changed and inactive projects.
- `_index`: what setup learned about each project: its path, GitHub repo, stack, dependencies,
  the APIs it calls, the news that affects it and recent commit activity. The UI and the MCP
  server show it.

[`configs/projects.example.json`](../configs/projects.example.json) shows every key.

### Where your checkouts live: `configs/project-hosts.json`

Most people never edit this file. Setup writes the version for projects on this machine only:

```json
{"hosts": {}, "canonical_hosts": {}, "excluded_repos": [], "directories": {}}
```

No project receives proposals until this file exists. Its keys:

- `hosts`: other machines whose checkouts Wireline files into over SSH. Each one has an
  `ssh_target` and the `root` folder holding its checkouts, for example
  `{"server": {"ssh_target": "server", "root": "/opt/projects"}}`. The remote needs `python3`.
- `canonical_hosts`: which host to file into when a project is checked out on several.
- `excluded_repos`: checkouts never to file into.
- `directories`: a project whose checkout folder has a different name from the project.

See [`configs/project-hosts.example.json`](../configs/project-hosts.example.json).

## 4. About you: `configs/about-me.md` and `configs/profile.md`

`configs/about-me.md` says who is reading and what deserves an interruption. Triage will not run
without it:

```markdown
# About me

## Who I am
<one or two sentences: your role and what you work on>

## What I am working on
- <project or focus area>

## What should interrupt me (urgent)
- <for example: a security issue in a library I use>

## What can wait for the daily read
- <for example: conference talks>

## What I do not want
- <for example: celebrity tech gossip>
```

`configs/profile.md` says which topics you care about. The scorer rates every item against it.
Copy [`configs/profile.example.md`](../configs/profile.example.md) and keep its headings in the
same order: topics you care about most, topics you like when the piece is substantive, topics
that matter only now and then, and topics to push down.

## 5. Sources: `configs/sources.json`

Start from the starter file:

```sh
cp configs/sources.example.json configs/sources.json
```

It covers AI and agents, software engineering, developer-platform changelogs and releases of
agent and developer tools. Add what else you follow.

| Source | Setting | Notes |
|---|---|---|
| RSS/Atom | `rss.feeds` | `{"name": "...", "url": "https://..."}`. For security research, merge the entries from `configs/sources.security.example.json`. A private feed's token goes in `.env` under a name starting with `FEED_` and in the URL as `${FEED_NAME}`; no other variable is ever put into a feed URL. |
| Hacker News | `hackernews` | `min_score` (starter value 150), `max_items` (30) |
| GitHub | `github.repos` | `{"repo": "owner/name", "releases": true}`; add `"merged_pulls": true` for merged PRs. A `GITHUB_TOKEN` in `.env` raises the rate limit. |
| YouTube | `youtube.channels`, `youtube.playlists` | See [YouTube](youtube.md). |
| Telegram channels | `telegram.channels` | Public channel handles; set `telegram.enabled` to `true`. |
| X | `configs/settings.env` | Below. |
| Scheduled agents | `GROK_RESULTS_REPO`, `GROK_RESULTS_BRANCH` in `configs/settings.env` | Optional. See [Grok bot](grok-bot.md) and [scheduled agents](scheduled-agents.md). `GROK_WEBHOOK_URL` and `GROK_WEBHOOK_KEY` go in `.env`. |
| Web research | `RESEARCH_ENABLED` (on by default) | Needs the `claude` or `omp` CLI. Only these two can be started with every tool switched off except web search and page reading, which Wireline checks with a self-test before use. |

Topics come from `configs/collections.json`.

X needs a login, set in `configs/settings.env`:

- Bookmarks and the following timeline: install [xurl](https://github.com/xdevplatform/xurl) and
  log in (`xurl auth oauth2`). Wireline reads the login from `~/.xurl` (`XURL_CREDS_PATH` points
  elsewhere).
- Lists: `X_LIST_IDS=<id>[:label[:weight]],...`. Lists are read through xurl, or through
  twitterapi.io when `TWITTERAPI_IO_KEY` is in `.env`.
- `X_FOLLOWING_ENABLED=0` turns the following timeline off.
- Without an xurl login or `TWITTERAPI_IO_KEY`, `run` skips X.

## 6. Delivery

Everything shows in the review UI. Pushing updates is optional.

Alerts are urgent stories, new high-importance decisions about a project, and errors. They go to
Telegram when it is on (`TELEGRAM_ENABLED=1` and a bot token); otherwise to the Discord webhook
in `DIGEST_WEBHOOK_URL`. With neither, nothing is sent and nothing fails. When Telegram is on,
Discord gets no alerts. `doctor` says where alerts go.

| Channel | `configs/settings.env` | `.env` |
|---|---|---|
| Telegram | `TELEGRAM_ENABLED=1`, `TELEGRAM_CHAT_ID_PUSH=<chat id>`, `TELEGRAM_CHAT_ID_SAVES=<chat id>` | `TELEGRAM_BOT_TOKEN` (from @BotFather) |
| Email via Resend | `EMAIL_ENABLED=1`, `NEWSLETTER_ENABLED=1`, `EMAIL_PROVIDER=resend`, `EMAIL_TO=<address>`, optional `EMAIL_FROM` | `RESEND_API_KEY` |
| Email via SMTP | `EMAIL_ENABLED=1`, `NEWSLETTER_ENABLED=1`, `EMAIL_PROVIDER=smtp`, `EMAIL_TO`, `SMTP_HOST`, `SMTP_PORT=587`, `SMTP_USER`, optional `EMAIL_FROM` | `SMTP_PASSWORD` |
| Discord | nothing | `DIGEST_WEBHOOK_URL` (the channel's webhook URL). It gets the daily brief and score-ranked digests, and the alerts when Telegram is off. Posts cannot ping anyone. |

Subject-topic pushes and the briefs of your saves go to Telegram only.

### Telegram

Wireline sends to up to three places:

- **Push chat** (`TELEGRAM_CHAT_ID_PUSH`): one chat with your bot, either a direct chat or a
  group. This alone is a working setup.
- **Saves chat** (`TELEGRAM_CHAT_ID_SAVES`): where the brief of each thing you save goes. Setup
  sets it to the push chat.
- **Topics group** (`TELEGRAM_FORUM_CHAT_ID`, optional): a Telegram group with Topics turned on.
  Each topic is its own thread inside the group. `TELEGRAM_TOPIC_<NAME>` holds a topic's ID:
  `TELEGRAM_TOPIC_URGENT`, `TELEGRAM_TOPIC_ERRORS`, and one per subject
  (`TELEGRAM_TOPIC_TECHNOLOGY`, `TELEGRAM_TOPIC_SECURITY`). The group's General topic needs no ID.

| Message | Push chat only | With a Topics group | Setting |
|---|---|---|---|
| Urgent stories (what `configs/about-me.md` says should interrupt you) | Push chat | Urgent topic, plus a copy in the Technology or General topic | |
| Each new high-importance decision about a project, once, with the question, why now and a link | Push chat | Push chat | `DECISION_PUSH_ENABLED=0` mutes it |
| The brief of each save | Saves chat | Saves chat | `TELEGRAM_CHAT_ID_SAVES` |
| The daily brief | Push chat | Push chat | `NEWSLETTER_ENABLED=1` |
| Error alerts: failed runs and broken agent reports | Push chat | Errors topic | |
| Other stories that clear triage's bar | Not sent | Their subject topic | `TRIAGE_GENERAL_PUSHES=1`, `TOPIC_PUSH_ENABLED=1` |

To find the IDs, message the bot (in a group, mention it in each topic), then run
`PYTHONPATH=src python3 -m intel.telegram_delivery` with `TELEGRAM_BOT_TOKEN` exported in your
shell. It prints each chat ID and, for a message inside a topic, the topic ID.

## 7. Check

```sh
python3 wireline.py doctor
```

Doctor checks every config file, the model (no call unless `--ping`), sources, projects and
delivery. It lists each key your settings need as `set` or `missing`. Fix every `fail` line;
each one says what to do.

## 8. First run

```sh
python3 wireline.py run --hours 24
python3 wireline.py ui        # http://127.0.0.1:8300
```

`run` ingests scheduled agent reports, runs the day's web research, collects and scores (over
`--hours`, default 24), picks and briefs (`--no-brief` skips this), triages and files into
projects, then updates the wiki. It stops at the first failing stage; a failed web research turn
does not stop it. A stage with nothing to do, such as one that needs a model you have not set
yet, skips with one line. To try the loop without a model or keys, run `python3 wireline.py demo`.

## 9. Schedule it

With cron, twice a day:

```cron
0 7,19 * * * cd /home/<user>/wireline && python3 wireline.py run --hours 12 >> state/run.log 2>&1
```

Or install the systemd user units, which run each stage on its own timer: see
[`ops/systemd/README.md`](../ops/systemd/README.md). The units load `configs/settings.env` and
`.env` themselves.

## Unattended setup

`setup` can take every answer from a JSON file instead of asking. It never accepts keys or tokens
there.

```sh
python3 wireline.py setup --answers answers.json
```

```json
{
  "model": {"access": "claude", "model": "", "scoring": {"model": ""}},
  "projects": [{"path": "/home/<user>/code/kiln-book", "purpose": "A booking app for pottery studios: Django, PostgreSQL, Celery, Fly.io, Stripe and Postmark. Useful news: Django and Celery security releases, Stripe API version changes."}],
  "scan_roots": ["/home/<user>/code"],
  "about": {"who": "...", "working_on": ["..."], "interrupt": ["..."],
            "can_wait": ["..."], "avoid": ["..."]},
  "interests": {"context": "...", "high": ["..."], "strong": ["..."], "low": ["..."], "noise": ["..."]},
  "sources": {"rss": ["https://example.org/feed.xml"]},
  "delivery": {"telegram": {"chat_id": "-100123"},
               "email": {"to": "me@example.org", "provider": "resend"},
               "discord": true},
  "skip": []
}
```

For an API model use `{"access": "api", "provider": "openrouter", "model": "<exact model id>"}`.
`skip` may list `model`, `projects`, `index`, `about` and `gaps`. A project without `purpose` is
described by your model. Existing values are kept unless you add `--force`. Setup ends by listing
the keys to put in `.env`.

## Wiki settings

The wiki is a folder of plain markdown in `wiki/` in the state directory, unless `WIKI_DIR` is
set.

| Path | What Wireline keeps there |
|---|---|
| `sources/<YYYY-MM>/` | One write-up per save or high-scoring item, written once |
| `topics/<area>/` | Topic pages (a summary and a dated timeline of sources) and one `hub-<area>` page per area. Areas are the topics in `configs/collections.json` plus `general`. |
| `dossiers/` | One running dossier per Focus area (`configs/focus.json`; see `configs/focus.example.json`) |
| `index.md` | Everything, listed. Notes above its marker line are yours; Wireline regenerates the part below it. |

Any other folder is yours: Wireline indexes it for search and never edits it. When you edit a
topic page or dossier by hand, Wireline marks it `summary: manual` and stops rewriting its prose;
it still adds new timeline and evidence lines. Set `summary: auto` to hand the page back.

| Setting | Default | Does |
|---|---|---|
| `WIKI_ENABLED` | `1` | `0` turns the wiki stage off |
| `WIKI_DIR` | `wiki/` in `INTEL_STATE_DIR` | Where the wiki lives |
| `WIKI_MAX_ITEMS` | `20` | Write-ups per run |
| `WIKI_ITEM_FLOOR` | `8` | Lowest score that gets a write-up (saves always do) |
| `WIKI_MAX_SUMMARIES` | `6` | Topic summaries rewritten per run |
| `WIKI_MAX_DOSSIERS` | `3` | Dossiers updated per run |
| `WIKI_DOSSIER_SOURCES` | `8` | New sources read per dossier update |
| `WIKI_GIT_COMMIT` | `0` | `1` commits the pages each run wrote, when `WIKI_DIR` is the top folder of a Git repo. It never pushes. |

`python3 scripts/wiki_update.py --dry-run` shows what the next update would do without a model
call.

## Files Wireline writes

| Path | What it holds |
|---|---|
| `configs/settings.env` | Settings that are not secret: model, delivery chats and addresses, folders |
| `configs/profile.md` | What you care about, in plain English. Scoring reads it. |
| `configs/about-me.md` | Your role and what should interrupt you. Triage reads it. |
| `configs/sources.json` | Your feeds and YouTube channels and playlists |
| `configs/projects.json` | Your projects and their descriptions |
| `configs/project-hosts.json` | Where your project checkouts live |
| `state/intel.sqlite3` | Every item, score, brief, Inbox card, filing receipt and the wiki search mirror |
| `state/wiki/`, `state/wiki.json` | The wiki and its ledger |
| `state/youtube/` | YouTube transcripts and the queue of videos waiting for one |
| `state/agent_reports.json` | Agent reports already ingested |
| `state/research.json` | The day's web research run and its search topics |
| `state/llm_usage.jsonl` | Every model call, for `scripts/usage_report.py` |
| `<repo>/docs/WIRELINE.md` | Automatic filings in each project |
| `<repo>/docs/TODO.md` | Cards you send to a project from the UI |

`state/` is the state directory: `INTEL_STATE_DIR` moves it, and `INTEL_DB` moves the store alone.
`.env` is yours: Wireline only reads it.
