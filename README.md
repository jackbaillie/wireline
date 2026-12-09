<h1 align="center"><img src="docs/images/logo.svg" alt="Wireline" width="360"></h1>

<p align="center"><a href="https://github.com/jackbaillie/wireline/actions/workflows/check.yml"><img src="https://github.com/jackbaillie/wireline/actions/workflows/check.yml/badge.svg" alt="check"></a></p>

Follow X and the web without reading all of it. Wireline collects your X bookmarks, lists and
timeline, YouTube saves and feeds, scores everything against what you care about, and acts on
the few things that matter: an **urgent find pings you on Telegram or Discord**, and a finding
that needs a decision about one of your projects is **filed as a proposal into that repo's
`docs/WIRELINE.md`**, where your coding agents see it.

1. **Collect.** X lists, bookmarks and timeline (with threads and linked articles), RSS, Hacker
   News, GitHub releases, YouTube, public Telegram channels, scheduled agent reports and
   Wireline's own daily web research.
2. **Score and brief.** Every item is stored in SQLite and scored 0–10 against your profile. A
   model picks which ones get a full read and a brief.
3. **Alert.** Urgent stories and new high-importance decisions go to Telegram or Discord.
4. **File into your repos.** Proposals land in the project's `docs/WIRELINE.md`, ranked High,
   Medium or Low.
5. **Keep a wiki.** Saves and high scorers get a write-up in a folder of plain markdown.
6. **Answer your agents.** A read-only MCP server lets any MCP client search all of it.

```mermaid
flowchart LR
    X[X bookmarks · lists<br/>following · threads] --> DB[(SQLite database<br/>scores · tags · briefs)]
    F[RSS · Hacker News · GitHub · YouTube<br/>Telegram · agent reports · web research] --> DB
    DB --> T[Telegram or Discord<br/>urgent alerts · decisions]
    DB --> R[Your repos<br/>docs/WIRELINE.md]
    DB --> W[Wiki<br/>markdown folder]
    DB --> M[MCP server]
    W --> M
    R --> M
    M --> A[Your coding agents]
```

## Example use cases

- **One library for what you save.** Bookmark on X or add to a YouTube playlist; each save is
  briefed, written up in the wiki and searchable later.
- **Ask your agent what you have seen.** "What have we saved this month about finding bugs with
  AI?" Your agent calls `search_items` over MCP and gets the posts, scores, links and wiki pages.
- **Search X live (needs Grok Bot).** "Search X for what people say about the best coding-agent
  harnesses." Your agent runs `scripts/grok_x_search.py` and gets the posts back as JSON.
- **Hear about breaking changes in your stack.** A release drops an API one of your projects
  calls; Wireline files a High proposal into that repo and sends you one alert.
- **Research while you sleep.** A scheduled agent scouts for tools that fit your projects; the
  next `run` scores its findings like any other item.

## What you need

| | |
|---|---|
| **Required** | Python 3.12+ and Git |
| **Required** | One model: the Claude, Codex, omp or pi CLI logged in to your subscription, **or** an API key for OpenRouter, OpenAI, Anthropic, Gemini or any OpenAI-compatible server |
| **Expected** | X access: [`xurl`](https://github.com/xdevplatform/xurl) logged in and/or a [twitterapi.io](https://twitterapi.io) key |
| For the review UI | [uv](https://docs.astral.sh/uv/) |
| Optional | A Telegram bot or a Discord webhook (alerts), email (Resend or SMTP), [yt-dlp](https://github.com/yt-dlp/yt-dlp), Grok Bot, the `claude` or `omp` CLI (web research), `gh` |

RSS, Hacker News, GitHub, YouTube channel feeds and public Telegram channels need no accounts.

## Set up and run

```sh
git clone https://github.com/jackbaillie/wireline.git
cd wireline

python3 wireline.py demo       # offline tour on sample data, no model or keys needed
python3 wireline.py demo --ui  # the same, then browse it in the review UI on 127.0.0.1:8301
python3 wireline.py setup      # guided setup; every step can be skipped
python3 wireline.py doctor     # check config and model access
python3 wireline.py run        # collect, score, brief, triage, file, update the wiki
python3 wireline.py ui         # review at http://127.0.0.1:8300
```

**The demo is separate from your data.** It runs the whole loop on real public posts and
releases (summarised and linked), three made-up sample projects and a stand-in model with canned
answers. It writes only to a new temporary folder and never touches your settings or store.
`python3 wireline.py ui` shows your own Wireline, which stays empty until your first `run`. See
[examples/demo](examples/demo/README.md).

> [!NOTE]
> **Wireline needs to know your projects to make proposals.** For each project you pick, setup
> sends your model a short excerpt (the README, agent instructions, doc headings, the list of
> tracked files, the start of a few source files and dependency names) and saves the description
> it writes in `configs/projects.json`. It never opens `.env`, key files or hidden files, and
> masks anything that looks like a key. Rather not? Skip that step (`--skip index`) and write the
> descriptions yourself ([how](docs/SETUP.md#3-index-each-project-configsprojectsjson)).

![Home: newest proposals, recent saves, items to review and the daily brief](docs/images/home.png)

Each proposal opens as an Inbox card:

![Inbox: a card with what it is, the proposal, what the repo already has and the filing receipt](docs/images/inbox.png)

**`setup`** asks for your model, your projects and what you care about, shows every file before
writing it, and ends with `doctor`. Type `s` to skip any step. Keys stay in `.env`, which only
you write; setup names each variable you need and never asks for its value. Prefer to do it by
hand or with your own agent? Follow [docs/SETUP.md](docs/SETUP.md), the full walk-through.

**`run`** runs every stage once (`--hours`, default 24) and stops at the first failed stage.
Schedule it with cron or the [systemd units](ops/systemd/README.md). **`ui`** serves the review
UI on 127.0.0.1:8300.

### Sources

X, RSS, Hacker News, GitHub, YouTube, public Telegram channels, scheduled agents and web
research. Each one's settings are in [docs/SETUP.md](docs/SETUP.md#5-sources-configssourcesjson).

## Telegram, Discord and email

Delivery is optional: everything shows in the review UI. Alerts (urgent stories, new
high-importance decisions and errors) go to Telegram when it is on, otherwise to the Discord
webhook in `DIGEST_WEBHOOK_URL`. The simplest Telegram setup is one chat with your bot: set its
chat ID (`setup` asks for it) and alerts and the briefs of your saves arrive there. It works
best with one Telegram group with Topics turned on, where Wireline posts urgent items, each
subject and errors into their own topics. The daily brief can also go by email or to Discord.
Every message and setting: [docs/SETUP.md](docs/SETUP.md#6-delivery).

## Filing into your repos

Projects are the Git checkouts listed in `configs/projects.json`, each with a paragraph on what
it is for and which news matters to it. To keep the volume down, start with your 5-10 most
important projects. A finding that needs a decision about one becomes an entry in that repo's
`docs/WIRELINE.md`:

```markdown
### High

- [ ] **Title** — what was found and the decision it needs
  Evidence: https://...
```

A later update to the same finding rewrites its entry; done entries are never changed. Wireline
commits only that file, only on `main`, and never pushes. Projects on other machines are reached
over SSH ([`configs/project-hosts.example.json`](configs/project-hosts.example.json)).

## The wiki

A folder of plain markdown (an Obsidian vault works as is) in `state/wiki/`, or `WIKI_DIR`:
one write-up per save or high scorer, topic pages, running dossiers and an index. Folders you add
are yours; Wireline indexes them for search and never edits them. Hand-edited pages are marked
`summary: manual` and keep your prose. Settings: [docs/SETUP.md](docs/SETUP.md#wiki-settings).

## Connecting your agents over MCP

`scripts/intel_mcp.sh` starts a read-only MCP server over stdio; any MCP client can run it. For
Claude Code:

```sh
claude mcp add wireline -- /path/to/wireline/scripts/intel_mcp.sh
```

| Tool | Returns |
|---|---|
| `search_items`, `get_item`, `get_item_text` | Stored items, their scores, text and linked articles |
| `search_bookmarks`, `list_recent_bookmarks` | Your X bookmarks |
| `list_briefs`, `list_inbox_results`, `list_reference_items` | Briefs, proposals and decisions, kept items |
| `list_collections`, `list_collection_items` | Topic shelves and their items |
| `search_wiki`, `get_wiki_page`, `list_wiki_pages`, `list_dossiers`, `get_dossier` | The wiki |
| `list_projects`, `list_proposals` | Your projects and what was filed into each |

The same queries work from a shell: `python3 scripts/intel_mcp.py search-wiki "coding agents"`.

## X search through Grok Bot

With a Grok subscription that includes Grok Bot, your agents can search X without an X API key:
`scripts/grok_x_search.py "<query>"` returns posts as JSON in a few minutes. Setup:
[docs/grok-bot.md](docs/grok-bot.md).

## Scheduled tasks for web agents

Web agents that run on a schedule can commit a daily report to a results repo; `run` turns each
finding into an item and scores it. Format: [docs/scheduled-agents.md](docs/scheduled-agents.md);
a template is in [examples/grok](examples/grok/).

## Web research

Once a day Wireline turns your profile and projects into a few search topics and one agent turn
reads public pages on them. It is on by default and needs the `claude` or `omp` CLI; without one
it skips. `python3 wireline.py research --dry-run` shows what it would use.

## Code check

Optional (`CODE_CHECK_ENABLED=1`): before a High proposal is filed, a read-only agent turn checks
whether the repo already does it and adds a `Check:` line. `python3 wireline.py doctor --sandbox`
runs its self-test.

## YouTube

Channels come in through their public feeds; every video in a playlist you name counts as a
save. With yt-dlp, briefs work from the transcript. See [docs/youtube.md](docs/youtube.md).

## Shared memory

Point `WIKI_DIR` at a notes folder your agents already read, such as a private Git repo
(`WIKI_GIT_COMMIT=1` commits each run's pages), and connect every local agent to the MCP server,
so they all see the same history.

## Files Wireline writes

Your settings go in `configs/`, everything Wireline collects in `state/`, and proposals in each
project's `docs/WIRELINE.md`. Full list: [docs/SETUP.md](docs/SETUP.md#files-wireline-writes).

## Model access

**Scoring** reads every item; **analysis** picks, briefs, triages and keeps the wiki. The
recommended setup is a cheap API model for scoring, such as DeepSeek or Claude Haiku, and a
stronger model through a CLI on your subscription for the rest
([how](docs/SETUP.md#recommended-setup)). Every option: [docs/SETUP.md](docs/SETUP.md#1-model);
measured costs: [docs/models-and-costs.md](docs/models-and-costs.md). See what you spent with
`python3 scripts/usage_report.py --by role`.

[How Wireline works](docs/architecture.md) covers each stage and its code. Tests:
`bash scripts/check.sh`.

## Security

Wireline treats everything it collects, and every model reply derived from it, as untrusted.
Model output only becomes text in fixed places: one checklist entry per proposal, wiki pages,
escaped chat messages and UI pages. The review UI listens on 127.0.0.1 and the MCP server is
read-only. Details: [docs/security.md](docs/security.md).

## Licence

MIT. See [LICENSE](LICENSE).
