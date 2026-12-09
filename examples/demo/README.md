# Offline demo

One command runs Wireline's core loop on sample data, with no API key, network, `.env` or
login:

```sh
python3 wireline.py demo --out .wireline-demo
```

It needs Python 3.12+ and Git. It prints each step of the loop, the Telegram alerts it would send
and a summary per project, and writes into `--out`:

| Path | What it holds |
|---|---|
| `wireline-demo.sqlite3` | The item store: scored items, selection records, briefs, the triage run, alerts, Inbox cards, filing receipts, the wiki search mirror and the daily brief |
| `briefs.md` | Every briefed item with its score, why it was briefed, the reader's verdict, its triage bucket and its brief |
| `digest.md` | The scored digest, as the Discord digest builder renders it |
| `telegram.md` | The Telegram alerts triage sent to the stand-in sender, by topic |
| `projects/software-factory/`, `projects/detection-rules/`, `projects/vuln-research/` | Three sample Git repos. Wireline files proposals into each one's `docs/WIRELINE.md` and commits them |
| `projects.json`, `project-hosts.json` | The project map with its `_index` (description, stack, dependencies, external APIs) and the host config: no remote hosts, so every project is on this machine |
| `wiki/` | The wiki Wireline built: write-ups, topic pages, hubs and the index |
| `wiki.json` | The wiki's ledger: what has been written and filed |
| `mcp.json` | What the MCP server returned to the agent queries |
| `ui/` | With `--ui` only: the review UI's own database and any file you save on its Settings page |

Without `--out`, the command chooses a new temporary directory and prints its path. An explicit
`--out` must be a new or empty directory. The demo refuses symlinks and non-empty directories,
including its own previous runs, and never replaces existing output. To run it again, choose a
different path, for example `--out .wireline-demo-2`. Add `--verbose` to see the pipeline log.
Two runs produce byte-identical `briefs.md`, `digest.md` and `telegram.md`.

## See it in the review UI

```sh
python3 wireline.py demo --ui
```

This runs the demo, then serves its output in the review UI at `http://127.0.0.1:8301/` until
Ctrl-C stops it. `--port` picks another port; the default leaves 8300 to `wireline.py ui`.
`--out` works as above, and the output stays after the UI stops. The UI needs
[uv](https://docs.astral.sh/uv/), or `pip install flask waitress`.

The UI process alone gets the demo's paths: the store, wiki, project map and sample repos in
`--out`, and its own database and Settings files in `ui/` there. They take precedence over `.env`,
`configs/settings.env` and `ui/.env`, so the demo UI never opens your store, configs or projects.
It listens on 127.0.0.1 only. Every page has the demo's data: Home, Projects,
Library, Wiki, Inbox and Brief. System lists the Wireline jobs scheduled on this machine (the demo
schedules none) and when each sample source last delivered an item.

The other pages, on the demo data:

![Library: every stored item with its kind, source and brief](../../docs/images/library.png)

![Wiki: a topic page with its summary and dated timeline of sources](../../docs/images/wiki.png)

![Daily Brief: the edition built from the latest briefs](../../docs/images/brief.png)

Home and Inbox are shown in the [README](../../README.md#set-up-and-run).

## The sample projects

`projects/` holds the three repos the demo copies into `--out` and indexes the way
`wireline.py setup` does: manifests and dependencies are read from the files, and the stand-in
model drafts the description, stack, external APIs and the news that matters.

- **software-factory**: an agentic coding setup. Claude Code skills, prompts and agent rules, a
  GitHub Actions workflow that runs Claude Code on labelled pull requests, and a Laravel status
  dashboard on `php:8.3.36-fpm` behind `nginx:1.30.6` with HTTP/2.
- **detection-rules**: detection-as-code in a public repo. Sigma rules, tests against sample
  events, pySigma conversion to Elasticsearch queries, and a `pull_request_target` workflow that
  comments the converted queries on fork pull requests.
- **vuln-research**: a vulnerability research workspace. cargo-fuzz harnesses for C parser
  libraries, crash triage scripts, and notes on bug classes and disclosure.

The sample items are real public posts, releases, advisories and talks from 9 to 21 November
2026, summarised in our own words and linked; [SOURCES.md](SOURCES.md) lists each one and how it
was checked. The three projects are made up. Every model answer is canned.

## What it shows

`items.json` holds 20 items: X list posts and bookmarks (Lauren Tan, Matt Pocock, Simon Willison,
Thorsten Ball, Harrison Green), two saved YouTube videos (Lauren Tan's AI Engineer talk and Matt
Pocock's skills walkthrough), security write-ups and releases (Wiz on nginx, PHP 8.3.37, Elastic
Security Labs, Project Zero), a pySigma release, Hacker News posts, a scheduled agent report and
two off-topic stories. `about-me.md` describes the reader who runs the three projects and what
deserves an interruption. On this data:

1. **Collect and score.** All 20 items are stored and scored against `about-me.md`, from 0 (the
   off-topic stories) to 10.
2. **Brief.** The 10 feed items scored 8 or more are read with no model call; the 4 below 8 go to
   the selection model in one batch, which picks 2 of them; the 4 saves are always briefed, so 16
   briefs are written. Each carries the reader's verdict: a proposal for one project, or worth
   knowing.
3. **Triage.** One triage pass buckets the 16 items: 2 urgent, 11 proposal, 3 worth knowing. It
   writes 9 proposals (2 high, 7 medium) and 2 urgent alerts:
   - software-factory: Wiz's AI-found HTTP/2 remote code execution flaws in nginx 1.9.5 to 1.31.8
     → an urgent alert and a high proposal to move the dashboard to nginx 1.30.7 and PHP 8.3.37;
     plus medium proposals to ban code comments with a ratcheting lint rule (Lauren Tan's talk,
     her /no-comments post, Matt Pocock's reading of it), add a verify skill and commit gate (the
     Claude Code team's verification post), and try mattpocock/skills on one feature.
   - detection-rules: GitHub blocks `pull_request_target` in public repos from 2 December → an
     urgent alert and a high proposal to move the comment workflow off it; plus medium proposals
     for Sigma rules from Elastic's agent-framework PyPI analysis and for tests on pySigma's new
     `sigma.matching`.
   - vuln-research: medium proposals to run STITCH, an LLM-driven C library fuzzer, on the TLV
     target, and to use the hypothesis-debugging skill for crash root causes.
4. **Alert.** The two urgent alerts go to the stand-in Telegram sender, which prints them and
   writes them to `telegram.md`. Nothing is sent.
5. **File into your repos.** Each proposal lands under `### High` or `### Medium` in its
   project's `docs/WIRELINE.md`, one commit per entry.
6. **Build the wiki.** The saves and the items scored 8 or more get a write-up in
   `wiki/sources/`, filed into the topic pages `topics/security/security-reading-notes.md` and
   `topics/ai/ai-reading-notes.md`. Hubs and `index.md` are regenerated, and every page is
   mirrored into the store for search.
7. **Ask over MCP.** The demo calls the MCP server's `search_items` ("nginx"), `list_projects`,
   `list_proposals` and `search_wiki` ("comments") tools, as a coding agent would.
8. **Write the daily brief.** The 12 briefed feed items become one daily brief, as with
   `NEWSLETTER_ENABLED=1`: the newest under "New in the past 24 hours", the rest under "Still
   relevant". Saves stay out of it by default. It is stored for the UI's Brief page and sent
   nowhere.

## Real code and stand-ins

Real code: `project_index` (local facts, the index prompt and record), `ItemStore` (SQLite store
and migrations), `ProfileScorer` (batch scoring prompts, response parsing, topic tags),
`inbox_analysis.analyse_store` (candidate pool, selection prompt and parser, brief prompts and
reader verdicts), `triage.run_triage` (the triage prompt and parser, urgent alerts, proposals,
Inbox cards and automatic filing into each project's `docs/WIRELINE.md`),
`wiki_update.run_update` (write-ups, topic filing, summaries, hubs, index and the search mirror),
the MCP server's `call_tool`, `delivery.build_digest`, and `newsletter.run_newsletter` and
`finalize_newsletter` (the daily brief's selection from stored briefs, its prompt, shape check and
storage).

Stand-ins, all in `scripts/demo.py`:

- **Model.** No model is called. The scorer's client applies the keyword rules under
  "Demo scoring rules" in `about-me.md`: an item starts at 1, adds each matching phrase's weight
  once and is clamped to 0-10; its topic is the first matching topic rule. The selection
  stand-in picks the items listed under `selection` in `answers.json`, matched by title. The
  index, brief and triage stand-ins answer from `answers.json`: each project's drafted
  description, each item's project, and the triage reply (buckets, proposals and urgent alerts).
  The brief is the item's summary and score reason.
  The wiki stand-ins reuse each item's summary as its write-up, file sources into one topic page
  per area (when two or more share it) and write each summary as a linked list of its sources.
  The daily brief stand-in writes one numbered story per item from its summary and source link,
  placed by its publish time relative to the demo's fixed date, 21 November 2026, 08:00 UTC.
  Every stand-in returns output in the exact format the real parsers check.
- **Telegram.** Triage's topic sender is replaced by a recorder; Discord, email and article
  fetching are no-ops.
- **Projects.** The only projects are the sample repos inside `--out`, on this machine. The demo
  never reads your `configs/` and never connects over SSH.

The demo pins the knobs it relies on (`SOURCE_DECISIONS_ENABLED=0`, so triage makes the
decisions; the default selection, `SELECTION_TOURNAMENT=1` with `SELECTION_AUTO_BRIEF_FLOOR=8`;
`SELECTION_WINDOW_HOURS=24`; and others), keeps its state, wiki and projects inside `--out`, and
never loads `.env`.

## Using a real model

For live sources and real model output, run `python3 wireline.py setup`,
`python3 wireline.py doctor` and `python3 wireline.py run` from the checkout. See
[model access](../../README.md#model-access) for CLI subscriptions, API keys and the separate
scoring and analysis roles.
