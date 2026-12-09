# Scheduled agents

Web agents that run on a schedule (Grok Bot routines, scheduled tasks in other assistants) can do
research for you every day and hand their findings to Wireline. Each run commits one Markdown report
to your results repo; Wireline reads it, turns every finding into an item, and scores it against
your profile like anything else it collects. The good ones reach your Inbox, briefs and wiki.

Any agent works if it can run on a schedule and commit a file to a GitHub repo.

## Setup

1. Set up the results repo and its fine-grained token, and put `GROK_RESULTS_REPO` in
   `configs/settings.env`, as in [grok-bot.md](grok-bot.md) steps 1, 2 and 4. The webhook secrets
   in `.env` are only needed for X search.
2. Commit `context/about-me.md` to the results repo: who you are, your projects and their open
   problems, your tools, and the subjects you track. Your `configs/profile.md` is a good start.
   The agents read it to judge what fits you. Keep the repo private.
3. Create a scheduled task from
   [examples/grok/scout-routine.md](../examples/grok/scout-routine.md) (daily scouting for tools,
   methods and ideas that fit your projects), fill in its placeholders, and paste it as the task's
   instructions.
4. Run the task once by hand and check that its file appears in the repo.

`python3 wireline.py run` ingests new reports at the start of each run. To ingest by hand:

```bash
python3 scripts/agent_reports.py --dry-run   # parse and list findings; writes nothing
python3 scripts/agent_reports.py             # fetch the repo and store new findings
```

## The report contract

One file per run, at `reports/<YYYY-MM-DD>/<producer>-<topic>.md`:

- `<YYYY-MM-DD>` is today's UTC date. `<producer>` is a short lowercase name for the agent
  (`grok`, `gpt`, `claude`). `<topic>` names the task (`scout`, `security`); lowercase
  letters, digits and dashes.
- Create-only: a rerun on the same day writes `<producer>-<topic>-2.md`, then `-3`. Never edit or
  delete an existing file.
- The file starts with frontmatter. All five fields are required; `date` must match the folder,
  `producer` and `topic` must match the file name, and the window is the UTC time range searched:

  ```markdown
  ---
  producer: grok
  topic: scout
  date: 2026-12-03
  window_start: 2026-12-02T07:00Z
  window_end: 2026-12-03T07:00Z
  ---
  ```

- Then the readable report, in any Markdown you like.
- The **last** thing in the file is one fenced `json` block, `{"findings": [...]}`. Each finding:

  | Field | Meaning |
  | --- | --- |
  | `title` | short name of the thing |
  | `url` | the main source: the post or page it came from |
  | `author` | who posted it, such as `@handle` |
  | `posted_at` | when it was posted, ISO-8601 UTC |
  | `links` | other primary sources: repo, paper, docs, demo |
  | `project` | which of your projects it fits, `setup`, or `none` |
  | `what` | what it is, in plain words |
  | `why` | why it fits you |
  | `evidence` | what was verified and what is only claimed |
  | `trial` | the smallest useful thing to try |

  Every field is optional, but a finding needs a `title` or some text. A quiet day still writes a
  report ending in `{"findings": []}`.

## How ingestion works

- Wireline fetches the results repo and reads the reports committed on `origin/main` (or
  `GROK_RESULTS_BRANCH`) from the last three UTC dates (`--days N` to change it). The branch you
  have checked out in the clone and its files are never touched.
- Each finding becomes one item in your store, credited to its producer. Its main link is `url`,
  else the first of `links`, else the report itself. Wireline also fetches up to two of the
  finding's non-X links so the deep reader sees the primary sources (`--no-fetch` to skip).
- Findings are scored against your profile like every other item. A report does not skip that
  check.
- Each report is ingested once. Wireline records it by content hash in `state/agent_reports.json`;
  if an agent changes a report, only its new findings are added, and items already stored are
  never rewritten.
- A malformed report (bad file name, missing frontmatter, no final JSON block) is not ingested.
  Wireline sends one error alert (to Telegram or Discord, when set up) and retries on
  every run, so a fixed file or a `-2` rerun is picked up. Malformed fields inside a finding (a
  bad link or date) never drop the finding.
- With `GROK_RESULTS_REPO` unset, this step does nothing.

## Schedule tips

- Schedule tasks to finish before your Wireline run, so their reports land in the same day's
  results. If a task runs at 07:30, a run at 09:00 picks it up.
- Stagger several tasks a few minutes apart; they all push to the same repo.
- Ask each task to read its own earlier reports first, so it does not repeat itself. The templates
  already do.
- Fewer strong findings beat many weak ones. The templates set no minimum on purpose.
- Watch the first few runs. If a task stops writing files, its GitHub token has most likely
  expired.
