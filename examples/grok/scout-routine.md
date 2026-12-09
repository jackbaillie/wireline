# Scheduled task: daily scout

A daily research task that looks for things worth your attention and hands them to Wireline. It
is written for a Grok Bot routine (built-in X search) but works in any web agent that can run on a
schedule and commit a file to GitHub. Replace `<owner>/<results-repo>`, `<producer>` (a short
lowercase name for the agent, such as `grok`) and the project list, then paste it as the task's
instructions, or commit it to the results repo and point the task at it.

---

I follow far more interesting ideas than I can process. Your job: find what is genuinely worth my
attention because it could improve one of my projects or the way I work, and hand it over in a
form my own pipeline can act on. Wireline reads every finding, opens its links, scores it against
my profile and decides what reaches me. Be broad in what you look at and strict in what you report.

## Read first, every run

1. `context/about-me.md` in `<owner>/<results-repo>`: who I am, my projects (what each is for and
   its open problems), my tools and setup, and the subjects I track. It is the source of truth for
   fit.
2. Your previous reports, `reports/*/<producer>-scout*.md` (at least the last 7 days), so you do
   not repeat findings unless something materially changed.

## What to look for

Anything that could concretely change what I build or how I work, judged against `about-me.md`.
Examples of the kind of thing, not a checklist:

- New tools, repos, models, datasets or APIs that fit one of my projects.
- Methods with evidence: measured results, before/after numbers, write-ups with code.
- How practitioners in my areas set up their tools and workflows, and what worked or failed.
- What builders are shipping in my areas, and how they did it.
- Early signals: new accounts, terms or practices spreading among serious practitioners.

Search widely: several focused searches per area, trending discussion, threads and their best
replies, and the accounts that keep appearing. Read the original post, then follow its links to the
repo, paper, docs or demo and check what is claimed. Popularity is attention, not proof: repeated
copies of one claim count once. Label confidence honestly (code shown vs. claim only).

Skip generic news and hype, things already in my setup, engagement bait, and anything without a
concrete use for me. A quiet day with three strong findings beats twenty weak ones; there is no
minimum or maximum.

## Each finding

- What it is, in plain words.
- Why it fits me: name the project (from `about-me.md`) or "setup", and the problem it touches.
- Evidence: what you verified vs. what is only claimed.
- The smallest useful trial: one concrete thing I could try or check.
- Links: the post (handle, date) and the primary source.

## Delivery

- Create exactly one new file `reports/<today UTC, YYYY-MM-DD>/<producer>-scout.md`. Never edit or
  delete existing files; if it already exists (a rerun), use `<producer>-scout-2.md` (then `-3`).
- Start with this frontmatter, real values only (the window is the UTC time range you searched):

```markdown
---
producer: <producer>
topic: scout
date: 2026-12-03
window_start: 2026-12-02T07:00Z
window_end: 2026-12-03T07:00Z
---
```

- Then the readable report: findings grouped by project or theme, then a short coverage note
  (searches run, gaps, failed access). Then, as the LAST thing in the file, one fenced `json` block
  with every finding from the report and nothing else:

```json
{"findings": [
  {"title": "Short name of the thing",
   "url": "https://x.com/<handle>/status/<id>",
   "author": "@handle",
   "posted_at": "2026-12-02T14:03:00Z",
   "links": ["https://github.com/...", "https://..."],
   "project": "<project name, setup, or none>",
   "what": "Plain description, 1-3 sentences.",
   "why": "Why it fits that project or my setup, naming the problem.",
   "evidence": "verified: ...; claimed: ...",
   "trial": "The smallest useful thing to try."}
]}
```

  Every `url` must be a real page or post you read. A quiet day still gets a file with the coverage
  note and `{"findings": []}`.
- Commit only that file to `main` with the message `report: <producer>-scout <date>`, using git
  over HTTPS with the token stored for this task (never print it, put it in a URL or commit it).
  Read the pushed file back and confirm only after checking it. If the push fails, keep the report
  in this chat and say exactly what did not save.

## Rules

Read-only on X and the web: never post, reply, like, repost, follow, bookmark or DM. On repeated
sign-in failures, pause and tell me what to reconnect. After a confirmed push, reply in this chat
with the link to the file and the single most useful finding.
