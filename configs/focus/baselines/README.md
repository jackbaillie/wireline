# Focus setup baselines

One Markdown file per Focus area key (`<key>.md`, gitignored, like `configs/focus.json`). A
baseline describes what you currently run for that area, so new material can be judged against
it. The review UI lists these files read-only on the Config page. Keep each to roughly
600–1,200 words, prefer concrete names over adjectives, and leave out secrets, tokens, private
hostnames and account identifiers.

Template:

```markdown
# <Area title> — current setup
Last reviewed: YYYY-MM-DD

## What I'm trying to achieve
## What I run today
Tools, models, repositories and workflows, with concrete names.
## What works well
## Known problems and friction
## Constraints
Cost, policies, and things I deliberately won't do.
## Already tried, adopted or rejected
## Open questions where new evidence would help
Map these to the area's standing questions in configs/focus.json.
```

Example (`configs/focus/baselines/agentic-coding.md`):

```markdown
# Agentic coding setups — current setup
Last reviewed: 2026-01-15

## What I'm trying to achieve
Ship small features in two side projects (`kiln-book`, `tracklint`) with one coding agent per task.
## What I run today
One terminal agent per repository, a shared test command per repo, reviews before every merge.
## Known problems and friction
Agents lose context on long tasks; test suites are slow on `kiln-book`.
```
