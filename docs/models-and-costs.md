# Models and costs

What a Wireline deployment uses and what it costs to run. The figures are measured on one
deployment that takes in about 650 new items a day from feeds, X lists and saves, and reads about
200 of them in full. Your numbers scale with how much you collect and how much you let it read.

## Models

| Stage | Model tier | Model in the measured deployment | How it is called |
|---|---|---|---|
| Scoring, condensing long items | Small, cheap | `anthropic/claude-haiku-5.5` | API, batches of 8 items |
| Selection, full reads, triage, wiki, daily brief | Mid-size | Claude Sonnet 5.5, medium reasoning | Local agent CLI on a subscription, or API |
| Web research, code check | Mid-size with tools | Claude Sonnet 5.5 | Local agent CLI |

Any model with a pinned ID works for either tier. `LLM_BACKEND` and `LLM_MODEL` set the main
model; `SCORING_BACKEND` and `SCORING_MODEL` set a separate one for scoring. See
[setup step 1](SETUP.md#recommended-setup) for the recommended split.

## Monthly volume and cost

| Stage | Calls / month | Tokens in / out | Cost on an API | Cost on a subscription |
|---|---:|---:|---:|---|
| Scoring | 2,500 | 23.0M / 2.7M | $3.70 | n/a (API) |
| Condensing | 130 | 0.2M / 0.1M | $0.10 | n/a (API) |
| Selection and full reads | 6,400 | 30M / 3.7M | $97 | included |
| Triage | 75 | 5.4M / 0.7M | $17 | included |
| Wiki | 1,100 | 21M / 1.6M | $59 | included |
| Daily brief | 35 | 4.0M / 0.1M | $9 | included |

API costs for the mid-size tier are the measured token volumes at Claude Sonnet 5.5 list price
($2 per million input tokens, $10 per million output tokens). Scoring and condensing are the
amounts billed.

## Per item

| | Cost |
|---|---:|
| Score one item | $0.0002 |
| Read one item in full (API) | $0.015 |

## Where the money goes

- Scoring everything is cheap: under $4 a month for about 19,500 items.
- Full reads, triage and the wiki are the real cost. On an API they come to about $180 a month at
  this volume; on a subscription they are covered by the flat fee, within its usage limits.
- The dials are the lowest score considered for a full read (`INBOX_ANALYSIS_FLOOR`), the score
  at which an item is always read (`SELECTION_AUTO_BRIEF_FLOOR`) and which sources you collect.
- `python3 scripts/usage_report.py --by role` shows your own totals from the usage log.
