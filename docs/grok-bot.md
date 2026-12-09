# Search X through Grok Bot

If you have a Grok subscription with Grok Bot, your coding agents can search X through it: no X API
key and no per-call API bill. Wireline sends one request to a Grok Bot routine, the routine
searches X and commits the result to a private GitHub repo, and Wireline reads it back.

```
scripts/grok_x_search.py ──webhook──▶ Grok Bot routine ──git push──▶ results repo
          ▲                                                              │
          └───────────────── reads x-search/<request_id>.json ◀──────────┘
```

The same results repo also carries reports from scheduled agents; see
[scheduled-agents.md](scheduled-agents.md).

## Setup

### 1. Create the results repo

1. On GitHub, create a **private** repo, for example `<you>/agent-results`, with a README so it has
   a `main` branch.
2. Clone it next to Wireline: `git clone git@github.com:<you>/agent-results.git ~/agent-results`.
   Wireline only reads this clone: it runs `git fetch` and reads the committed files on
   `origin/main`, so it needs read access only and never changes the branch you have checked out.

### 2. Give the routine write access

The routine pushes over HTTPS with a token, so make one that can touch nothing else:

1. GitHub → Settings → Developer settings → Fine-grained personal access tokens → Generate new.
2. Repository access: **Only select repositories** → your results repo.
3. Permissions: **Contents: Read and write**. Nothing else.
4. Pick an expiry you will remember. When the token expires, results stop arriving.
5. Store the token in Grok Bot where the routine can use it (connect GitHub to the routine, or save
   it as the routine's secret). Never paste it into the routine's instructions.

### 3. Create the routine

1. In Grok Bot, create a routine with a **webhook trigger**. Grok shows a webhook URL and a key.
2. Open [examples/grok/x-search-routine.md](../examples/grok/x-search-routine.md), replace
   `<owner>/<results-repo>` with your repo, and paste it as the routine's instructions. You can
   instead commit it to the results repo as `routines/x-search.md` and make the instructions
   "Read `routines/x-search.md` in `<owner>/<results-repo>` on branch `main` and follow it"; then
   later edits are a commit away.

### 4. Tell Wireline

Add to `configs/settings.env`:

```bash
GROK_RESULTS_REPO=~/agent-results
# Only if the routine commits to a branch other than main:
# GROK_RESULTS_BRANCH=main
```

Add the two secrets to `.env` yourself, the routine's webhook URL and its key:

```bash
GROK_WEBHOOK_URL=https://...
GROK_WEBHOOK_KEY=...
```

### 5. Try it

```bash
python3 scripts/grok_x_search.py "finding bugs with AI agents" --since-hours 48 --max-posts 10
```

Progress goes to stderr; the result goes to stdout as JSON: `summary`, `posts` (each with `url`,
`author_handle`, `posted_at`, `excerpt`) and `notes`. A run usually takes a few minutes. Posts
without a real `x.com/<handle>/status/<id>` link are dropped and counted in `notes`.

## Use it from a coding agent

Tell your agent, for example in its rules file:

> To search X, run `python3 <wireline>/scripts/grok_x_search.py "<query>"` (optional
> `--since-hours N`, `--max-posts N`). It takes a few minutes and prints JSON. Each run spends
> Grok allowance: search once with a good query, never in a loop. If it times out, read the
> result later with `--wait-only <request_id>` instead of searching again.

Options:

| Option | What it does |
| --- | --- |
| `--since-hours N` | only posts from the last N hours |
| `--max-posts N` | at most N posts |
| `--wait S` | seconds to wait for the result (default 900) |
| `--wait-only REQUEST_ID` | send nothing; read the result of an earlier request |
| `--ingest` | also store the posts in Wireline, so they are scored on the next run and reach your library |

## Cost and limits

- Each call starts one routine run, which counts against your Grok Bot usage allowance. Check your
  plan's limits.
- The script sends the request exactly once and never retries it, even on a timeout: the run may
  still finish, and a second request would be a second run. Use `--wait-only` to pick it up.
- Before sending, it checks that the results repo is configured, so a run is never spent on a
  result it cannot read.
- The webhook key is sent only in the request's `Authorization` header and never printed.
- The routine is read-only on X: it never posts, likes, follows or sends messages.

## Troubleshooting

- `webhook refused: HTTP 401`: the key in `GROK_WEBHOOK_KEY` does not match the routine.
- `no result ... after 900s`: check the routine's run log in Grok Bot. A failed push usually means
  the GitHub token expired or lacks Contents write access to the results repo.
- `the run may have started anyway`: the request reached Grok but no clear answer came back. Run
  the printed `--wait-only <request_id>` command before searching again.
- `GROK_RESULTS_REPO=... is not a git checkout`: point it at your local clone, not the GitHub URL.
