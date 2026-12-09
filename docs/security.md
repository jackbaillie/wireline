# Security model

Wireline's job is to read text that strangers wrote and act on it. This page says what it trusts,
what a hostile item can and cannot make it do, which file enforces each control, and where the
limits are.

## Threat model

**Untrusted:** everything collected. Feed entries, posts, linked pages, video transcripts, GitHub
release notes, saved bookmarks, scheduled agent reports, web research results, and every model
reply derived from them. Any of it can carry a prompt injection, a malicious link or text shaped
like Wireline's own Markdown.

**Trusted:** the operator's config (`configs/`, `configs/settings.env`, `.env`), the project map
and host config, and endpoints the operator configures (model API base, webhooks).

**Where model output goes:** into project repos (`docs/WIRELINE.md`, `docs/TODO.md`), the wiki
folder, Telegram, email and Discord messages, the review UI, and MCP answers read by coding
agents. The controls below keep that output to text in fixed places.

## What a malicious item can make the system do

Any collected text can carry a prompt injection into the model steps. What bounds it:

| An item tries to… | What happens | Enforced in |
|---|---|---|
| Steer a model step | Model output only becomes text in fixed places: one checklist entry in a configured project's `docs/WIRELINE.md`, pages inside the wiki folder, escaped chat messages and UI pages. The model can name a project, never a path; triage drops unknown items and projects. | `src/intel/project_list_text.py`, `src/intel/wiki_layout.py`, `src/intel/triage.py` |
| Get code run in your repo | A proposal is text. Filing writes that one file and commits it only on `main` with hooks off; it never pushes or pulls, and nothing in the text is run. No subprocess goes through a shell. | `src/intel/project_delivery.py`, `src/intel/list_commit.py` |
| Make Wireline fetch an internal address | Links from content are fetched only from public addresses, re-checked on every redirect, with size and time caps. | `src/intel/public_fetch.py` |
| Misuse a tool-using step | Web research and the code check get an allowlist of tools, run behind an egress proxy that allows only public addresses, and have every tool call audited; they run only after a sandbox self-test passes. | `src/intel/agent_turn.py`, `src/intel/egress_proxy.py` |
| Change UI state from a web page | The UI accepts only loopback `Host` headers (plus a configured extra address), and every write must be same-origin and carry a per-session CSRF token. Rendering escapes first, under a strict Content-Security-Policy. | `ui/src/centre/request_checks.py`, `ui/src/centre/md_view.py` |
| Read secrets through a model | Only `src/intel/envfile.py` reads `.env`. A CLI model process gets an allowlisted environment: its own login, or at most its one key, and none of Wireline's other secrets. | `src/intel/envfile.py`, `src/intel/llm_backend.py` |

## Model backends

- Every model call goes through `src/intel/llm_backend.py`. API calls send text only. The
  `claude`, `omp` and `pi` CLI presets run with all tools off, from an empty folder.
- The `codex` CLI cannot drop its read-only shell (see Known limits); `doctor` warns when it is
  chosen, and `LLM_CLI_ISOLATION_COMMAND` can wrap it in a sandbox launcher.
- Two steps give a model tools: web research (on by default) and the code check (off by
  default). They run a local agent CLI with a tool allowlist behind an egress proxy and a
  tool-log audit, and run only after a sandbox self-test passes for the installed CLI version.
  It runs automatically on first use; a failure is cached and retried after 24 hours or when the
  CLI or its configuration changes, and `python3 wireline.py doctor --sandbox` re-runs it.
  Details are in [architecture.md](architecture.md#tool-using-agent-steps).

## Network exposure

- The review UI has no login, by design: it is a single-user tool. Keep it on loopback or a
  private address. It always binds `127.0.0.1` and runs without debug; Run-now starts only
  allowlisted units.
- `CENTRE_BIND_EXTRA` adds one specific address, and anyone who can reach it can use the UI.
  Wildcards (`0.0.0.0`, `::`, `*`) refuse to start. See `ui/src/centre/serve.py` and
  `ui/src/centre/request_checks.py`.
- The MCP server has no network listener.

## Known limits

- **Prose is free-form.** A filed entry, a wiki page or a brief can say anything a model wrote,
  including instructions aimed at the coding agent that later reads the repo. The structure is
  fixed; the words are not, and Wireline does not filter them. An agent reading
  `docs/WIRELINE.md` reads untrusted text under its usual permissions.
- **Evidence links are not vetted.** A filed entry links to its sources. Wireline fetches content
  links only through the public fetcher, but a person or agent reading the entry may open them.
- **The `codex` preset** has no tool-less mode: it runs in its read-only sandbox, so a
  prompt-injected model can read any file your user can read. `LLM_CLI_ISOLATION_COMMAND` can
  wrap it in a sandbox launcher that hides them.
- **Third-party CLI behaviour is tested, not assumed.** The tool-using steps rely on the agent
  CLI honouring its tool flags; the sandbox self-test checks that on your machine, and a run that
  breaks the allowlist fails.
- **Configured endpoints are trusted.** The model API base and webhook URLs may point
  at loopback or a private network by design.
- **SSH filing** trusts the remote hosts and the `python3` on them.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting: on the repository page, open **Security** →
**Report a vulnerability**. Please do not open a public issue for a security problem.
