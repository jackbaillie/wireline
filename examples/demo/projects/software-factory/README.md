# software-factory

My agentic coding setup: the skills, prompts and agent rules I use with Claude Code, the CI
workflow that runs Claude Code on pull requests, and a small status dashboard that shows each
agent run.

- `.claude/skills/`: agent skills, one folder each (`SKILL.md`, scripts, examples).
- `prompts/`: task prompts, one markdown file each.
- `AGENTS.md`: the rules every agent run follows.
- `.github/workflows/agents.yml`: GitHub Actions workflow that runs Claude Code on every pull
  request labelled `agent`.
- `dashboard/`: the status dashboard, Laravel 12 on PHP 8.3 (`dashboard/composer.json`).
- `docker-compose.yml`, `deploy/nginx.conf`: the dashboard runs as `php:8.3.36-fpm` behind
  `nginx:1.30.6`, which terminates TLS with HTTP/2 on.
