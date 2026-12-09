# About me (demo)

A made-up reader for the offline demo: a builder who works alone across three projects.

- **software-factory**: their agentic coding setup. Claude Code skills, prompts and agent rules,
  a GitHub Actions workflow that runs Claude Code on labelled pull requests, and a small status
  dashboard in Laravel 12 on PHP 8.3 (php:8.3.36-fpm) behind nginx 1.30.6 with HTTP/2.
- **detection-rules**: detection-as-code for their security engineering work, in a public
  GitHub repo that takes pull requests from forks. Sigma rules converted with pySigma to
  Elasticsearch queries, tests that run each rule against sample events, and a
  `pull_request_target` workflow that comments the converted queries on each pull request.
- **vuln-research**: a vulnerability research workspace. cargo-fuzz harnesses for open source C
  parser libraries, crash triage scripts, and notes on bug classes and disclosure.

## What I want to see

- Agent skills, harnesses, verification and review practices for coding agents that I could
  adopt in my setup.
- Ways to find bugs with AI: LLM-assisted fuzzing, variant analysis, agent tooling for research.
- Detection engineering methods: rule testing, CI for detections, rules for new attacks.
- Practical things I saved on purpose, even when the topic is general.

## What deserves an interruption

- A critical flaw, or one with a working exploit, in software one of my projects runs.
- A breaking change or removal, with a date, in a platform one of my projects uses.

## What I do not want

- Business news, audit and finance stories, government announcements and general AI opinion.

## Demo scoring rules

The offline demo has no model. `scripts/demo.py` scores every item with the rules below instead:
an item starts at 1, gains or loses each listed weight once when the phrase appears in its title,
author, URL, tags or body (case-insensitive), and is clamped to 0-10. Its topic tag is the first
topic rule with a matching phrase, otherwise `other`.

- weight +4: remote code execution, pull_request_target, fuzz, sigma
- weight +3: nginx, php-fpm, agent skill, lint rule, credential stealer, hypothesis
- weight +2: claude code, skill, verif, slop, project zero, use-after-free, github actions, detection rule, hunting quer, comment, disclosure
- weight +1: release, open source, harness, llm, agent
- weight -3: tax, accountant, funding
- topic security: vulnerab, exploit, fuzz, cve, detection, sigma, credential, secrets, reverse engineering, disclosure
- topic ai: coding agent, agent skill, skill, claude code, lint rule, comment, sandbox
- topic software: release
