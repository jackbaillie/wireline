# detection-rules

Detection-as-code for my security engineering work: Sigma rules, tested in CI against sample
events and converted with pySigma to Elasticsearch queries. The repo is public and takes rule
contributions as pull requests from forks.

- `rules/`: one Sigma rule per file, grouped by platform.
- `tests/samples/`: sample events each rule must match (`*.positive.json`) or ignore
  (`*.benign.json`).
- `tests/match.py`: a small field matcher the tests use to run a rule against its samples.
- `scripts/convert.py`: converts every rule to an Elasticsearch Lucene query with pySigma.
- `.github/workflows/rule-tests.yml`: runs the tests on every pull request.
- `.github/workflows/pr-comment.yml`: on `pull_request_target`, posts the converted queries of the
  changed rules as a comment on the pull request, fork pull requests included.
