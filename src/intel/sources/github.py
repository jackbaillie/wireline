"""GitHub lane: releases and merged pull requests of listed repositories.

Uses the REST API with conditional GET (a 304 does not count against GitHub's rate limit).
``GITHUB_TOKEN`` is optional: without it the API allows 60 requests an hour, enough for a few
repositories. Repository activity reads merged pull requests from the pulls endpoint instead of
the events feed, whose payloads GitHub has trimmed.
"""

from __future__ import annotations

import os
from typing import Iterable

from ..schema import IntelItem
from .common import LaneAdapter, Unit, make_item, parse_date
from .http import Response

API = "https://api.github.com"


class GitHubAdapter(LaneAdapter):
    name = "github"

    def units(self) -> list[Unit]:
        units: list[Unit] = []
        for entry in self.config["repos"]:
            if not entry.get("enabled", True):
                continue
            repo = entry["repo"]
            if entry.get("releases", True):
                units.append((f"{repo} releases", lambda repo=repo: self._releases(repo)))
            if entry.get("merged_pulls", False):
                units.append((f"{repo} pulls", lambda repo=repo: self._merged_pulls(repo)))
        return units

    def _get(self, path: str) -> tuple[str, Response]:
        headers = {"X-GitHub-Api-Version": "2022-11-28"}
        token = os.getenv("GITHUB_TOKEN", "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        url = f"{API}{path}"
        return url, self.client.get(
            url, headers=headers, accept="application/vnd.github+json", conditional_key=url
        )

    def _releases(self, repo: str) -> Iterable[IntelItem]:
        # 5, not more: release bodies carry full asset lists, and 20 of a busy repo's exceed 5 MB.
        url, resp = self._get(f"/repos/{repo}/releases?per_page=5")
        if resp.not_modified:
            return []
        items = []
        for rel in resp.json():
            published = parse_date(rel.get("published_at"))
            if rel.get("draft") or published is None or published < self.since:
                continue
            tag = rel.get("tag_name") or ""
            name = (rel.get("name") or "").strip()
            label = tag if not name or name == tag else f"{name} ({tag})"
            items.append(make_item(
                self.name,
                native_id=f"{repo}:release:{rel['id']}",
                title=f"{repo} released {label}",
                url=rel.get("html_url") or f"https://github.com/{repo}/releases",
                captured_at=self.now,
                author=(rel.get("author") or {}).get("login"),
                published_at=published,
                text=rel.get("body"),
                metadata={
                    "repo": repo, "kind": "release", "tag": tag,
                    "prerelease": bool(rel.get("prerelease")),
                },
            ))
        self.client.remember(url, resp)
        return items

    def _merged_pulls(self, repo: str) -> Iterable[IntelItem]:
        path = f"/repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=50"
        url, resp = self._get(path)
        if resp.not_modified:
            return []
        items = []
        for pr in resp.json():
            merged = parse_date(pr.get("merged_at"))
            if merged is None or merged < self.since:
                continue
            items.append(make_item(
                self.name,
                native_id=f"{repo}:pull:{pr['number']}",
                title=f"{repo} merged #{pr['number']}: {pr.get('title') or ''}",
                url=pr.get("html_url") or f"https://github.com/{repo}/pull/{pr['number']}",
                captured_at=self.now,
                author=(pr.get("user") or {}).get("login"),
                published_at=merged,
                text=pr.get("body"),
                metadata={
                    "repo": repo, "kind": "merged_pull", "number": pr["number"],
                    "labels": [lb.get("name") for lb in pr.get("labels") or [] if lb.get("name")],
                },
            ))
        self.client.remember(url, resp)
        return items
