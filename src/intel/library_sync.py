"""Mirror the wiki folder into the store's ``library_documents`` table so MCP search finds it.

Every markdown page under the wiki root (Wireline's pages and the owner's own) becomes one row,
keyed ``wiki:<path relative to the wiki root>``: title, description, tags, source URL and the
frontmatter-stripped body. ``tier`` is the page's ``type`` (``topic``, ``hub``, ``source``,
``dossier``), ``index`` for ``index.md``, else ``page``. Rows for pages deleted or moved since the
last sync are pruned; a page that exists but cannot be read keeps its row.

Read-only on the filesystem; no model calls.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import wiki_layout as wl
from .store import ItemStore

DOC_KIND = "wiki"


@dataclass(slots=True)
class SyncResult:
    seen: int = 0
    added: int = 0
    updated: int = 0
    deleted: int = 0
    failed: int = 0  # unreadable pages: their rows are kept, never pruned


def _as_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [s.strip() for s in value if isinstance(s, str) and s.strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _mtime_iso(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        return datetime.now(tz=timezone.utc).isoformat()


def tier_of(rel: str, fields: dict[str, Any]) -> str:
    if rel == wl.INDEX:
        return "index"
    kind = _as_str(fields.get("type"))
    return kind if kind in {"topic", "hub", "source", "dossier"} else "page"


def _title(fields: dict[str, Any], body: str, path: Path) -> str:
    title = _as_str(fields.get("title"))
    if title:
        return title
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip() or path.stem
    return path.stem


def sync_wiki(store: ItemStore, root: Path) -> SyncResult:
    """Mirror every page under ``root``; a missing wiki folder prunes every wiki row."""
    seen: set[str] = set()
    added = updated = failed = 0
    for path in wl.walk_pages(root):
        rel = path.relative_to(root).as_posix()
        doc_id = f"{DOC_KIND}:{rel}"
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            seen.add(doc_id)
            failed += 1
            continue
        fields, body = wl.parse_frontmatter(text)
        is_new = store.upsert_library_document(
            id=doc_id, doc_kind=DOC_KIND, tier=tier_of(rel, fields), path=rel,
            title=_title(fields, body, path), description=_as_str(fields.get("description")),
            source_url=_as_str(fields.get("url")) or _as_str(fields.get("source")) or None,
            tags=_as_str_list(fields.get("tags")) + _as_str_list(fields.get("areas")),
            body_md=body,
            created_at=_as_str(fields.get("saved_at")) or _as_str(fields.get("created")) or None,
            updated_at=_as_str(fields.get("updated")) or _mtime_iso(path),
        )
        seen.add(doc_id)
        added += is_new
        updated += not is_new
    deleted = store.prune_library_documents(DOC_KIND, seen)
    return SyncResult(seen=len(seen), added=added, updated=updated, deleted=deleted, failed=failed)
