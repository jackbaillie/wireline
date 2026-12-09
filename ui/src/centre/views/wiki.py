"""Wiki — a read-only browser for the self-building wiki folder.

The folder is the one the pipeline writes (``WIKI_DIR``, else ``wiki/`` in the state directory;
see ``Config.wiki_dir``) and its layout comes from the pipeline's ``intel.wiki_layout``: topic
pages under ``topics/<area>/``, dossiers under ``dossiers/``, one write-up per source under
``sources/<YYYY-MM>/``; every other page is the owner's. Pages are read from disk on each request
and rendered with ``md_view``; ``[[slug]]`` links resolve to pages anywhere in the wiki. Nothing
here writes.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from flask import Blueprint, current_app, render_template, request, url_for

from .. import intel_bridge, md_view

bp = Blueprint("wiki", __name__)

OTHER = "other"
# (tab key, label, empty-state hint) in the order the page shows them.
TABS = (
    ("topics", "Topics", "Topic pages appear once the wiki stage has grouped a few sources."),
    ("dossiers", "Dossiers", "Dossiers appear for the Focus areas in configs/focus.json."),
    ("sources", "Sources", "Source write-ups appear for saved and high-value items."),
    (OTHER, "Other pages", "The index, the README and your own pages live here."),
)
TAB_KEYS = tuple(key for key, _label, _hint in TABS)
LIST_CAP = 200   # rows per tab; sources grow by one per saved item
MAX_PAGE_BYTES = 512 * 1024


def _tab(parts: tuple[str, ...], wl) -> str:
    if len(parts) >= 2 and parts[0] in (wl.TOPICS, wl.DOSSIERS, wl.SOURCES):
        return parts[0]
    return OTHER


def scan(root: Path, wl) -> list[dict[str, Any]]:
    """Every page under ``root`` as ``{rel, path, tab, group, slug, mtime}``, newest first."""
    pages = []
    for path in wl.walk_pages(root):
        rel = path.relative_to(root)
        parts = rel.parts
        tab = _tab(parts, wl)
        if tab in (wl.TOPICS, wl.SOURCES):
            group = parts[1] if len(parts) > 2 else ""
        elif tab == OTHER:
            group = "/".join(parts[:-1])
        else:
            group = ""
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        pages.append({"rel": rel.as_posix(), "path": path, "tab": tab, "group": group,
                      "slug": path.stem, "mtime": mtime,
                      "modified": datetime.fromtimestamp(mtime, timezone.utc)
                      .isoformat(timespec="seconds")})
    pages.sort(key=lambda page: (-page["mtime"], page["rel"]))
    return pages


def read_page(page: dict[str, Any], wl) -> dict[str, Any]:
    """``page`` plus its frontmatter fields, title, description and markdown body."""
    try:
        with open(page["path"], "rb") as handle:
            raw = handle.read(MAX_PAGE_BYTES)
        text = raw.decode("utf-8", errors="replace")
    except OSError as exc:
        return {**page, "fields": {}, "title": page["slug"], "description": "",
                "body": "", "error": str(exc)}
    fields, body = wl.parse_frontmatter(text)
    lines = body.lstrip("\n").splitlines()
    heading = lines[0][2:].strip() if lines and lines[0].startswith("# ") else ""
    title = wl.one_line(fields.get("title")) or heading or page["slug"]
    if heading and heading == title:
        body = "\n".join(lines[1:])  # the detail title already shows it
    tags = fields.get("tags")
    return {
        **page,
        "fields": fields,
        "title": title,
        "type": wl.one_line(fields.get("type")),
        "description": wl.one_line(fields.get("description")),
        "url": wl.one_line(fields.get("url")),
        "tags": [str(tag) for tag in tags] if isinstance(tags, list) else [],
        "updated": wl.one_line(fields.get("updated") or fields.get("date")),
        "body": body,
        "truncated": len(raw) >= MAX_PAGE_BYTES,
        "error": "",
    }


def _matches(page: dict[str, Any], needle: str) -> bool:
    return any(needle in str(page.get(key) or "").casefold()
               for key in ("title", "rel", "description", "body"))


def wiki_listing(root: Path, wl, *, tab: str, q: str = "",
                 selected: Optional[str] = None) -> dict[str, Any]:
    """The tab's rows (capped), per-tab counts and the selected page, all read from disk."""
    pages = scan(root, wl)
    counts = {key: 0 for key in TAB_KEYS}
    for page in pages:
        counts[page["tab"]] += 1
    by_rel = {page["rel"]: page for page in pages}
    chosen = by_rel.get(selected or "")
    if chosen is not None and not q:
        tab = chosen["tab"]
    in_tab = [page for page in pages if page["tab"] == tab]
    needle = q.casefold().strip()
    rows: list[dict[str, Any]] = []
    matched = 0
    for page in in_tab:
        if not needle and len(rows) >= LIST_CAP:
            break
        entry = read_page(page, wl)
        if needle and not _matches(entry, needle):
            continue
        matched += 1
        if len(rows) < LIST_CAP:
            rows.append(entry)
    total = matched if needle else len(in_tab)
    if chosen is None and rows:
        chosen = rows[0]
    detail = None
    if chosen is not None:
        detail = next((row for row in rows if row["rel"] == chosen["rel"]), None)
        detail = detail or read_page(chosen, wl)
    return {
        "tab": tab, "rows": rows, "total": total, "counts": counts,
        "selected": detail, "slugs": {page["slug"].lower(): page["rel"] for page in pages},
    }


@bp.get("/wiki")
def wiki_page():
    config = current_app.config["CENTRE"]
    wl = intel_bridge.wiki_layout(config)
    root = Path(config.wiki_dir)
    tab = request.args.get("tab", "")
    if tab not in TAB_KEYS:
        tab = TAB_KEYS[0]
    q = request.args.get("q", "").strip()
    sel = request.args.get("page", "")
    view = "detail" if request.args.get("view") == "detail" else "list"
    listing = wiki_listing(root, wl, tab=tab, q=q, selected=sel)
    slugs = listing["slugs"]

    def wikilink(target: str) -> Optional[str]:
        rel = slugs.get(target.removesuffix(".md").rsplit("/", 1)[-1].lower())
        return url_for("wiki.wiki_page", page=rel, view="detail") if rel else None

    return render_template(
        "wiki.html",
        root=str(root), exists=root.is_dir(), tabs=TABS, active_tab=listing["tab"],
        q=q, view=view, rows=listing["rows"], total=listing["total"],
        counts=listing["counts"], selected=listing["selected"], list_cap=LIST_CAP,
        wikilink=wikilink,
    )
