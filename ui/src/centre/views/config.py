"""Config page — one home for the pipeline's operator-editable files.

- **About you** — a factual "who reads what" list and ``about-me.md``, the shared context read
  by batch triage. Missing renders an empty editor; the first save creates it.
- **Scoring** — ``profile.md`` (drives relevance_to_me + proposal admission) and
  ``preferences-learned.md`` (standing likes and dislikes the scorer and model selection read;
  missing renders an empty editor and the first save creates it).
- **Sources** — ``configs/sources.json``, the source lanes (validated by the pipeline's sources
  loader before every save). While it is missing the editor shows ``sources.example.json``, which
  the pipeline falls back to, and the first save creates ``sources.json``.
- **Prompts Wireline sends the models** — the code-owned prompts (house voice, source-brief
  contracts, batch triage), imported read-only from ``src/intel`` through
  ``intel_bridge.code_prompts``; each degrades to an inline error.

Every save is atomic and keeps a ``.bak`` of the previous bytes.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

from .. import intel_bridge

bp = Blueprint("config", __name__)

# Editable docs: id -> (title, Config attr, caption).
DOCS = {
    "about-me": ("About me", "about_me_path",
                 "Your goals, projects, setup and priorities — read by batch triage"),
    "profile": ("Profile", "profile_path", "drives relevance_to_me scoring + proposal admission"),
    "preferences": ("Learned preferences", "preferences_path",
                    "Standing preferences the scorer and model selection read; edit freely."),
    "sources": ("Sources", "sources_config_path",
                "Feeds, Hacker News, GitHub repos and Telegram channels Wireline reads"),
}
# Validated before every save — a typo here would take collection down. id -> (config, body) -> error.
VALIDATED_DOCS = {"sources": intel_bridge.sources_config_error}
# May not exist yet: missing renders an empty editor and the first save creates the file.
CREATE_DOCS = frozenset({"about-me", "preferences"})
# May not exist yet: missing renders this sibling template, and the first save creates the file.
SEEDED_DOCS = {"sources": "sources.example.json"}


def _atomic_write(path: Path, body: str, *, create: bool = False) -> None:
    """Replace path atomically, retaining one backup of its previous bytes. ``create`` allows
    a missing file: it is written fresh, with no backup."""
    try:
        previous = path.read_bytes()
    except FileNotFoundError:
        if not create:
            raise
        previous = None
    path.parent.mkdir(parents=True, exist_ok=True)
    if previous is not None:
        _atomic_write_bytes(Path(f"{path}.bak"), previous)
    _atomic_write_bytes(path, body.encode("utf-8"))


def _atomic_write_bytes(path: Path, body: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(body)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _doc(doc_id: str, config) -> dict:
    title, attr, caption = DOCS[doc_id]
    path = Path(getattr(config, attr))
    doc = {"id": doc_id, "title": title, "caption": caption, "path": str(path)}
    create = doc_id in CREATE_DOCS or doc_id in SEEDED_DOCS
    try:
        body = path.read_text(encoding="utf-8")
        stat = path.stat()
        modified = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
        size = stat.st_size
        error = None
    except FileNotFoundError as exc:
        body, modified, size = "", None, 0
        error = None if create else str(exc)
        if doc_id in SEEDED_DOCS:
            try:
                body = path.with_name(SEEDED_DOCS[doc_id]).read_text(encoding="utf-8")
            except OSError as seed_exc:
                error = str(seed_exc)
    except OSError as exc:
        body, modified, size = "", None, 0
        error = str(exc)
    if create:
        doc["exists"] = modified is not None
    return {**doc, "body": body, "modified": modified, "size": size, "error": error}


@bp.get("/config")
def config_page():
    config = current_app.config["CENTRE"]
    return render_template(
        "config.html",
        docs={doc_id: _doc(doc_id, config) for doc_id in DOCS},
        code_prompts=intel_bridge.code_prompts(config),
    )


@bp.post("/config/doc/save")
def doc_save():
    """Save one config doc — backup-retaining; JSON docs are validated before every save."""
    doc_id = (request.form.get("doc") or "").strip()
    if doc_id not in DOCS:
        flash("Unknown config document — nothing was saved.", "warn")
        return redirect(url_for("config.config_page"))
    body = request.form.get("body", "")
    title, attr, _ = DOCS[doc_id]
    if doc_id in VALIDATED_DOCS:
        error = VALIDATED_DOCS[doc_id](current_app.config["CENTRE"], body)
        if error:
            flash(f"{title} {error} — nothing was saved.", "warn")
            return redirect(url_for("config.config_page"))
    if not body.endswith("\n"):
        body += "\n"
    path = Path(getattr(current_app.config["CENTRE"], attr))
    try:
        _atomic_write(path, body, create=doc_id in CREATE_DOCS or doc_id in SEEDED_DOCS)
    except OSError as exc:
        flash(f"Could not save {title}: {exc}", "warn")
        return redirect(url_for("config.config_page"))
    current_app.config["CENTRE_DB"].record_audit("config.doc_save", doc_id)
    flash(f"Saved {title}.", "ok")
    return redirect(url_for("config.config_page"))
