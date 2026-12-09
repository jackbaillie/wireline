"""SQLite item store: idempotent item upsert + collection-run logging.

See docs/architecture.md#store. Stdlib ``sqlite3`` only.

Tables
------
items           normalized items. Queryable fields are real columns; the full
                IntelItem is also kept as JSON in ``payload`` so the contract can
                evolve without a migration for every new field.
collection_runs one row per adapter run (provenance + health/observability).

Idempotency: items UPSERT on the unique ``(source, dedupe_key)`` — re-ingesting the
same logical item updates it in place rather than duplicating.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from .schema import (
    CLAIM_STATUSES,
    InboxResult,
    InboxResultAction,
    LibraryAction,
    IMPORTANCE_LEVELS,
    InboxResultDraft,
    IntelItem,
    RESULT_CATEGORIES,
    RESULT_KINDS,
    RESULT_REVIEW_STATES,
    RESULT_ROUTE_MODES,
    SOURCE_INTENTS,
    automatic_project_route_eligible,
    make_inbox_result_id,
    model_input_allowed,
    validate_decision_question,
    validate_admission_reason,
    utcnow,
)
from .stories import group_x_stories, story_components, x_story_keys
from .tags import normalize_tags

# One canonical predicate owns Active Inbox membership everywhere. SQL callers must alias
# ``inbox_results`` as ``r`` so list, count, action, route, push, and MCP views cannot drift.
# Destination/category eligibility for automatic routing lives in schema.
INBOX_ACTIVE_SQL = "r.archived_at IS NULL AND r.inbox_admission = 'decision'"

# An Active card the pipeline already filed into its project by itself: a succeeded, current
# (not superseded by a card refresh) send whose settling transition was not the operator's
# (inbox-analyze and triage settle as other actors). It stays Active for history but leaves the
# operator's default review queue unless triage marked it ``show_me``; a refreshed decision
# returns to that queue. Readers widen it
# with ``ItemStore._auto_filed_predicate`` to cards whose story note another card already filed.
AUTO_FILED_SQL = (
    "EXISTS (SELECT 1 FROM inbox_result_actions af WHERE af.result_id = r.id "
    "AND af.action_kind = 'send_candidate' AND af.delivery_state = 'succeeded' "
    "AND af.superseded = 0 AND af.withdrawn_at IS NULL "
    "AND COALESCE((SELECT ev.actor FROM inbox_result_action_events ev "
    "WHERE ev.action_id = af.id AND ev.event_kind = 'transitioned' "
    "AND ev.to_state = 'succeeded' ORDER BY ev.id DESC LIMIT 1), 'operator') != 'operator')"
)
# A card the operator filed by hand: a succeeded, current Send or Queue settled by the operator.
# Listed under its own Inbox filter (``filed=operator``); Focus counts it as filed to a project
# together with ``AUTO_FILED_SQL``.
OPERATOR_FILED_SQL = (
    "EXISTS (SELECT 1 FROM inbox_result_actions opf WHERE opf.result_id = r.id "
    "AND opf.action_kind IN ('send_candidate', 'queue') AND opf.delivery_state = 'succeeded' "
    "AND opf.superseded = 0 AND opf.withdrawn_at IS NULL "
    "AND COALESCE((SELECT ev.actor FROM inbox_result_action_events ev "
    "WHERE ev.action_id = opf.id AND ev.event_kind = 'transitioned' "
    "AND ev.to_state = 'succeeded' ORDER BY ev.id DESC LIMIT 1), 'operator') = 'operator')"
)
# Every proposal card ends with this pointer to the source; the Inbox
# template renders the same sentence.
REVIEW_ORIGINAL_LINE = "Review the original source for the full method."

# The operator's deliberate-save lanes (same set as ``brief_engine.SAVE_KINDS``); kept references
# of any lane count as saves too wherever Focus asks for "my saves".
FOCUS_SAVE_KINDS = ("x_bookmark", "youtube_save")
# Reference note stamped by the pipeline, not written by the operator: the auto-keep of an
# analysed save.
AUTO_KEEP_NOTE = "analysed save with no separate Inbox result"
# Deliberate-save reference stamps can be pipeline/backfill writes, not new save intent.
# Only a non-save source's later Keep date advances its Focus review/display timestamp.
_FOCUS_LEAD_AT_SQL = (
    "CASE WHEN i.source_kind IN (" + ",".join(repr(kind) for kind in FOCUS_SAVE_KINDS) + ") "
    "THEN i.first_seen_at WHEN julianday(i.reference_at) IS NOT NULL "
    "AND (julianday(i.first_seen_at) IS NULL "
    "OR julianday(i.reference_at) > julianday(i.first_seen_at)) "
    "THEN i.reference_at ELSE i.first_seen_at END"
)

# Store queries that assemble a model payload check both indexed and serialized provenance.
_MODEL_ITEM_SQL = (
    "model_input_allowed(i.source, i.source_kind) "
    "AND model_input_allowed(json_extract(i.payload, '$.source'), "
    "json_extract(i.payload, '$.source_kind'))"
)
# Folded story members share the primary's brief; validate the source of that copy as well.
_MODEL_BRIEF_SQL = (
    "NOT EXISTS (SELECT 1 FROM item_stories st LEFT JOIN items i ON i.id = st.folded_into "
    f"WHERE st.item_id = b.item_id AND st.folded_into <> '' AND NOT ({_MODEL_ITEM_SQL}))"
)
# One item's Focus signals passed to the ``focus_areas_of`` callback the notebook queries register.
_FOCUS_AREAS_OF_SQL = (
    "focus_areas_of(json_extract(i.payload, '$.provenance.topic_tag'), a.focus_areas, "
    "a.focus_classified, i.title, (SELECT json_group_array(tag) FROM item_tags WHERE item_id=i.id))"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id            TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    source_kind   TEXT NOT NULL,
    native_id     TEXT NOT NULL,
    dedupe_key    TEXT NOT NULL,
    title         TEXT,
    url           TEXT,
    canonical_url TEXT,
    author        TEXT,
    status        TEXT NOT NULL DEFAULT 'raw',
    captured_at   TEXT NOT NULL,
    published_at  TEXT,
    payload       TEXT NOT NULL,          -- full IntelItem as JSON
    first_seen_at TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    -- reference lane: triage-owned, NEVER written by the ingest upsert. NULL = not
    -- reference; ISO timestamp when the operator kept it. reference_note = optional "why I kept this".
    reference_at   TEXT,
    reference_note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_items_status      ON items (status);
CREATE INDEX IF NOT EXISTS idx_items_source_kind ON items (source, source_kind);
CREATE INDEX IF NOT EXISTS idx_items_captured    ON items (captured_at);
-- dedupe_key is a SOFT cross-source merge hint (e.g. same article from HN + RSS),
-- used at digest time. Identity/idempotency is the primary key `id` = hash(source, native_id).
CREATE INDEX IF NOT EXISTS idx_items_dedupe      ON items (source, dedupe_key);
-- Focus reads every analysed source's topic tag without parsing item payloads.
CREATE INDEX IF NOT EXISTS idx_items_focus ON items (
    json_extract(payload, '$.provenance.topic_tag'), source, source_kind, reference_at, id, title
);
-- Kept references are a small subset; list_reference orders by reference_at.
CREATE INDEX IF NOT EXISTS idx_items_reference ON items (reference_at)
    WHERE reference_at IS NOT NULL;

CREATE TABLE IF NOT EXISTS collection_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    status      TEXT NOT NULL DEFAULT 'running',  -- running|ok|error
    items_seen  INTEGER NOT NULL DEFAULT 0,
    items_new   INTEGER NOT NULL DEFAULT 0,
    error       TEXT
);

-- A list's frozen incremental window survives budget stops and partial item persistence.
CREATE TABLE IF NOT EXISTS x_list_checkpoints (
    source          TEXT PRIMARY KEY,
    since_time      INTEGER NOT NULL,
    until_time      INTEGER NOT NULL,
    cursor          TEXT,
    completed_until INTEGER,
    cursor_history  TEXT NOT NULL DEFAULT '[]'
);

-- The daily newsletter, persisted: the UI's Today page reads these.
CREATE TABLE IF NOT EXISTS newsletters (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT NOT NULL,
    body_md    TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_newsletters_created ON newsletters (created_at DESC);

-- Topic pushes staged by triage. At most once: only a pending row is ever claimed, so an
-- attempting (ambiguous) or sent row is never resent.
CREATE TABLE IF NOT EXISTS topic_pushes (
    push_date  TEXT NOT NULL,
    source     TEXT NOT NULL CHECK (source = 'triage'),
    ordinal    INTEGER NOT NULL,
    topic      TEXT NOT NULL CHECK (topic != ''),
    text_md    TEXT NOT NULL,
    state      TEXT NOT NULL DEFAULT 'pending'
               CHECK (state IN ('pending', 'attempting', 'sent', 'failed')),
    error      TEXT NOT NULL DEFAULT '',
    sent_at    TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (push_date, source, ordinal)
);

-- Every successful brief, persisted: the UI's Library reads these.
CREATE TABLE IF NOT EXISTS briefs (
    item_id    TEXT PRIMARY KEY,
    kind       TEXT NOT NULL DEFAULT 'brief',   -- brief | save
    brief_md   TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (item_id) REFERENCES items (id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_briefs_created ON briefs (created_at DESC);

-- X bookmark stories: a post with its retweets, replies and quotes
-- is one story, grouped deterministically at ingest by `intel.stories`. `folded_into` names the
-- story member whose analysis this item shares instead of a call of its own.
CREATE TABLE IF NOT EXISTS item_stories (
    item_id      TEXT PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    story_id     TEXT NOT NULL,
    folded_into  TEXT NOT NULL DEFAULT '',
    assigned_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_item_stories_story ON item_stories (story_id);

-- Model-assigned tags from the fixed vocabulary in `intel.tags`. `project:<name>` tags derive from
-- succeeded repo routes at read time and are never stored here.
CREATE TABLE IF NOT EXISTS item_tags (
    item_id    TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    tag        TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (item_id, tag)
);

-- Durable analysis ledger. One transaction records a successful analysis turn's brief, exactly
-- one analysis route, and this marker.
CREATE TABLE IF NOT EXISTS inbox_item_analyses (
    item_id           TEXT PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    status            TEXT NOT NULL CHECK (status IN ('analysed', 'backlog')),
    result_ids        TEXT NOT NULL DEFAULT '[]',
    no_result_reason  TEXT NOT NULL DEFAULT '',
    recorded_at       TEXT NOT NULL,
    -- An explicit empty assignment is distinct from historical, unclassified analyses.
    focus_areas       TEXT NOT NULL DEFAULT '[]',
    focus_classified  INTEGER NOT NULL DEFAULT 0,
    focus_lead        TEXT NOT NULL DEFAULT '',
    -- Per-item reader verdict JSON {"verdict","project","show_me","lead"}, or '' when none.
    item_verdict      TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_inbox_item_analyses_status
    ON inbox_item_analyses (status, recorded_at);

-- Completed analysis calls wait here until their batch can be consolidated in original pick order.
-- The brief and validated structured outcome are staged together; final Inbox rows are not.
CREATE TABLE IF NOT EXISTS pending_item_analyses (
    item_id           TEXT PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
    batch_id          TEXT NOT NULL,
    pick_rank         INTEGER NOT NULL CHECK (pick_rank >= 0),
    brief_md          TEXT NOT NULL,
    brief_kind        TEXT NOT NULL,
    source_intent     TEXT NOT NULL CHECK (
        source_intent IN ('saved_by_operator', 'curated_feed', 'generic_feed')
    ),
    outcome_payload   TEXT NOT NULL,
    recorded_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pending_item_analyses_batch_rank
    ON pending_item_analyses (batch_id, pick_rank, item_id);

-- Source-level Library actions deliberately do not reference inbox_results: one stored item may
-- be actioned without fabricating an Inbox result.
CREATE TABLE IF NOT EXISTS library_actions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_kind      TEXT NOT NULL CHECK (subject_kind = 'item'),
    subject_id        TEXT NOT NULL,
    action_kind       TEXT NOT NULL CHECK (
        action_kind IN ('keep', 'send_candidate', 'track', 'queue')
    ),
    destination       TEXT NOT NULL DEFAULT '',
    delivery_state    TEXT NOT NULL CHECK (
        delivery_state IN ('pending', 'succeeded', 'failed')
    ),
    idempotency_key   TEXT NOT NULL UNIQUE,
    receipt           TEXT NOT NULL DEFAULT '',
    error             TEXT NOT NULL DEFAULT '',
    requested_at      TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    UNIQUE (subject_kind, subject_id, action_kind, destination)
);
CREATE INDEX IF NOT EXISTS idx_library_actions_subject
    ON library_actions (subject_kind, subject_id, delivery_state, updated_at DESC);

CREATE TABLE IF NOT EXISTS library_action_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    action_id   INTEGER NOT NULL REFERENCES library_actions(id) ON DELETE RESTRICT,
    event_kind  TEXT NOT NULL,
    from_state  TEXT NOT NULL DEFAULT '',
    to_state    TEXT NOT NULL DEFAULT '',
    actor       TEXT NOT NULL DEFAULT '',
    receipt     TEXT NOT NULL DEFAULT '',
    error       TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_library_action_events
    ON library_action_events (action_id, created_at);

-- Searchable mirror of the wiki folder (``intel.library_sync`` owns writes): every markdown page,
-- keyed ``wiki:<path relative to the wiki root>``. Deliberately not the items table, so wiki pages
-- never enter the ingest/score/delivery pipeline. Rows for deleted pages are pruned each sync.
CREATE TABLE IF NOT EXISTS library_documents (
    id          TEXT PRIMARY KEY,
    doc_kind    TEXT NOT NULL,               -- 'wiki'
    tier        TEXT,                        -- page type: topic | hub | source | dossier | index | page
    path        TEXT NOT NULL,               -- relative to the wiki root
    title       TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    source_url  TEXT,
    tags        TEXT NOT NULL DEFAULT '[]',  -- JSON list of strings
    body_md     TEXT NOT NULL DEFAULT '',    -- frontmatter-stripped markdown
    created_at  TEXT,
    updated_at  TEXT,
    synced_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_librarydocs_kind ON library_documents (doc_kind);

-- Broad, mutually exclusive subject categories: auto-filled and operator-correctable
-- (ai, security, finance, …; definitions live in configs/collections.json). One row per (item, category)
-- pair, with at most one live category per item. `removed_at` is a TOMBSTONE, not a delete: when
-- the operator removes an item the row STAYS with removed_at set, and the auto-classifier's assign
-- path refuses to resurrect it. Membership is deliberately NOT in the item payload, so
-- re-ingesting a source item cannot clobber it (same reasoning as the reference lane columns).
CREATE TABLE IF NOT EXISTS collection_members (
    item_id     TEXT NOT NULL,
    collection  TEXT NOT NULL,             -- slug from configs/collections.json
    assigned_at TEXT NOT NULL,
    source      TEXT NOT NULL DEFAULT 'auto',  -- auto | operator
    note        TEXT,                      -- auto: 'type=<item_type>'; operator: free text
    removed_at  TEXT,                      -- tombstone; NULL = live membership
    PRIMARY KEY (item_id, collection)
);
CREATE INDEX IF NOT EXISTS idx_collmembers_collection ON collection_members (collection, assigned_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_collmembers_one_live_per_item
    ON collection_members (item_id) WHERE removed_at IS NULL;

-- Shared Inbox model.
CREATE TABLE IF NOT EXISTS inbox_results (
    id                     TEXT PRIMARY KEY,
    canonical_key          TEXT NOT NULL,
    category               TEXT NOT NULL CHECK (
        category IN ('tool', 'learning', 'method', 'opportunity', 'project_change')
    ),
    domain                 TEXT NOT NULL DEFAULT '',
    subject_identity       TEXT NOT NULL,
    title                  TEXT NOT NULL,
    body                   TEXT NOT NULL DEFAULT '',
    decision_question      TEXT NOT NULL DEFAULT '',
    admission_reason       TEXT NOT NULL DEFAULT '',
    inbox_admission        TEXT NOT NULL DEFAULT 'decision' CHECK (
        inbox_admission IN ('decision', 'reference')
    ),
    importance             TEXT NOT NULL DEFAULT 'medium' CHECK (
        importance IN ('high', 'medium', 'low')
    ),
    result_kind            TEXT NOT NULL DEFAULT 'new' CHECK (result_kind IN ('new', 'update')),
    updates_result_id      TEXT REFERENCES inbox_results(id) ON DELETE RESTRICT,
    route_mode             TEXT NOT NULL DEFAULT 'manual' CHECK (
        route_mode IN ('manual', 'auto_candidate')
    ),
    suggested_destination  TEXT NOT NULL DEFAULT '',
    install_target         TEXT NOT NULL DEFAULT '',
    review_state           TEXT NOT NULL DEFAULT 'new' CHECK (
        review_state IN ('new', 'seen', 'dismissed')
    ),
    missing_details        TEXT NOT NULL DEFAULT '[]',
    dismiss_reason         TEXT NOT NULL DEFAULT '',
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL,
    archived_at            TEXT,
    archived_reason        TEXT,
    -- Triage proposal the operator should look at personally even when it is auto-filed.
    show_me                INTEGER NOT NULL DEFAULT 0,
    -- Read-only applicability check question triage asked.
    check_question         TEXT NOT NULL DEFAULT '',
    CHECK (
        (result_kind = 'new' AND updates_result_id IS NULL)
        OR (result_kind = 'update' AND updates_result_id IS NOT NULL)
    ),
    CHECK (updates_result_id IS NULL OR updates_result_id != id)
);
CREATE INDEX IF NOT EXISTS idx_inbox_scope
    ON inbox_results (review_state, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inbox_active
    ON inbox_results (archived_at, domain, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inbox_category
    ON inbox_results (category, review_state, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inbox_kind
    ON inbox_results (result_kind, review_state, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inbox_domain
    ON inbox_results (domain, review_state, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_inbox_subject
    ON inbox_results (canonical_key, created_at DESC);

CREATE TABLE IF NOT EXISTS inbox_result_evidence (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id        TEXT NOT NULL REFERENCES inbox_results(id) ON DELETE RESTRICT,
    item_id          TEXT NOT NULL REFERENCES items(id) ON DELETE RESTRICT,
    evidence_role    TEXT NOT NULL CHECK (evidence_role IN ('primary', 'supporting')),
    source_intent    TEXT NOT NULL CHECK (
        source_intent IN ('saved_by_operator', 'curated_feed', 'generic_feed')
    ),
    claim_status     TEXT NOT NULL CHECK (
        claim_status IN ('supported', 'contested', 'unverified', 'superseded')
    ),
    claim_text       TEXT NOT NULL DEFAULT '',
    created_at       TEXT NOT NULL,
    UNIQUE (result_id, item_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_inbox_evidence_primary
    ON inbox_result_evidence (result_id) WHERE evidence_role = 'primary';
CREATE INDEX IF NOT EXISTS idx_inbox_evidence_item
    ON inbox_result_evidence (item_id, result_id);

-- Detached source associations remain auditable but cannot support live Inbox decisions.
CREATE TABLE IF NOT EXISTS inbox_result_evidence_history (
    evidence_id      INTEGER PRIMARY KEY,
    result_id        TEXT NOT NULL REFERENCES inbox_results(id) ON DELETE RESTRICT,
    item_id          TEXT NOT NULL REFERENCES items(id) ON DELETE RESTRICT,
    evidence_role    TEXT NOT NULL,
    source_intent    TEXT NOT NULL,
    claim_status     TEXT NOT NULL,
    claim_text       TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    detached_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inbox_evidence_history_result
    ON inbox_result_evidence_history (result_id, evidence_id);

CREATE TABLE IF NOT EXISTS inbox_result_actions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id         TEXT NOT NULL REFERENCES inbox_results(id) ON DELETE RESTRICT,
    action_kind       TEXT NOT NULL CHECK (
        action_kind IN (
            'keep', 'send_candidate', 'queue', 'track', 'acknowledge', 'withdraw',
            'install', 'uninstall'
        )
    ),
    destination       TEXT NOT NULL DEFAULT '',
    delivery_state    TEXT NOT NULL CHECK (
        delivery_state IN ('pending', 'succeeded', 'failed')
    ),
    idempotency_key   TEXT NOT NULL UNIQUE,
    receipt           TEXT NOT NULL DEFAULT '',
    error             TEXT NOT NULL DEFAULT '',
    requested_at      TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    -- 1 once a card refresh replaced the decision this action settled; cleared by its next success.
    superseded        INTEGER NOT NULL DEFAULT 0 CHECK (superseded IN (0, 1)),
    -- Set once the project TODO entry this send wrote was withdrawn (card dismissed or moved);
    -- withdraw_error keeps the last failed attempt. Cleared when the operator sends again.
    withdrawn_at      TEXT,
    withdraw_error    TEXT NOT NULL DEFAULT '',
    UNIQUE (result_id, action_kind, destination)
);
CREATE INDEX IF NOT EXISTS idx_inbox_actions_result
    ON inbox_result_actions (result_id, delivery_state, updated_at DESC);

CREATE TABLE IF NOT EXISTS inbox_result_action_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    action_id   INTEGER NOT NULL REFERENCES inbox_result_actions(id) ON DELETE RESTRICT,
    event_kind  TEXT NOT NULL,
    from_state  TEXT NOT NULL DEFAULT '',
    to_state    TEXT NOT NULL DEFAULT '',
    actor       TEXT NOT NULL DEFAULT '',
    receipt     TEXT NOT NULL DEFAULT '',
    error       TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inbox_action_events
    ON inbox_result_action_events (action_id, created_at);

CREATE TABLE IF NOT EXISTS inbox_result_review_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    result_id   TEXT NOT NULL REFERENCES inbox_results(id) ON DELETE RESTRICT,
    from_state  TEXT NOT NULL,
    to_state    TEXT NOT NULL,
    actor       TEXT NOT NULL,
    reason      TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inbox_review_events
    ON inbox_result_review_events (result_id, created_at);

-- Focus proposal runs: triage and the bookmark proposer log one run per call here; their
-- proposals live in focus_proposals. Dry-run proposals never reach the Inbox; live ones become
-- cards through ``admit_focus_proposal``. Stable proposal ids refresh the same subject:
-- sha256(mode|area|identity_key)[:24].
CREATE TABLE IF NOT EXISTS focus_review_runs (
    id           INTEGER PRIMARY KEY,
    area         TEXT NOT NULL,
    mode         TEXT NOT NULL CHECK (mode IN ('dry_run', 'live')),
    window_start TEXT,
    window_end   TEXT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    status       TEXT NOT NULL CHECK (status IN ('running', 'ok', 'failed')),
    error        TEXT NOT NULL DEFAULT '',
    lead_ids     TEXT NOT NULL DEFAULT '[]',
    raw_output   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_focus_review_runs_area
    ON focus_review_runs (area, mode, started_at DESC);

CREATE TABLE IF NOT EXISTS focus_proposals (
    id                TEXT PRIMARY KEY,
    run_id            INTEGER NOT NULL,
    area              TEXT NOT NULL,
    mode              TEXT NOT NULL,
    identity_key      TEXT NOT NULL,
    title             TEXT NOT NULL,
    decision_question TEXT NOT NULL,
    project           TEXT NOT NULL DEFAULT '',
    -- change_md/why_fits/trial: an older card format, '' on newer rows.
    change_md         TEXT NOT NULL,
    why_fits          TEXT NOT NULL,
    evidence          TEXT NOT NULL,
    evidence_status   TEXT NOT NULL CHECK (evidence_status IN ('measured', 'claimed', 'unverified')),
    already_have      TEXT NOT NULL DEFAULT '',
    trial             TEXT NOT NULL,
    expires_on        TEXT,
    kind              TEXT NOT NULL DEFAULT '',
    what_it_is        TEXT NOT NULL DEFAULT '',
    proposal          TEXT NOT NULL DEFAULT '',
    source_item_ids   TEXT NOT NULL DEFAULT '[]',
    source_urls       TEXT NOT NULL DEFAULT '[]',
    inbox_result_id   TEXT,
    -- Triage's rank and read-only check question; other proposers leave medium / ''.
    importance        TEXT NOT NULL DEFAULT 'medium' CHECK (importance IN ('high', 'medium', 'low')),
    check_question    TEXT NOT NULL DEFAULT '',
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_focus_proposals_area
    ON focus_proposals (area, mode, updated_at DESC);

CREATE TABLE IF NOT EXISTS focus_save_verdicts (
    item_id     TEXT NOT NULL,
    area        TEXT NOT NULL,
    mode        TEXT NOT NULL,
    run_id      INTEGER NOT NULL,
    verdict     TEXT NOT NULL CHECK (
        verdict IN ('worth_trying', 'already_covered', 'reference', 'not_relevant', 'needs_more')
    ),
    reason      TEXT NOT NULL,
    proposal_id TEXT,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (item_id, area, mode)
);

-- Batch triage: one model call per run buckets every new item. A run's window starts at the
-- previous ok run's window_end; per-item buckets are written only for ok runs. carried_ids are
-- saves still waiting for their extraction, re-offered by the next run. general_json is the run's
-- General pushes (shadow or live).
CREATE TABLE IF NOT EXISTS triage_runs (
    id            INTEGER PRIMARY KEY,
    window_start  TEXT NOT NULL,
    window_end    TEXT NOT NULL,
    started_at    TEXT NOT NULL,
    finished_at   TEXT,
    status        TEXT NOT NULL CHECK (status IN ('running', 'ok', 'failed')),
    item_count    INTEGER NOT NULL DEFAULT 0,
    bucket_counts TEXT NOT NULL DEFAULT '{}',
    carried_ids   TEXT NOT NULL DEFAULT '[]',
    warnings      TEXT NOT NULL DEFAULT '[]',
    error         TEXT NOT NULL DEFAULT '',
    raw_output    TEXT NOT NULL DEFAULT '',
    general_json  TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_triage_runs_status ON triage_runs (status, window_end DESC);

CREATE TABLE IF NOT EXISTS triage_items (
    run_id     INTEGER NOT NULL,
    item_id    TEXT NOT NULL,
    bucket     TEXT NOT NULL CHECK (bucket IN ('urgent', 'proposal', 'worth_knowing', 'ignore')),
    group_key  TEXT NOT NULL,
    reason     TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, item_id)
);
CREATE INDEX IF NOT EXISTS idx_triage_items_bucket ON triage_items (bucket, run_id DESC);

-- Urgent Telegram pushes, claimed before sending. A claimed or failed row is never resent, and a
-- group whose items overlap an earlier push is not pushed again. ``home`` classifies the urgent
-- story; non-security home_state claims its mirror the same way ('' = no mirror).
CREATE TABLE IF NOT EXISTS triage_urgent_pushes (
    id         INTEGER PRIMARY KEY,
    run_id     INTEGER NOT NULL,
    group_key  TEXT NOT NULL,
    item_ids   TEXT NOT NULL,
    text       TEXT NOT NULL,
    state      TEXT NOT NULL CHECK (state IN ('claimed', 'sent', 'failed')),
    error      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    home       TEXT NOT NULL DEFAULT '',
    home_state TEXT NOT NULL DEFAULT ''
               CHECK (home_state IN ('', 'pending', 'claimed', 'sent', 'failed')),
    home_error TEXT NOT NULL DEFAULT ''
);

-- Read-only code checks on high-importance proposal cards (intel.code_check). One row per card,
-- claimed before the check runs, so a card is checked at most once ever; ``answer`` stays '' when
-- the check failed.
CREATE TABLE IF NOT EXISTS inbox_result_checks (
    result_id  TEXT PRIMARY KEY REFERENCES inbox_results(id) ON DELETE RESTRICT,
    project    TEXT NOT NULL,
    cli        TEXT NOT NULL,
    state      TEXT NOT NULL CHECK (state IN ('claimed', 'ok', 'failed')),
    answer     TEXT NOT NULL DEFAULT '',
    error      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_TABLE_DDL = {
    match.group(1): match.group(0)
    for match in re.finditer(r"CREATE TABLE IF NOT EXISTS (\w+) \(.*?\n\);", _SCHEMA, re.S)
}


def _stand_in_missing_tables(conn: sqlite3.Connection) -> None:
    """For a read-only open of a store an older version wrote: every table the schema has gained
    since becomes an empty TEMP table, so reads see no rows instead of failing. The pipeline's
    next writable open creates the real table."""
    present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    for name, ddl in _TABLE_DDL.items():
        if name not in present:
            conn.execute(ddl.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE", 1))


def _json_list(value: object) -> list[str]:
    """Decode a stored JSON string list; historical malformed values have no members."""
    try:
        values = json.loads(value) if isinstance(value, str) else []
    except json.JSONDecodeError:
        return []
    return [v for v in values if isinstance(v, str)] if isinstance(values, list) else []


def focus_proposal_id(mode: str, area: str, identity_key: str) -> str:
    """Stable identity shared by the review parser and persistence."""
    return hashlib.sha256(f"{mode}|{area}|{identity_key}".encode("utf-8")).hexdigest()[:24]


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


# Status lifecycle rank — a re-ingest must never regress an item (e.g. delivered -> scored).
_STATUS_RANK = {
    "failed": 0,
    "raw": 0,
    "scored": 1,
    "enriched": 1,
    "routed": 2,
    "delivered": 3,
    "actioned": 4,
    "dismissed": 4,
}


def _merge_preserving_downstream(incoming: IntelItem, prev: IntelItem) -> None:
    """Mutate ``incoming`` so a re-ingest keeps downstream-owned state from ``prev``.

    Source adapters own only source fields (title/url/text/…); the scorer and delivery own
    scores (relevance_to_me), status, route, and the reason. Without this merge, re-fetching
    an item clobbers its personalized score + 'delivered' flag, so it gets re-posted.
    """
    incoming.scores = {**incoming.scores, **prev.scores}  # keep relevance_to_me
    if _STATUS_RANK.get(prev.status, 0) > _STATUS_RANK.get(incoming.status, 0):
        incoming.status = prev.status  # never regress lifecycle
    incoming.provenance = {
        **incoming.provenance,
        **prev.provenance,
    }  # keep relevance_reason
    # Enrichment: INCOMING wins per key — adapters/enrichers own what they emit, so a freshly
    # computed `scraped=True` must stick (prev-wins would freeze the flag at False → infinite
    # re-scrape). Downstream-only keys written post-ingest (`condensed`, sync markers) still
    # survive a source re-ingest because the fresh payload simply doesn't carry those keys.
    incoming.enrichment = {**prev.enrichment, **incoming.enrichment}
    incoming.route = sorted(set(incoming.route) | set(prev.route))


def _hydrated(row: sqlite3.Row) -> IntelItem:
    """Rebuild an item from its ``payload``, overlaying the COLUMN-owned ``first_seen_at``.

    The column is the single source of truth for first sight: the upsert writes it once and never
    updates it, and ``IntelItem.to_dict`` keeps it out of the payload so no re-serialisation can
    shadow it with a stale value. Rows written before the field existed simply have no payload copy
    to read, which is the other half of why this overlay — not the payload — is the read path.
    """
    item = IntelItem.from_dict(json.loads(row["payload"]))
    if "first_seen_at" in row.keys():
        item.first_seen_at = _as_datetime(row["first_seen_at"])
    return item


def _as_datetime(value: object) -> Optional[datetime]:
    """A stored timestamp string -> aware UTC datetime; None when absent or unparseable.

    Tolerates the two shapes this store has carried (ISO 'T' and the SQLite space-separated form)
    and reads a naive stamp as UTC, which is what every writer here produces.
    """
    if isinstance(value, datetime):
        stamp = value
    elif isinstance(value, str) and value.strip():
        try:
            stamp = datetime.fromisoformat(value.strip().replace(" ", "T", 1))
        except ValueError:
            return None
    else:
        return None
    return stamp.replace(tzinfo=timezone.utc) if stamp.tzinfo is None else stamp


def _story_ids(row: sqlite3.Row) -> frozenset[str]:
    """Story keys of a result's primary item: for X, ``intel.stories`` keys plus the stored ingest
    story id, so a post, its quotes, replies and retweets yield one repo note. Other sources (and
    results without a primary item) are their own story."""
    item_id = str(row["item_id"] or "")
    if not item_id.startswith("x-"):
        return frozenset({item_id or str(row["result_id"])})
    try:
        thread = json.loads(row["thread"]) if row["thread"] else None
    except (TypeError, json.JSONDecodeError):
        thread = None
    keys = set(x_story_keys(row["native_id"], thread))
    if row["story_id"]:
        keys.add(str(row["story_id"]))
    return frozenset(keys or {item_id})


def _validate_analysis_context(*, review_state: str, source_intent: str) -> None:
    """Reject values that the final Inbox/evidence tables cannot store."""
    if review_state not in RESULT_REVIEW_STATES:
        raise sqlite3.IntegrityError(f"invalid result review state: {review_state}")
    if source_intent not in SOURCE_INTENTS:
        raise sqlite3.IntegrityError(f"invalid source intent: {source_intent}")


def _validated_analysis_outcome(
    drafts: Iterable[InboxResultDraft],
    no_result_reason: str,
) -> tuple[list[InboxResultDraft], str]:
    """Normalize and validate the exactly-one-route contract before any write."""
    normalized_drafts = list(drafts)
    if not isinstance(no_result_reason, str):
        raise ValueError("no_result_reason must be a string")
    normalized_reason = no_result_reason.strip()
    if bool(normalized_drafts) == bool(normalized_reason):
        raise ValueError("analysis must contain exactly one of decisions or no_result_reason")
    for index, draft in enumerate(normalized_drafts, start=1):
        for field in (
            "domain",
            "subject_identity",
            "title",
            "body",
            "claim_text",
            "suggested_destination",
            "install_target",
        ):
            if not isinstance(getattr(draft, field), str):
                raise sqlite3.IntegrityError(
                    f"result draft {index} has non-text {field}"
                )
        for field, value, allowed in (
            ("category", draft.category, RESULT_CATEGORIES),
            ("importance", draft.importance, IMPORTANCE_LEVELS),
            ("result_kind", draft.result_kind, RESULT_KINDS),
            ("route_mode", draft.route_mode, RESULT_ROUTE_MODES),
            ("claim_status", draft.claim_status, CLAIM_STATUSES),
        ):
            if value not in allowed:
                raise sqlite3.IntegrityError(
                    f"result draft {index} has invalid {field}: {value}"
                )
        try:
            question = validate_decision_question(draft.decision_question)
            reason = validate_admission_reason(draft.admission_reason)
        except ValueError as exc:
            raise ValueError(f"result draft {index} is invalid: {exc}") from exc
        draft.decision_question = question
        draft.admission_reason = reason
    return normalized_drafts, normalized_reason


def _serialized_analysis_outcome(
    drafts: list[InboxResultDraft],
    no_result_reason: str,
    *,
    review_state: str,
    focus_areas: Optional[Iterable[str]] = None,
    focus_lead: str = "",
    item_verdict: str = "",
) -> str:
    """Return one stable JSON representation of a validated structured outcome."""
    return json.dumps(
        {
            "drafts": [asdict(draft) for draft in drafts],
            "no_result_reason": no_result_reason,
            "review_state": review_state,
            "focus_areas": _focus_area_keys(focus_areas),
            "focus_classified": focus_areas is not None,
            "focus_lead": focus_lead,
            "item_verdict": item_verdict,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _focus_area_keys(values: object) -> list[str]:
    """Distinct non-blank focus keys in order; registry validation happens in the parser."""
    if isinstance(values, str) or not isinstance(values, Iterable):
        return []
    keys: list[str] = []
    for value in values:
        key = value.strip() if isinstance(value, str) else ""
        if key and key not in keys:
            keys.append(key)
    return keys


def _deserialized_analysis_outcome(payload: str) -> dict[str, Any]:
    """Rebuild the typed arguments used by ``record_item_analysis``."""
    raw = json.loads(payload)
    if not isinstance(raw, dict) or not isinstance(raw.get("drafts"), list):
        raise ValueError("pending analysis payload is not an outcome object")
    return {
        "drafts": [InboxResultDraft(**draft) for draft in raw["drafts"]],
        "no_result_reason": raw.get("no_result_reason", ""),
        "review_state": raw.get("review_state", "new"),
        "focus_areas": (
            _focus_area_keys(raw.get("focus_areas")) if raw.get("focus_classified") else None
        ),
        "focus_lead": raw.get("focus_lead", ""),
        "item_verdict": raw.get("item_verdict", ""),
    }


class ItemStore:
    """Thin, synchronous SQLite store. One instance per process is fine."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        check_same_thread: bool = True,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        # ``read_only`` opens the db with the sqlite ``mode=ro`` URI so the OS/engine rejects ANY
        # write — the correct-by-construction guarantee for render-on-demand consumers like
        # scripts/intel_queue.py and the review UI. A ro connection cannot run the schema DDL, so
        # it skips it; a table an older store lacks reads as empty (``_stand_in_missing_tables``).
        # Never for :memory:.
        if read_only:
            self._conn = sqlite3.connect(
                f"file:{self.db_path}?mode=ro",
                uri=True,
                check_same_thread=check_same_thread,
            )
            self._conn.row_factory = sqlite3.Row
            self._conn.create_function("model_input_allowed", 2, model_input_allowed, deterministic=True)
            _stand_in_missing_tables(self._conn)
            return
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # The dashboard runs serve_forever in its own thread but handles requests sequentially
        # (single-threaded access), so it opens the store with check_same_thread=False. Default keeps
        # the standard thread guard for the collect/analysis runners.
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=check_same_thread
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.create_function("model_input_allowed", 2, model_input_allowed, deterministic=True)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # --- items ---------------------------------------------------------------

    def upsert_item(self, item: IntelItem) -> bool:
        """Insert or update one item. Returns True if newly inserted, False if updated.

        Idempotent on ``id`` (= hash of source + native_id), so re-fetching the same
        source item updates it in place.

        ``first_seen_at`` is SET ONCE: an existing row's column always wins, and the column is
        deliberately absent from the ``DO UPDATE SET`` list above — that is the only reason age
        windows can trust it while ``captured_at`` moves on every re-fetch. On a FIRST insert an
        explicitly supplied ``item.first_seen_at`` is honoured (re-inserting a row read out of the
        store, or a backfill that knows the real first sight); ingest adapters never set it, so they
        get ``now``. The resolved value is written back onto ``item`` so an in-memory caller sees
        what the store holds — it never reaches the payload.
        """
        now = _iso(utcnow())
        with self._tx() as conn:
            existing = conn.execute(
                "SELECT first_seen_at, payload FROM items WHERE id = ?", (item.id,)
            ).fetchone()
            is_new = existing is None
            first_seen = (
                existing["first_seen_at"]
                if existing
                else (_iso(item.first_seen_at) or now)
            )
            if existing is not None:
                _merge_preserving_downstream(
                    item, IntelItem.from_dict(json.loads(existing["payload"]))
                )
            item.first_seen_at = _as_datetime(first_seen)
            payload = item.to_json()  # serialize AFTER merge
            conn.execute(
                """
                INSERT INTO items (
                    id, source, source_kind, native_id, dedupe_key, title, url,
                    canonical_url, author, status, captured_at, published_at,
                    payload, first_seen_at, updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    source_kind = excluded.source_kind,
                    native_id   = excluded.native_id,
                    dedupe_key  = excluded.dedupe_key,
                    title       = excluded.title,
                    url         = excluded.url,
                    canonical_url = excluded.canonical_url,
                    author      = excluded.author,
                    status      = excluded.status,
                    captured_at = excluded.captured_at,
                    published_at = excluded.published_at,
                    payload     = excluded.payload,
                    updated_at  = excluded.updated_at
                """,
                (
                    item.id,
                    item.source,
                    item.source_kind,
                    item.native_id,
                    item.dedupe_key,
                    item.title,
                    item.url,
                    item.canonical_url,
                    item.author,
                    item.status,
                    _iso(item.captured_at),
                    _iso(item.published_at),
                    payload,
                    first_seen,
                    now,
                ),
            )
        return is_new

    def set_collections_checked(self, item_id: str, verdict: Any) -> bool:
        """Replace only the stored collection verdict without running the ingest merge."""
        now = _iso(utcnow())
        with self._tx() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload FROM items WHERE id = ?", (item_id,)
            ).fetchone()
            if row is None:
                return False

            current_payload = row["payload"]
            item = IntelItem.from_dict(json.loads(current_payload))
            item.provenance["collections_checked"] = verdict
            updated_payload = item.to_json()
            cursor = conn.execute(
                "UPDATE items SET payload = ?, updated_at = ? "
                "WHERE id = ? AND payload = ?",
                (updated_payload, now, item_id, current_payload),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"item {item_id!r} changed while its collection verdict was updated"
                )
        return True


    def upsert_many(self, items: Iterable[IntelItem]) -> tuple[int, int]:
        """Upsert a batch. Returns (new_count, updated_count)."""
        new = updated = 0
        for it in items:
            if self.upsert_item(it):
                new += 1
            else:
                updated += 1
        return new, updated

    def get_item(self, item_id: str, *, for_model: bool = False) -> Optional[IntelItem]:
        eligibility = f" AND {_MODEL_ITEM_SQL}" if for_model else ""
        row = self._conn.execute(
            f"SELECT payload, first_seen_at FROM items i WHERE id = ?{eligibility}", (item_id,)
        ).fetchone()
        return _hydrated(row) if row else None

    def get_items_batch(self, ids: Iterable[str], *, for_model: bool = False) -> list[IntelItem]:
        """Fetch many items in ONE query (fixes the per-row get_item N+1 in list views).
        Order follows the input ids; missing ids are silently skipped."""
        id_list = [i for i in ids if i]
        if not id_list:
            return []
        ph = ",".join("?" * len(id_list))
        eligibility = f" AND {_MODEL_ITEM_SQL}" if for_model else ""
        rows = self._conn.execute(
            f"SELECT id, payload, first_seen_at FROM items i WHERE id IN ({ph}){eligibility}",
            tuple(id_list),
        ).fetchall()
        by_id = {r["id"]: _hydrated(r) for r in rows}
        return [by_id[i] for i in id_list if i in by_id]

    def list_items(
        self,
        *,
        status: Optional[str] = None,
        source: Optional[str] = None,
        source_kind: Optional[str] = None,
        limit: int = 100,
        for_model: bool = False,
    ) -> list[IntelItem]:
        clauses, params = [], []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if source:
            clauses.append("source = ?")
            params.append(source)
        if source_kind:
            clauses.append("source_kind = ?")
            params.append(source_kind)
        if for_model:
            clauses.append(_MODEL_ITEM_SQL)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(limit)
        rows = self._conn.execute(
            f"SELECT payload, first_seen_at FROM items i{where} ORDER BY captured_at DESC LIMIT ?",
            params,
        ).fetchall()
        return [_hydrated(r) for r in rows]

    def count_items(self) -> int:
        return self._conn.execute("SELECT COUNT(*) AS n FROM items").fetchone()["n"]

    def item_ids_with_attempts(self, key: str, at_least: int) -> set[str]:
        """Ids of items whose ``enrichment[key]`` failure counter has reached ``at_least``."""
        rows = self._conn.execute(
            "SELECT id FROM items WHERE CAST(json_extract(payload, ?) AS INTEGER) >= ?",
            (f"$.enrichment.{key}", at_least),
        ).fetchall()
        return {row["id"] for row in rows}

    def latest_ingest_by_lane(self) -> dict[str, str]:
        """Newest ``first_seen_at`` per ``source_kind`` — backs the lane health/staleness checks."""
        rows = self._conn.execute(
            "SELECT source_kind, MAX(first_seen_at) AS latest FROM items GROUP BY source_kind"
        ).fetchall()
        return {r["source_kind"]: r["latest"] for r in rows if r["latest"]}

    def items_seen_since(self, source: str, since_iso: str) -> int:
        """Count items first seen for ``source`` at/after ``since_iso`` (backs lane daily caps)."""
        return self._conn.execute(
            "SELECT COUNT(*) AS n FROM items WHERE source = ? AND first_seen_at >= ?",
            (source, since_iso),
        ).fetchone()["n"]

    def items_seen_since_kind(self, source_kind: str, since_iso: str) -> int:
        """Count items first seen for a whole ``source_kind`` at/after ``since_iso`` — backs a GLOBAL
        cross-lane daily cap (e.g. all X lists sharing one budget, not one cap per list)."""
        return self._conn.execute(
            "SELECT COUNT(*) AS n FROM items WHERE source_kind = ? AND first_seen_at >= ?",
            (source_kind, since_iso),
        ).fetchone()["n"]

    def max_native_id(self, source: str) -> Optional[str]:
        """Highest numeric ``native_id`` stored for ``source`` (backs X ``since_id`` deltas).

        Tweet ids are monotonic snowflake integers, so the max is the newest post we already
        hold; passing it as ``since_id`` makes X return only genuinely-new posts. Returns None
        when the lane is empty (first run — fetch a normal page). CASTs to INTEGER so 19-digit
        ids compare numerically, not lexically."""
        row = self._conn.execute(
            "SELECT MAX(CAST(native_id AS INTEGER)) AS m FROM items WHERE source = ?",
            (source,),
        ).fetchone()
        return str(row["m"]) if row and row["m"] is not None else None

    def max_published_at(self, source: str) -> Optional[str]:
        """Newest ``published_at`` stored for ``source`` (backs time-bounded incremental fetches).

        The twitterapi.io list endpoint bounds by ``sinceTime`` (Unix seconds), not ``since_id``, so
        ``max_native_id`` cannot serve it. Returns None when the lane is empty — callers must then
        fall back to a normal page rather than fetching from epoch. Rows with a NULL
        ``published_at`` are ignored, so a lane that has only undated rows reads as empty and is
        bootstrapped rather than silently pinned to an ancient watermark."""
        row = self._conn.execute(
            "SELECT MAX(published_at) AS m FROM items "
            "WHERE source = ? AND published_at IS NOT NULL AND published_at != ''",
            (source,),
        ).fetchone()
        return str(row["m"]) if row and row["m"] is not None else None

    def x_list_checkpoint(self, source: str) -> Optional[dict[str, Any]]:
        """Read a list's durable window; completion means completed_until == until_time."""
        row = self._conn.execute(
            "SELECT * FROM x_list_checkpoints WHERE source = ?", (source,)
        ).fetchone()
        if row is None:
            return None
        checkpoint = dict(row)
        checkpoint["cursor_history"] = json.loads(checkpoint["cursor_history"])
        return checkpoint

    def save_x_list_checkpoint(
        self, source: str, *, since_time: int, until_time: int,
        cursor: Optional[str], completed_until: Optional[int], cursor_history: list[str],
    ) -> None:
        """Commit only after a whole page has been stored (or before its first request).

        Item upserts commit independently. A crash before this transaction replays the page;
        a crash after it cannot skip any of that page's items.
        """
        with self._tx() as conn:
            conn.execute(
                """INSERT INTO x_list_checkpoints
                   (source, since_time, until_time, cursor, completed_until, cursor_history)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(source) DO UPDATE SET
                     since_time=excluded.since_time, until_time=excluded.until_time,
                     cursor=excluded.cursor, completed_until=excluded.completed_until,
                     cursor_history=excluded.cursor_history""",
                (source, since_time, until_time, cursor, completed_until,
                 json.dumps(cursor_history)),
            )

    def inbox_analysis_state(self) -> dict[str, dict[str, Any]]:
        """Return every final or staged item id in the shape candidate selection consumes."""
        rows = self._conn.execute(
            "SELECT item_id, status, result_ids, no_result_reason "
            "FROM inbox_item_analyses"
        ).fetchall()
        state: dict[str, dict[str, Any]] = {}
        for row in rows:
            try:
                result_ids = json.loads(row["result_ids"] or "[]")
            except (TypeError, json.JSONDecodeError):
                result_ids = []
            state[row["item_id"]] = {
                "status": row["status"],
                "result_ids": result_ids if isinstance(result_ids, list) else [],
                "no_result_reason": row["no_result_reason"] or "",
            }
        for row in self._conn.execute("SELECT item_id FROM pending_item_analyses"):
            state.setdefault(
                row["item_id"],
                {
                    "status": "pending",
                    "result_ids": [],
                    "no_result_reason": "",
                },
            )
        return state

    def stage_item_analysis(
        self,
        item_id: str,
        batch_id: str,
        pick_rank: int,
        brief_md: str,
        drafts: Iterable[InboxResultDraft],
        *,
        brief_kind: str,
        source_intent: str,
        no_result_reason: str = "",
        review_state: str = "new",
        focus_areas: Optional[Iterable[str]] = None,
        focus_lead: str = "",
        item_verdict: str = "",
    ) -> None:
        """Atomically persist a brief and validated outcome without consolidating it yet.

        ``focus_areas`` are the model-assigned Focus keys, written to the ledger on materialize.
        """
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("batch_id must be a non-empty string")
        if not isinstance(pick_rank, int) or isinstance(pick_rank, bool) or pick_rank < 0:
            raise ValueError("pick_rank must be a non-negative integer")
        _validate_analysis_context(
            review_state=review_state,
            source_intent=source_intent,
        )
        drafts, no_result_reason = _validated_analysis_outcome(drafts, no_result_reason)
        payload = _serialized_analysis_outcome(
            drafts,
            no_result_reason,
            review_state=review_state,
            focus_areas=focus_areas,
            focus_lead=focus_lead,
            item_verdict=item_verdict,
        )
        now = _iso(utcnow())
        with self._tx() as conn:
            if (
                conn.execute("SELECT 1 FROM items WHERE id = ?", (item_id,)).fetchone()
                is None
            ):
                raise KeyError(f"unknown item: {item_id}")
            conn.execute(
                "INSERT INTO briefs (item_id, kind, brief_md, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(item_id) DO UPDATE SET kind = excluded.kind, "
                "brief_md = excluded.brief_md",
                (item_id, brief_kind, brief_md, now),
            )
            conn.execute(
                "INSERT INTO pending_item_analyses "
                "(item_id, batch_id, pick_rank, brief_md, brief_kind, source_intent, "
                "outcome_payload, recorded_at) VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(item_id) DO UPDATE SET batch_id = excluded.batch_id, "
                "pick_rank = excluded.pick_rank, brief_md = excluded.brief_md, "
                "brief_kind = excluded.brief_kind, source_intent = excluded.source_intent, "
                "outcome_payload = excluded.outcome_payload, recorded_at = excluded.recorded_at",
                (
                    item_id,
                    batch_id.strip(),
                    pick_rank,
                    brief_md,
                    brief_kind,
                    source_intent,
                    payload,
                    now,
                ),
            )

    def list_pending_item_analyses(
        self, *, batch_id: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """List staged outcomes in batch-start then original-pick order."""
        where = " WHERE batch_id = ?" if batch_id is not None else ""
        params = (batch_id,) if batch_id is not None else ()
        rows = self._conn.execute(
            "SELECT item_id, batch_id, pick_rank, brief_md, brief_kind, source_intent, "
            f"outcome_payload, recorded_at FROM pending_item_analyses{where} "
            "ORDER BY batch_id, pick_rank, item_id",
            params,
        ).fetchall()
        pending = []
        for row in rows:
            outcome = _deserialized_analysis_outcome(row["outcome_payload"])
            pending.append({**dict(row), **outcome})
        return pending

    def materialize_pending_item_analysis(
        self, item_id: str
    ) -> Optional[dict[str, Any]]:
        """Consolidate one staged outcome and remove it in the same transaction."""
        with self._tx() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT item_id, brief_md, brief_kind, source_intent, outcome_payload "
                "FROM pending_item_analyses WHERE item_id = ?",
                (item_id,),
            ).fetchone()
            if row is None:
                return None
            outcome = _deserialized_analysis_outcome(row["outcome_payload"])
            # Recover old staged bookmark reads without admitting their pre-editorial drafts.
            from .bookmark_proposals import DEFERRED_REASON, defer_bookmark_proposals

            item = self.get_item(item_id)
            if item is not None and defer_bookmark_proposals(item.source_kind) and outcome["drafts"]:
                outcome["drafts"] = []
                outcome["no_result_reason"] = DEFERRED_REASON
            recorded = self._record_item_analysis(
                row["item_id"],
                row["brief_md"],
                outcome["drafts"],
                brief_kind=row["brief_kind"],
                source_intent=row["source_intent"],
                no_result_reason=outcome["no_result_reason"],
                review_state=outcome["review_state"],
                focus_areas=outcome["focus_areas"],
                focus_lead=outcome["focus_lead"],
                item_verdict=outcome["item_verdict"],
                _conn=conn,
            )
            deleted = conn.execute(
                "DELETE FROM pending_item_analyses WHERE item_id = ?", (item_id,)
            )
            if deleted.rowcount != 1:
                raise RuntimeError(f"pending analysis disappeared for {item_id}")
            return recorded

    # --- Inbox results (live review model) -----------------------------------

    def record_item_analysis(
        self,
        item_id: str,
        brief_md: str,
        drafts: Iterable[InboxResultDraft],
        *,
        brief_kind: str,
        source_intent: str,
        no_result_reason: str = "",
        review_state: str = "new",
        focus_areas: Optional[Iterable[str]] = None,
        focus_lead: str = "",
        item_verdict: str = "",
    ) -> dict[str, Any]:
        """Persist one successful brief and exactly one selected outcome atomically."""
        return self._record_item_analysis(
            item_id,
            brief_md,
            drafts,
            brief_kind=brief_kind,
            source_intent=source_intent,
            no_result_reason=no_result_reason,
            review_state=review_state,
            focus_areas=focus_areas,
            focus_lead=focus_lead,
            item_verdict=item_verdict,
        )

    @staticmethod
    def _has_operator_decision(conn: sqlite3.Connection, result_id: str) -> bool:
        return conn.execute(
            "SELECT 1 FROM inbox_result_review_events WHERE result_id = ? "
            "AND actor != 'classifier' UNION ALL "
            "SELECT 1 FROM inbox_result_action_events e "
            "JOIN inbox_result_actions a ON a.id = e.action_id "
            "WHERE a.result_id = ? AND e.actor != 'classifier' LIMIT 1",
            (result_id, result_id),
        ).fetchone() is not None

    def _reconcile_source_evidence(
        self, conn: sqlite3.Connection, item_id: str, result_ids: list[str], now: str,
    ) -> None:
        """Detach only this source's withdrawn support; keep decisions and receipts intact."""
        for result_id in result_ids:
            primary = conn.execute(
                "SELECT id FROM inbox_result_evidence WHERE result_id = ? "
                "ORDER BY evidence_role = 'primary' DESC, id LIMIT 1", (result_id,),
            ).fetchone()
            if primary is not None:
                conn.execute(
                    "UPDATE inbox_result_evidence SET evidence_role = 'primary' WHERE id = ?",
                    (primary["id"],),
                )
        # Focus cards cite their sources through the proposal, not this item's analysis.
        old = conn.execute(
            "SELECT result_id FROM inbox_result_evidence WHERE item_id = ? AND result_id NOT IN "
            "(SELECT inbox_result_id FROM focus_proposals WHERE inbox_result_id IS NOT NULL)",
            (item_id,),
        ).fetchall()
        for row in old:
            result_id = row["result_id"]
            if result_id in result_ids:
                continue
            conn.execute(
                "INSERT OR IGNORE INTO inbox_result_evidence_history "
                "(evidence_id, result_id, item_id, evidence_role, source_intent, "
                "claim_status, claim_text, created_at, detached_at) "
                "SELECT id, result_id, item_id, evidence_role, source_intent, "
                "claim_status, claim_text, created_at, ? FROM inbox_result_evidence "
                "WHERE result_id = ? AND item_id = ?", (now, result_id, item_id),
            )
            conn.execute(
                "DELETE FROM inbox_result_evidence WHERE result_id = ? AND item_id = ?",
                (result_id, item_id),
            )
            remaining = conn.execute(
                "SELECT id FROM inbox_result_evidence WHERE result_id = ? "
                "ORDER BY evidence_role = 'primary' DESC, id LIMIT 1", (result_id,),
            ).fetchone()
            if remaining is not None:
                conn.execute(
                    "UPDATE inbox_result_evidence SET evidence_role = 'primary' WHERE id = ?",
                    (remaining["id"],),
                )
            elif self._has_operator_decision(conn, result_id):
                conn.execute(
                    "UPDATE inbox_results SET route_mode = 'manual', updated_at = ? WHERE id = ?",
                    (now, result_id),
                )
            else:
                conn.execute(
                    "UPDATE inbox_results SET archived_at = COALESCE(archived_at, ?), "
                    "archived_reason = COALESCE(archived_reason, 'analysis-replaced'), "
                    "updated_at = ? WHERE id = ?", (now, now, result_id),
                )

    def _record_item_analysis(
        self,
        item_id: str,
        brief_md: str,
        drafts: Iterable[InboxResultDraft],
        *,
        brief_kind: str,
        source_intent: str,
        no_result_reason: str = "",
        review_state: str = "new",
        focus_areas: Optional[Iterable[str]] = None,
        focus_lead: str = "",
        item_verdict: str = "",
        _conn: Optional[sqlite3.Connection] = None,
    ) -> dict[str, Any]:
        """Persist one successful brief and exactly one selected outcome atomically.

        Exact subject matches attach evidence, and an explicit update creates a child result when
        a parent exists.
        """
        _validate_analysis_context(
            review_state=review_state,
            source_intent=source_intent,
        )
        drafts, no_result_reason = _validated_analysis_outcome(drafts, no_result_reason)
        now = _iso(utcnow())
        created = attached = updates = reopened = 0
        result_ids: list[str] = []
        transaction = self._tx() if _conn is None else nullcontext(_conn)
        with transaction as conn:
            if (
                conn.execute("SELECT 1 FROM items WHERE id = ?", (item_id,)).fetchone()
                is None
            ):
                raise KeyError(f"unknown item: {item_id}")
            previous = conn.execute(
                "SELECT status, result_ids, no_result_reason "
                "FROM inbox_item_analyses WHERE item_id = ?",
                (item_id,),
            ).fetchone()
            if previous is not None and previous["status"] == "analysed":
                try:
                    previous_result_ids = json.loads(previous["result_ids"] or "[]")
                except (TypeError, json.JSONDecodeError):
                    previous_result_ids = []
                previous_route = (
                    "decisions"
                    if isinstance(previous_result_ids, list) and previous_result_ids
                    else ("no_result" if previous["no_result_reason"] else "")
                )
                incoming_route = "decisions" if drafts else "no_result"
                if previous_route and previous_route != incoming_route:
                    raise ValueError(
                        f"item {item_id} already has a {previous_route} analysis outcome"
                    )
            conn.execute(
                "INSERT INTO briefs (item_id, kind, brief_md, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(item_id) DO UPDATE SET kind = excluded.kind, "
                "brief_md = excluded.brief_md",
                (item_id, brief_kind, brief_md, now),
            )
            for draft in drafts:
                existing = conn.execute(
                    "SELECT r.id FROM inbox_results r "
                    "JOIN inbox_result_evidence e ON e.result_id = r.id "
                    "WHERE e.item_id = ? AND r.canonical_key = ? "
                    "ORDER BY r.created_at DESC, r.id DESC LIMIT 1",
                    (item_id, draft.canonical_key),
                ).fetchone()
                if existing is not None:
                    conn.execute(
                        "UPDATE inbox_results SET decision_question = CASE "
                        "WHEN inbox_admission = 'reference' OR TRIM(decision_question) = '' "
                        "THEN ? ELSE decision_question END, admission_reason = CASE "
                        "WHEN TRIM(admission_reason) = '' THEN ? ELSE admission_reason END, "
                        "inbox_admission = 'decision' WHERE id = ?",
                        (
                            draft.decision_question,
                            draft.admission_reason,
                            existing["id"],
                        ),
                    )
                    result_ids.append(existing["id"])
                    continue
                latest = conn.execute(
                    "SELECT id, review_state, dismiss_reason, "
                    "archived_at FROM inbox_results WHERE canonical_key = ? "
                    "ORDER BY created_at DESC, id DESC LIMIT 1",
                    (draft.canonical_key,),
                ).fetchone()
                parent_id = (
                    latest["id"] if latest and draft.result_kind == "update" else ""
                )
                create_kind = "update" if parent_id else "new"
                if latest and create_kind == "new":
                    result_id = latest["id"]
                    cur = conn.execute(
                        "INSERT OR IGNORE INTO inbox_result_evidence "
                        "(result_id, item_id, evidence_role, source_intent, claim_status, "
                        "claim_text, created_at) VALUES (?,?,?,?,?,?,?)",
                        (
                            result_id,
                            item_id,
                            "supporting",
                            source_intent,
                            draft.claim_status,
                            draft.claim_text,
                            now,
                        ),
                    )
                    conn.execute(
                        "UPDATE inbox_results SET decision_question = CASE "
                        "WHEN inbox_admission = 'reference' OR TRIM(decision_question) = '' "
                        "THEN ? ELSE decision_question END, admission_reason = CASE "
                        "WHEN TRIM(admission_reason) = '' THEN ? ELSE admission_reason END, "
                        "inbox_admission = 'decision' WHERE id = ?",
                        (draft.decision_question, draft.admission_reason, result_id),
                    )
                    newly_attached = cur.rowcount > 0
                    attached += int(newly_attached)
                    next_state = latest["review_state"]
                    # A genuinely new source resurfaces a dismissed or seen card: dismissal
                    # closes that card, not the subject. A deliberate save also reopens a dismissed
                    # card. Archived history never reopens.
                    saved_reopen = (
                        source_intent == "saved_by_operator" and next_state == "dismissed"
                    )
                    fresh_reopen = (
                        next_state in ("dismissed", "seen")
                        and conn.execute(
                            f"SELECT 1 FROM inbox_results r WHERE r.id = ? AND {INBOX_ACTIVE_SQL}",
                            (result_id,),
                        ).fetchone()
                        is not None
                    )
                    if (
                        newly_attached
                        and latest["archived_at"] is None
                        and (saved_reopen or fresh_reopen)
                    ):
                        reason = (
                            "deliberate save supplied new intent evidence"
                            if saved_reopen
                            else f"new source: {item_id}"
                        )
                        if next_state == "dismissed":
                            reason += (
                                "; previously dismissed: "
                                f"{latest['dismiss_reason'] or 'no reason given'}"
                            )
                        # The refreshed decision comes from this source. Earlier evidence
                        # stays, but deep-read, Keep, and Send act on the current brief.
                        self._refresh_inbox_result(
                            conn, result_id, draft,
                            primary_item_id=item_id, reason=reason, now=now,
                        )
                        reopened += 1
                        next_state = "new"
                    result_ids.append(result_id)
                    continue

                result_id = make_inbox_result_id(
                    item_id,
                    draft.canonical_key,
                    result_kind=create_kind,
                    updates_result_id=parent_id,
                )
                conn.execute(
                    """
                    INSERT INTO inbox_results (
                        id, canonical_key, category, domain, subject_identity, title, body,
                        decision_question, admission_reason, inbox_admission, importance,
                        result_kind, updates_result_id, route_mode, suggested_destination,
                        install_target, review_state, missing_details, dismiss_reason,
                        created_at, updated_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        result_id,
                        draft.canonical_key,
                        draft.category,
                        draft.domain,
                        draft.subject_identity,
                        draft.title,
                        draft.body,
                        draft.decision_question,
                        draft.admission_reason,
                        "decision",
                        draft.importance,
                        create_kind,
                        parent_id or None,
                        draft.route_mode,
                        draft.suggested_destination,
                        draft.install_target,
                        review_state,
                        json.dumps(draft.missing_details or [], ensure_ascii=False),
                        "",
                        now,
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO inbox_result_evidence "
                    "(result_id, item_id, evidence_role, source_intent, claim_status, "
                    "claim_text, created_at) VALUES (?,?,?,?,?,?,?)",
                    (
                        result_id,
                        item_id,
                        "primary",
                        source_intent,
                        draft.claim_status,
                        draft.claim_text,
                        now,
                    ),
                )
                created += 1
                updates += int(create_kind == "update")
                result_ids.append(result_id)
            if not drafts and source_intent == "saved_by_operator":
                conn.execute(
                    "UPDATE items SET reference_at = COALESCE(reference_at, ?), "
                    "reference_note = CASE WHEN reference_note = '' THEN ? ELSE reference_note END "
                    "WHERE id = ?",
                    (now, AUTO_KEEP_NOTE, item_id),
                )
            conn.execute(
                "INSERT INTO inbox_item_analyses "
                "(item_id, status, result_ids, no_result_reason, recorded_at, "
                "focus_areas, focus_classified, focus_lead, item_verdict) "
                "VALUES (?, 'analysed', ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(item_id) DO UPDATE SET status = 'analysed', "
                "result_ids = excluded.result_ids, "
                "no_result_reason = excluded.no_result_reason, "
                "recorded_at = excluded.recorded_at, focus_areas = excluded.focus_areas, "
                "focus_classified = excluded.focus_classified, focus_lead = excluded.focus_lead, "
                "item_verdict = excluded.item_verdict",
                (
                    item_id,
                    json.dumps(result_ids, ensure_ascii=False),
                    no_result_reason,
                    now,
                    json.dumps(_focus_area_keys(focus_areas), ensure_ascii=False),
                    int(focus_areas is not None),
                    focus_lead,
                    item_verdict,
                ),
            )
        return {
            "created": created,
            "attached": attached,
            "updates": updates,
            "reopened": reopened,
            "result_ids": result_ids,
            "no_result_reason": no_result_reason,
        }

    def inbox_last_analysis_summary(self) -> Optional[dict[str, Any]]:
        """Counts from the latest analysis cohort.

        ``inbox_item_analyses`` has one row per analysed item, stamped when its staged outcome
        materializes. The newest stamp anchors the lookback window used to group recent rows
        into an analysis cohort.
        """
        row = self._conn.execute(
            "WITH latest AS ("
            "  SELECT MAX(a.recorded_at) AS finished_at, "
            "  strftime('%Y-%m-%dT%H:%M:%S', MAX(a.recorded_at), '-70 minutes') AS started_at "
            "  FROM inbox_item_analyses a JOIN items i ON i.id = a.item_id "
            "  WHERE a.status = 'analysed'"
            ") "
            "SELECT latest.finished_at, "
            "  (SELECT COUNT(*) FROM inbox_item_analyses a "
            "   JOIN items i ON i.id = a.item_id "
            "   WHERE a.status = 'analysed' "
            "   AND a.recorded_at >= latest.started_at "
            "   AND a.recorded_at <= latest.finished_at) AS analysed, "
            "  (SELECT COUNT(*) FROM inbox_results r "
            "   WHERE r.created_at >= latest.started_at "
            "   AND r.created_at <= latest.finished_at) AS results, "
            "  (SELECT COUNT(*) FROM inbox_results r "
            f"   WHERE ({INBOX_ACTIVE_SQL}) "
            "   AND r.created_at >= latest.started_at "
            "   AND r.created_at <= latest.finished_at) AS decisions "
            "FROM latest WHERE latest.finished_at IS NOT NULL"
        ).fetchone()
        return dict(row) if row is not None else None

    def is_active_inbox_result(self, result_id: str) -> bool:
        """Whether one id belongs to the canonical cross-domain Active Inbox."""
        return self._result_matches(result_id, INBOX_ACTIVE_SQL)

    def is_project_routable_result(self, result_id: str) -> bool:
        """Whether one id is in automatic project-routing scope: an Active Inbox decision.
        Destination/category eligibility is ``schema.automatic_project_route_eligible``."""
        return self._result_matches(result_id, INBOX_ACTIVE_SQL)

    def _result_matches(self, result_id: str, predicate: str) -> bool:
        return (
            self._conn.execute(
                f"SELECT 1 FROM inbox_results r WHERE r.id = ? AND ({predicate})",
                (result_id,),
            ).fetchone()
            is not None
        )


    def get_inbox_result(self, result_id: str) -> Optional[dict[str, Any]]:
        rows = self._list_inbox_rows("r.id = ?", [result_id], limit=1)
        return rows[0] if rows else None

    def list_inbox_results(
        self,
        *,
        scope: str = "current",
        review_state: Optional[str] = "new",
        category: Optional[str] = None,
        domain: Optional[str] = None,
        result_kind: Optional[str] = None,
        saved_only: bool = False,
        destination: Optional[str] = None,
        query: str = "",
        auto_filed: Optional[bool] = None,
        operator_filed: bool = False,
        show_me_in_queue: bool = True,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Read decorated Active, Archive, or audit result rows.

        ``auto_filed`` True keeps only cards the pipeline filed into a project by itself (or whose
        story it already filed there; see ``_story_auto_filings``), False drops them, None ignores
        the distinction. False still keeps auto-filed ``show_me`` cards (the default Active view
        shows them for the operator's own look) unless ``show_me_in_queue`` is False, which drops
        every auto-filed card. ``operator_filed`` keeps only cards the operator filed by hand."""
        story_filings = self._story_auto_filings()
        clauses: list[str] = []
        params: list[Any] = []
        if scope == "current":
            clauses.append(INBOX_ACTIVE_SQL)
        elif scope == "archive":
            clauses.append(f"NOT ({INBOX_ACTIVE_SQL})")
        elif scope != "all":
            raise ValueError(f"unknown Inbox scope: {scope}")
        if review_state:
            clauses.append("r.review_state = ?")
            params.append(review_state)
        if category:
            clauses.append("r.category = ?")
            params.append(category)
        if domain:
            clauses.append("r.domain = ?")
            params.append(domain)
        if result_kind:
            clauses.append("r.result_kind = ?")
            params.append(result_kind)
        if saved_only:
            clauses.append(
                "EXISTS (SELECT 1 FROM inbox_result_evidence se "
                "WHERE se.result_id = r.id AND se.source_intent = 'saved_by_operator')"
            )
        if destination:
            clauses.append("r.suggested_destination = ?")
            params.append(destination)
        if auto_filed is not None:
            auto_sql, auto_params = self._auto_filed_predicate(story_filings)
            if auto_filed:
                clauses.append(auto_sql)
            else:
                clauses.append(f"NOT ({auto_sql} AND r.show_me = 0)" if show_me_in_queue
                               else f"NOT ({auto_sql})")
            params.extend(auto_params)
        if operator_filed:
            clauses.append(OPERATOR_FILED_SQL)
        if query.strip():
            clauses.append(
                "(LOWER(r.decision_question) LIKE ? OR LOWER(r.admission_reason) LIKE ? "
                "OR LOWER(r.title) LIKE ? OR LOWER(r.body) LIKE ? "
                "OR LOWER(r.subject_identity) LIKE ?)"
            )
            needle = f"%{query.strip().lower()}%"
            params.extend((needle, needle, needle, needle, needle))
        where = " AND ".join(clauses) if clauses else "1 = 1"
        return self._list_inbox_rows(where, params, limit=limit, story_filings=story_filings)

    def get_inbox_results_for_items(
        self, item_ids: Iterable[str], *, limit: int = 5000
    ) -> dict[str, list[dict[str, Any]]]:
        """All result rows linked to each requested evidence item, without per-item queries."""
        ids = list(dict.fromkeys(item_id for item_id in item_ids if item_id))
        if not ids:
            return {}
        ph = ",".join("?" * len(ids))
        results = self._list_inbox_rows(
            "EXISTS (SELECT 1 FROM inbox_result_evidence ie "
            f"WHERE ie.result_id = r.id AND ie.item_id IN ({ph}))",
            ids,
            limit=limit,
        )
        wanted = set(ids)
        by_item: dict[str, list[dict[str, Any]]] = {item_id: [] for item_id in ids}
        for result in results:
            for evidence in result["evidence"]:
                item_id = evidence["item_id"]
                if item_id in wanted:
                    by_item[item_id].append(result)
        return by_item

    def _list_inbox_rows(
        self,
        where: str,
        params: list[Any],
        *,
        limit: int,
        story_filings: Optional[Mapping[str, dict[str, Any]]] = None,
    ) -> list[dict[str, Any]]:
        if story_filings is None:
            story_filings = self._story_auto_filings()
        auto_sql, auto_params = self._auto_filed_predicate(story_filings)
        rows = self._conn.execute(
            f"SELECT r.*, CASE WHEN {INBOX_ACTIVE_SQL} THEN 1 ELSE 0 END AS is_active, "
            f"CASE WHEN {auto_sql} THEN 1 ELSE 0 END AS auto_filed, "
            f"CASE WHEN {OPERATOR_FILED_SQL} THEN 1 ELSE 0 END AS operator_filed, "
            "CASE WHEN parent.inbox_admission = 'decision' "
            "THEN parent.title ELSE NULL END AS updates_title, "
            "COALESCE(ck.answer, '') AS check_answer "
            "FROM inbox_results r "
            "LEFT JOIN inbox_results parent ON parent.id = r.updates_result_id "
            "LEFT JOIN inbox_result_checks ck ON ck.result_id = r.id "
            f"WHERE {where} ORDER BY r.created_at DESC, r.id DESC LIMIT ?",
            (*auto_params, *params, limit),
        ).fetchall()
        if not rows:
            return []
        ids = [r["id"] for r in rows]
        ph = ",".join("?" * len(ids))
        evidence_by: dict[str, list[dict[str, Any]]] = {i: [] for i in ids}
        evidence_rows = self._conn.execute(
            "SELECT e.*, i.title AS source_title, i.url AS source_url, "
            "i.source_kind, i.reference_at, i.reference_note "
            "FROM inbox_result_evidence e JOIN items i ON i.id = e.item_id "
            f"WHERE e.result_id IN ({ph}) "
            "ORDER BY e.result_id, CASE e.evidence_role WHEN 'primary' THEN 0 ELSE 1 END, e.id",
            ids,
        ).fetchall()
        for evidence in evidence_rows:
            evidence_by[evidence["result_id"]].append(dict(evidence))
        actions_by: dict[str, list[dict[str, Any]]] = {i: [] for i in ids}
        action_rows = self._conn.execute(
            f"SELECT * FROM inbox_result_actions WHERE result_id IN ({ph}) "
            "ORDER BY result_id, updated_at DESC, id DESC",
            ids,
        ).fetchall()
        for action in action_rows:
            actions_by[action["result_id"]].append(dict(action))
        decorated: list[dict[str, Any]] = []
        for row in rows:
            value = InboxResult.from_row(row).to_dict()
            value["is_active"] = bool(row["is_active"])
            value["auto_filed"] = bool(row["auto_filed"])
            value["show_me"] = bool(row["show_me"])
            value["check_question"] = row["check_question"]
            value["check_answer"] = row["check_answer"]
            value["operator_filed"] = bool(row["operator_filed"])
            # The earlier card whose automatic filing already holds this card's story note.
            value["story_filing"] = story_filings.get(value["id"])
            value["updates_title"] = row["updates_title"] or ""
            value["evidence"] = evidence_by[value["id"]]
            value["actions"] = actions_by[value["id"]]
            value["saved_by_operator"] = any(
                e["source_intent"] == "saved_by_operator" for e in value["evidence"]
            )
            decorated.append(value)
        return decorated

    def claim_result_check(self, result_id: str, *, project: str, cli: str) -> bool:
        """Claim the card's one read-only code check; False when it was ever claimed before."""
        now = _iso(utcnow())
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO inbox_result_checks "
                "(result_id, project, cli, state, created_at, updated_at) "
                "VALUES (?, ?, ?, 'claimed', ?, ?)",
                (result_id, project, cli, now, now),
            )
            return cur.rowcount == 1

    def settle_result_check(self, result_id: str, *, answer: str = "", error: str = "") -> None:
        """Record a claimed check's outcome: an answer (ok) or an error (nothing stored)."""
        with self._tx() as conn:
            conn.execute(
                "UPDATE inbox_result_checks SET state = ?, answer = ?, error = ?, updated_at = ? "
                "WHERE result_id = ? AND state = 'claimed'",
                ("ok" if answer else "failed", answer, "" if answer else error[:500],
                 _iso(utcnow()), result_id),
            )

    def get_result_check(self, result_id: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM inbox_result_checks WHERE result_id = ?", (result_id,)
        ).fetchone()
        return dict(row) if row else None

    def count_inbox_results(self) -> dict[str, int]:
        """Active unread counts plus the complete Archive total.

        Category, ``all`` and ``updates`` count the operator's queue only; cards the pipeline
        filed by itself are counted separately as ``auto_filed`` (``show_me`` ones in both)."""
        auto_sql, auto_params = self._auto_filed_predicate(self._story_auto_filings())
        rows = self._conn.execute(
            f"SELECT r.category, COUNT(*) AS n FROM inbox_results r "
            f"WHERE ({INBOX_ACTIVE_SQL}) AND r.review_state = 'new' "
            f"AND NOT ({auto_sql} AND r.show_me = 0) "
            "GROUP BY r.category",
            auto_params,
        ).fetchall()
        counts = {r["category"]: int(r["n"]) for r in rows}
        counts["all"] = sum(counts.values())
        counts["auto_filed"] = int(
            self._conn.execute(
                f"SELECT COUNT(*) AS n FROM inbox_results r "
                f"WHERE ({INBOX_ACTIVE_SQL}) AND r.review_state = 'new' AND {auto_sql}",
                auto_params,
            ).fetchone()["n"]
        )
        counts["unfiled"] = int(
            self._conn.execute(
                f"SELECT COUNT(*) AS n FROM inbox_results r "
                f"WHERE ({INBOX_ACTIVE_SQL}) AND r.review_state = 'new' AND NOT ({auto_sql})",
                auto_params,
            ).fetchone()["n"]
        )
        counts["operator_filed"] = int(
            self._conn.execute(
                f"SELECT COUNT(*) AS n FROM inbox_results r "
                f"WHERE ({INBOX_ACTIVE_SQL}) AND {OPERATOR_FILED_SQL}"
            ).fetchone()["n"]
        )
        counts["updates"] = int(
            self._conn.execute(
                f"SELECT COUNT(*) AS n FROM inbox_results r "
                f"WHERE ({INBOX_ACTIVE_SQL}) AND r.review_state = 'new' "
                f"AND r.result_kind = 'update' AND NOT ({auto_sql} AND r.show_me = 0)",
                auto_params,
            ).fetchone()["n"]
        )
        counts["archive"] = int(
            self._conn.execute(
                f"SELECT COUNT(*) AS n FROM inbox_results r "
                f"WHERE NOT ({INBOX_ACTIVE_SQL})"
            ).fetchone()["n"]
        )
        return counts

    def set_inbox_review_state(
        self,
        result_id: str,
        state: str,
        *,
        actor: str = "operator",
        reason: str = "",
    ) -> bool:
        if state not in {"new", "seen", "dismissed"}:
            raise ValueError(f"invalid review state: {state}")
        now = _iso(utcnow())
        with self._tx() as conn:
            row = conn.execute(
                f"SELECT r.review_state FROM inbox_results r "
                f"WHERE r.id = ? AND ({INBOX_ACTIVE_SQL})",
                (result_id,),
            ).fetchone()
            if row is None:
                return False
            old = row["review_state"]
            if old == state:
                return True
            conn.execute(
                "UPDATE inbox_results SET review_state = ?, dismiss_reason = ?, updated_at = ? "
                "WHERE id = ?",
                (state, reason if state == "dismissed" else "", now, result_id),
            )
            conn.execute(
                "INSERT INTO inbox_result_review_events "
                "(result_id, from_state, to_state, actor, reason, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (result_id, old, state, actor, reason, now),
            )
            return True

    def _automatic_route_plan(
        self,
    ) -> list[tuple[sqlite3.Row, tuple[int, str], list[sqlite3.Row]]]:
        """Current automatic project candidates without their own successful delivery, oldest
        first, each with its (story, project) claim and the landed sends already holding that note.

        One note per (story, project): one bookmark often yields several
        results for the same repo, and the operator bookmarks a post together with its quotes and
        replies. Stories are ``intel.stories`` components over the results' primary items, the
        same grouping save analysis uses.
        """
        story_columns = (
            "i.id AS item_id, json_extract(i.payload, '$.native_id') AS native_id, "
            "json_extract(i.payload, '$.enrichment.thread') AS thread, s.story_id AS story_id "
            "FROM inbox_results r "
            "LEFT JOIN inbox_result_evidence e ON e.result_id = r.id AND e.evidence_role = 'primary' "
            "LEFT JOIN items i ON i.id = COALESCE(e.item_id, "
            "(SELECT h.item_id FROM inbox_result_evidence_history h WHERE h.result_id = r.id "
            "ORDER BY h.evidence_role = 'primary' DESC, h.evidence_id LIMIT 1)) "
            "LEFT JOIN item_stories s ON s.item_id = i.id "
        )
        # A withdrawn send still counts as delivered: dismissing a card or moving it to another
        # project must not let the router file it again (only the operator can). So does a
        # to-do entry (``todo:<host>:<project>``, the repo's own docs/TODO.md).
        delivered_sql = (
            "EXISTS (SELECT 1 FROM inbox_result_actions a WHERE a.result_id = r.id "
            "AND a.action_kind = 'send_candidate' AND a.delivery_state = 'succeeded' "
            "AND (a.destination = r.suggested_destination OR "
            "substr(a.destination, instr(a.destination, ':') + 1) = r.suggested_destination OR "
            "(a.destination GLOB 'todo:*' AND substr(a.destination, "
            "length(a.destination) - length(r.suggested_destination)) = ':' || r.suggested_destination)))"
        )
        settle_sql = (
            "FROM inbox_result_action_events ev WHERE ev.action_id = a.id "
            "AND ev.event_kind = 'transitioned' AND ev.to_state = 'succeeded' "
            "ORDER BY ev.id DESC LIMIT 1"
        )
        delivered = self._conn.execute(
            "SELECT r.id AS result_id, r.title AS result_title, "
            "substr(a.destination, instr(a.destination, ':') + 1) AS suggested_destination, "
            "a.destination AS action_destination, a.receipt, a.superseded, a.withdrawn_at, "
            f"(SELECT ev.actor {settle_sql}) AS settled_by, "
            f"(SELECT ev.created_at {settle_sql}) AS settled_at, "
            f"{story_columns} JOIN inbox_result_actions a ON a.result_id = r.id "
            "WHERE a.action_kind = 'send_candidate' AND a.delivery_state = 'succeeded'"
        ).fetchall()
        candidates = [
            row
            for row in self._conn.execute(
                f"SELECT r.id AS result_id, r.category, r.domain, r.suggested_destination, "
                "(SELECT MAX(rv.created_at) FROM inbox_result_review_events rv "
                "WHERE rv.result_id = r.id AND rv.to_state = 'new') AS reopened_at, "
                f"{story_columns}"
                f"WHERE ({INBOX_ACTIVE_SQL}) "
                "AND r.review_state = 'new' "
                "AND r.route_mode = 'auto_candidate' "
                "AND TRIM(r.suggested_destination) != '' "
                f"AND NOT {delivered_sql} "
                "ORDER BY r.created_at ASC, r.id ASC"
            ).fetchall()
            if automatic_project_route_eligible(
                row["category"], row["suggested_destination"]
            )
        ]
        components = story_components([_story_ids(row) for row in (*delivered, *candidates)])
        landed: dict[tuple[int, str], list[sqlite3.Row]] = {}
        for index, row in enumerate(delivered):
            landed.setdefault((components[index], row["suggested_destination"]), []).append(row)
        plan = []
        for offset, row in enumerate(candidates):
            claim = (components[len(delivered) + offset], row["suggested_destination"])
            plan.append((row, claim, landed.get(claim, [])))
        return plan

    def list_automatic_project_routes(self) -> list[dict]:
        """Current automatic project candidates whose (story, project) note is still missing.

        The oldest candidate per story routes; siblings stay in the Inbox, including after that
        story's note has landed (see ``_automatic_route_plan``).
        """
        claimed: set[tuple[int, str]] = set()
        routes: list[dict] = []
        for row, claim, landed in self._automatic_route_plan():
            if landed or claim in claimed:
                continue
            claimed.add(claim)
            routes.append({
                "result_id": row["result_id"],
                "suggested_destination": row["suggested_destination"],
            })
        return routes

    def list_refreshed_automatic_routes(self) -> list[dict]:
        """Automatic candidates whose landed note a later decision superseded.

        A card refresh (for example batch triage adding sources to an open proposal) marks its
        landed automatic send superseded. Nothing else re-sends automatic notes, so without this
        the card would sit in Active with a stale project note. A failed refresh keeps the flag
        and is retried. Operator-settled sends are excluded: those refreshes stay with the operator.
        Withdrawn sends and sends to a previous suggested project are excluded too. Refreshes
        retain the selected action's host-qualified destination rather than resolving a new host.
        """
        rows = self._conn.execute(
            "SELECT r.id AS result_id, r.suggested_destination, a.id AS action_id "
            "FROM inbox_results r JOIN inbox_result_actions a ON a.result_id = r.id "
            "WHERE r.archived_at IS NULL AND r.review_state = 'new' "
            "AND r.route_mode = 'auto_candidate' AND a.action_kind = 'send_candidate' "
            "AND a.delivery_state IN ('succeeded', 'failed') AND a.superseded = 1 "
            "AND instr(a.destination, ':') > 0 "
            "AND substr(a.destination, instr(a.destination, ':') + 1) = r.suggested_destination "
            "AND a.withdrawn_at IS NULL "
            "AND COALESCE((SELECT ev.actor FROM inbox_result_action_events ev "
            "WHERE ev.action_id = a.id AND ev.event_kind = 'transitioned' "
            "AND ev.to_state = 'succeeded' ORDER BY ev.id DESC LIMIT 1), 'operator') != 'operator' "
            "ORDER BY r.created_at, r.id"
        ).fetchall()
        return [{"result_id": row["result_id"], "suggested_destination": row["suggested_destination"],
                 "action_id": row["action_id"]} for row in rows]

    def _story_auto_filings(self) -> dict[str, dict[str, Any]]:
        """Candidates whose (story, project) note another card already filed automatically.

        Routing never writes these again, so they count as Auto-filed, by the same rule as
        ``AUTO_FILED_SQL``: the covering send is succeeded, not superseded and was not settled by
        the operator. An operator's manual filing does not count, and a card reopened after the
        note landed carries a newer decision and stays in the operator's queue. Maps the
        candidate id to the covering card and its receipt; the candidate gets no action row.
        """
        filings: dict[str, dict[str, Any]] = {}
        for row, _claim, landed in self._automatic_route_plan():
            reopened = _as_datetime(row["reopened_at"])
            for send in landed:
                settled = _as_datetime(send["settled_at"])
                if (
                    send["superseded"]
                    or send["withdrawn_at"] is not None
                    or (send["settled_by"] or "operator") == "operator"
                    or (reopened is not None and (settled is None or settled < reopened))
                ):
                    continue
                filings[row["result_id"]] = {
                    "result_id": send["result_id"],
                    "title": send["result_title"],
                    "destination": send["action_destination"],
                    "receipt": send["receipt"],
                    "settled_at": send["settled_at"],
                }
                break
        return filings

    @staticmethod
    def _auto_filed_predicate(story_filings: Mapping[str, Any]) -> tuple[str, list[Any]]:
        """``AUTO_FILED_SQL`` widened to the cards ``_story_auto_filings`` found, with params."""
        return (
            f"({AUTO_FILED_SQL} OR r.id IN (SELECT value FROM json_each(?)))",
            [json.dumps(list(story_filings))],
        )

    def reroute_result(
        self, result_id: str, *, destination: str, focus_area: Optional[str] = None
    ) -> bool:
        """Move one unreviewed automatic candidate to project ``destination`` and, with
        ``focus_area``, its live Focus proposal to that area (its type).

        False unless the card exists, is New and ``auto_candidate``, and (on an area change) no
        live proposal already holds the new area's id. The live proposal's ``project`` follows,
        so a later refresh keeps the new owner, and the card body's ``Proposal → <old>:`` line
        names the new project. A proposal's id and the card's ``focus:<area>:<identity>`` key
        derive from the area, so both are re-keyed with it (and save verdicts follow the id);
        otherwise the next triage of the same subject would create a second card. Delivery
        (withdrawing the old entry, filing the new one) is the caller's.
        """
        destination = destination.strip()
        if not destination:
            raise ValueError("destination is empty")
        if focus_area is not None and not focus_area.strip():
            raise ValueError("focus_area is empty")
        area = focus_area.strip() if focus_area is not None else None
        now = _iso(utcnow())
        with self._tx() as conn:
            card = conn.execute(
                "SELECT suggested_destination, body, canonical_key, subject_identity "
                "FROM inbox_results WHERE id = ? "
                "AND review_state = 'new' AND route_mode = 'auto_candidate'",
                (result_id,),
            ).fetchone()
            if card is None:
                return False
            rekeyed = []
            for row in conn.execute(
                "SELECT id, area, identity_key FROM focus_proposals "
                "WHERE inbox_result_id = ? AND mode = 'live'",
                (result_id,),
            ).fetchall():
                if area is None or row["area"] == area:
                    continue
                new_id = focus_proposal_id("live", area, row["identity_key"])
                if conn.execute(
                    "SELECT 1 FROM focus_proposals WHERE id = ?", (new_id,)
                ).fetchone():
                    return False
                rekeyed.append((row, new_id))
            old = card["suggested_destination"]
            body = card["body"]
            if old and old != destination:
                body = body.replace(f"Proposal → {old}: ", f"Proposal → {destination}: ", 1)
            canonical_key, subject_identity = card["canonical_key"], card["subject_identity"]
            for row, new_id in rekeyed:
                old_key = f"focus:{row['area']}:{row['identity_key']}"
                new_key = f"focus:{area}:{row['identity_key']}"
                canonical_key = new_key if canonical_key == old_key else canonical_key
                subject_identity = new_key if subject_identity == old_key else subject_identity
                conn.execute(
                    "UPDATE focus_proposals SET id = ?, area = ? WHERE id = ?",
                    (new_id, area, row["id"]),
                )
                conn.execute(
                    "UPDATE focus_save_verdicts SET proposal_id = ? WHERE proposal_id = ?",
                    (new_id, row["id"]),
                )
            conn.execute(
                "UPDATE inbox_results SET suggested_destination = ?, body = ?, canonical_key = ?, "
                "subject_identity = ?, updated_at = ? WHERE id = ?",
                (destination, body, canonical_key, subject_identity, now, result_id),
            )
            conn.execute(
                "UPDATE focus_proposals SET project = ? WHERE inbox_result_id = ? AND mode = 'live'",
                (destination, result_id),
            )
        return True

    def _refresh_inbox_result(
        self,
        conn: sqlite3.Connection,
        result_id: str,
        draft: InboxResultDraft,
        *,
        primary_item_id: Optional[str],
        reason: str,
        now: str,
        actor: str = "classifier",
    ) -> bool:
        """Replace an unarchived card's decision in place and reopen it as New.

        Runs inside the caller's transaction. ``primary_item_id`` (already linked as evidence)
        becomes the primary source; ``None`` leaves evidence untouched. Succeeded Keep, Send, and
        Acknowledge actions are marked superseded, their receipts kept in the action events, so
        the next request acts on the current decision instead of reusing the old receipt.
        """
        current = conn.execute(
            "SELECT review_state FROM inbox_results WHERE id = ? AND archived_at IS NULL",
            (result_id,),
        ).fetchone()
        if current is None:
            return False
        conn.execute(
            "UPDATE inbox_results SET review_state = 'new', dismiss_reason = '', "
            "title = ?, body = ?, decision_question = ?, admission_reason = ?, "
            "domain = ?, importance = ?, route_mode = ?, suggested_destination = ?, "
            "install_target = ?, missing_details = ?, updated_at = ? WHERE id = ?",
            (
                draft.title, draft.body, draft.decision_question,
                draft.admission_reason, draft.domain, draft.importance,
                draft.route_mode, draft.suggested_destination,
                draft.install_target,
                json.dumps(draft.missing_details or [], ensure_ascii=False),
                now, result_id,
            ),
        )
        if primary_item_id is not None:
            if conn.execute(
                "SELECT 1 FROM inbox_result_evidence WHERE result_id = ? AND item_id = ?",
                (result_id, primary_item_id),
            ).fetchone() is None:
                raise ValueError(f"{primary_item_id} is not evidence for {result_id}")
            conn.execute(
                "UPDATE inbox_result_evidence SET evidence_role = 'supporting' "
                "WHERE result_id = ? AND evidence_role = 'primary'",
                (result_id,),
            )
            conn.execute(
                "UPDATE inbox_result_evidence SET evidence_role = 'primary' "
                "WHERE result_id = ? AND item_id = ?",
                (result_id, primary_item_id),
            )
        for action in conn.execute(
            "SELECT id, receipt FROM inbox_result_actions WHERE result_id = ? "
            "AND delivery_state = 'succeeded' AND superseded = 0 AND withdrawn_at IS NULL "
            "AND action_kind IN ('keep', 'send_candidate', 'queue', 'acknowledge')",
            (result_id,),
        ).fetchall():
            conn.execute(
                "UPDATE inbox_result_actions SET superseded = 1 WHERE id = ?", (action["id"],)
            )
            conn.execute(
                "INSERT INTO inbox_result_action_events "
                "(action_id, event_kind, from_state, to_state, actor, receipt, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (action["id"], "superseded", "succeeded", "succeeded", actor,
                 action["receipt"], now),
            )
        conn.execute(
            "INSERT INTO inbox_result_review_events "
            "(result_id, from_state, to_state, actor, reason, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (result_id, current["review_state"], "new", actor, reason, now),
        )
        return True

    def request_inbox_action(
        self,
        result_id: str,
        action_kind: str,
        *,
        destination: str = "",
        actor: str = "operator",
    ) -> InboxResultAction:
        """Create or retry one idempotent result action in pending state.

        The result must be in the Active Inbox. A success superseded by a card refresh, or whose
        project entry was withdrawn, is re-requested like a failure, so it acts on the current
        decision (a withdrawn entry is written afresh).
        """
        if action_kind not in {
            "keep",
            "send_candidate",
            "queue",
            "track",
            "acknowledge",
            "withdraw",
            "install",
            "uninstall",
        }:
            raise ValueError(f"invalid action kind: {action_kind}")
        destination = destination.strip()
        material = f"{result_id}\0{action_kind}\0{destination}"
        key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        now = _iso(utcnow())
        with self._tx() as conn:
            result_row = conn.execute(
                f"SELECT CASE WHEN {INBOX_ACTIVE_SQL} THEN 1 ELSE 0 END AS in_scope "
                "FROM inbox_results r WHERE r.id = ?",
                (result_id,),
            ).fetchone()
            if result_row is None:
                raise KeyError(f"unknown result: {result_id}")
            if not result_row["in_scope"]:
                raise PermissionError(f"inactive Inbox result: {result_id}")
            row = conn.execute(
                "SELECT * FROM inbox_result_actions "
                "WHERE result_id = ? AND action_kind = ? AND destination = ?",
                (result_id, action_kind, destination),
            ).fetchone()
            if row and (
                row["delivery_state"] == "pending"
                or (
                    row["delivery_state"] == "succeeded"
                    and not row["superseded"]
                    and row["withdrawn_at"] is None
                )
            ):
                return InboxResultAction.from_row(row)
            if row:
                conn.execute(
                    "UPDATE inbox_result_actions SET delivery_state = 'pending', receipt = '', "
                    "error = '', withdrawn_at = NULL, withdraw_error = '', updated_at = ? "
                    "WHERE id = ?",
                    (now, row["id"]),
                )
                action_id = int(row["id"])
                event_kind = "retried"
                from_state = row["delivery_state"]
            else:
                cur = conn.execute(
                    "INSERT INTO inbox_result_actions "
                    "(result_id, action_kind, destination, delivery_state, idempotency_key, "
                    "receipt, error, requested_at, updated_at) "
                    "VALUES (?,?,?,'pending',?,'','',?,?)",
                    (result_id, action_kind, destination, key, now, now),
                )
                if cur.lastrowid is None:
                    raise RuntimeError("SQLite did not return an action id")
                action_id = cur.lastrowid
                event_kind = "requested"
                from_state = ""
            conn.execute(
                "INSERT INTO inbox_result_action_events "
                "(action_id, event_kind, from_state, to_state, actor, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (action_id, event_kind, from_state, "pending", actor, now),
            )
            result = conn.execute(
                "SELECT * FROM inbox_result_actions WHERE id = ?", (action_id,)
            ).fetchone()
            return InboxResultAction.from_row(result)

    def transition_inbox_action(
        self,
        action_id: int,
        *,
        expected_state: str = "pending",
        state: str,
        actor: str,
        receipt: str = "",
        error: str = "",
        mark_seen: bool = False,
    ) -> bool:
        """Settle a claimed action, including truthful completion after its result was archived."""
        if state not in {"succeeded", "failed"}:
            raise ValueError(f"invalid terminal action state: {state}")
        if state == "succeeded" and not receipt.strip():
            raise ValueError("a succeeded action requires a receipt")
        if state == "failed" and not error.strip():
            raise ValueError("a failed action requires an error")
        now = _iso(utcnow())
        with self._tx() as conn:
            row = conn.execute(
                "SELECT result_id, delivery_state, receipt, error "
                "FROM inbox_result_actions WHERE id = ?",
                (action_id,),
            ).fetchone()
            if row is None:
                return False
            if row["delivery_state"] in {"succeeded", "failed"}:
                if not (
                    row["delivery_state"] == state
                    and row["receipt"] == receipt
                    and row["error"] == error
                ):
                    return False
            else:
                if row["delivery_state"] != expected_state:
                    return False
                cur = conn.execute(
                    "UPDATE inbox_result_actions SET delivery_state = ?, receipt = ?, error = ?, "
                    "superseded = CASE WHEN ? = 'succeeded' THEN 0 ELSE superseded END, "
                    "updated_at = ? WHERE id = ? AND delivery_state = ?",
                    (state, receipt, error, state, now, action_id, expected_state),
                )
                if cur.rowcount != 1:
                    return False
                conn.execute(
                    "INSERT INTO inbox_result_action_events "
                    "(action_id, event_kind, from_state, to_state, actor, receipt, error, created_at) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (
                        action_id,
                        "transitioned",
                        expected_state,
                        state,
                        actor,
                        receipt,
                        error,
                        now,
                    ),
                )
            if mark_seen and state == "succeeded":
                current = conn.execute(
                    f"SELECT r.review_state FROM inbox_results r "
                    f"WHERE r.id = ? AND ({INBOX_ACTIVE_SQL})",
                    (row["result_id"],),
                ).fetchone()
                if current and current["review_state"] == "new":
                    conn.execute(
                        "UPDATE inbox_results SET review_state = 'seen', updated_at = ? WHERE id = ?",
                        (now, row["result_id"]),
                    )
                    conn.execute(
                        "INSERT INTO inbox_result_review_events "
                        "(result_id, from_state, to_state, actor, reason, created_at) "
                        "VALUES (?,?,?,?,?,?)",
                        (
                            row["result_id"],
                            "new",
                            "seen",
                            actor,
                            "explicit action succeeded",
                            now,
                        ),
                    )
            return True

    def record_inbox_action_withdrawal(
        self, action_id: int, *, actor: str, receipt: str = "", error: str = ""
    ) -> bool:
        """Record withdrawing a delivered project TODO entry on its send action.

        Success stamps ``withdrawn_at`` (and clears an earlier ``withdraw_error``); the action
        keeps its delivery state and receipt as history. A withdrawn send is never refreshed or
        re-filed automatically; only an explicit operator send to that project requests it
        again, as a fresh write. A failure keeps ``withdraw_error`` on the action so the card's
        action list shows it. Both write an action event. False for an unknown or already
        withdrawn action.
        """
        error = error.strip()
        now = _iso(utcnow())
        with self._tx() as conn:
            row = conn.execute(
                "SELECT delivery_state, withdrawn_at FROM inbox_result_actions WHERE id = ?",
                (action_id,),
            ).fetchone()
            if row is None or row["withdrawn_at"] is not None:
                return False
            if error:
                conn.execute(
                    "UPDATE inbox_result_actions SET withdraw_error = ? WHERE id = ?",
                    (error, action_id),
                )
            else:
                conn.execute(
                    "UPDATE inbox_result_actions SET withdrawn_at = ?, withdraw_error = '' "
                    "WHERE id = ?",
                    (now, action_id),
                )
            conn.execute(
                "INSERT INTO inbox_result_action_events "
                "(action_id, event_kind, from_state, to_state, actor, receipt, error, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (action_id, "withdraw_failed" if error else "withdrawn",
                 row["delivery_state"], row["delivery_state"], actor, receipt, error, now),
            )
            return True

    def complete_inbox_keep(
        self, action_id: int, *, actor: str = "operator", note: str = ""
    ) -> bool:
        """Keep only the result's primary evidence item, then settle the action and review state.

        A non-empty ``note`` becomes the item's reference note in the same transaction (also on
        an already-kept result, so an entered note is never dropped); an empty note leaves any
        stored note untouched.
        """
        note = note.strip()
        now = _iso(utcnow())
        with self._tx() as conn:
            action = conn.execute(
                "SELECT a.result_id, a.delivery_state, a.action_kind, a.receipt, a.error "
                "FROM inbox_result_actions a JOIN inbox_results r ON r.id = a.result_id "
                f"WHERE a.id = ? AND ({INBOX_ACTIVE_SQL})",
                (action_id,),
            ).fetchone()
            if action is None or action["action_kind"] != "keep":
                return False
            evidence = conn.execute(
                "SELECT item_id FROM inbox_result_evidence "
                "WHERE result_id = ? AND evidence_role = 'primary'",
                (action["result_id"],),
            ).fetchone()
            if evidence is None:
                raise RuntimeError("result has no primary evidence")
            receipt = f"item:{evidence['item_id']}"
            if action["delivery_state"] != "pending":
                settled = (
                    action["delivery_state"] == "succeeded"
                    and action["receipt"] == receipt
                    and action["error"] == ""
                )
                if settled and note:
                    conn.execute(
                        self._MARK_SQL, (now, note, note, evidence["item_id"])
                    )
                return settled
            conn.execute(self._MARK_SQL, (now, note, note, evidence["item_id"]))
            conn.execute(
                "UPDATE inbox_result_actions SET delivery_state = 'succeeded', receipt = ?, "
                "error = '', superseded = 0, updated_at = ? WHERE id = ?",
                (receipt, now, action_id),
            )
            conn.execute(
                "INSERT INTO inbox_result_action_events "
                "(action_id, event_kind, from_state, to_state, actor, receipt, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    action_id,
                    "transitioned",
                    "pending",
                    "succeeded",
                    actor,
                    receipt,
                    now,
                ),
            )
            current = conn.execute(
                "SELECT review_state FROM inbox_results WHERE id = ?",
                (action["result_id"],),
            ).fetchone()
            if current and current["review_state"] == "new":
                conn.execute(
                    "UPDATE inbox_results SET review_state = 'seen', updated_at = ? WHERE id = ?",
                    (now, action["result_id"]),
                )
                conn.execute(
                    "INSERT INTO inbox_result_review_events "
                    "(result_id, from_state, to_state, actor, reason, created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (
                        action["result_id"],
                        "new",
                        "seen",
                        actor,
                        "keep action succeeded",
                        now,
                    ),
                )
            return True

    def add_topic_pushes(
        self, push_date: str, source: str, pushes: list[tuple[str, str]], *, first_ordinal: int = 0
    ) -> None:
        """Stage one triage call's ``(topic, text_md)`` pushes; a replay never rewrites or
        re-queues.

        ``first_ordinal`` keeps several calls of one source on one date apart (batch triage runs).
        """
        now = _iso(utcnow())
        rows = [(push_date, source, ordinal, topic, text, now, now)
                for ordinal, (topic, text) in enumerate(pushes, first_ordinal)]
        with self._tx() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO topic_pushes (push_date, source, ordinal, topic, text_md, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def list_topic_pushes(
        self, start_date: str, end_date: str, *, source: str | None = None
    ) -> list[dict]:
        """Pushes with ``start_date <= push_date <= end_date``, oldest first, in staged order."""
        sql = "SELECT * FROM topic_pushes WHERE push_date BETWEEN ? AND ?"
        params: list[Any] = [start_date, end_date]
        if source is not None:
            sql += " AND source = ?"
            params.append(source)
        sql += " ORDER BY push_date, source, ordinal"
        return [dict(row) for row in self._conn.execute(sql, params)]

    def claim_topic_push(self, push_date: str, source: str, ordinal: int) -> bool:
        """Reserve a pending send."""
        with self._tx() as conn:
            cursor = conn.execute(
                "UPDATE topic_pushes SET state = 'attempting', updated_at = ? "
                "WHERE push_date = ? AND source = ? AND ordinal = ? AND state = 'pending'",
                (_iso(utcnow()), push_date, source, ordinal),
            )
        return cursor.rowcount == 1

    def finish_topic_push(
        self, push_date: str, source: str, ordinal: int, *, sent: bool, error: str = "",
    ) -> None:
        now = _iso(utcnow())
        with self._tx() as conn:
            cursor = conn.execute(
                "UPDATE topic_pushes SET state = ?, error = ?, sent_at = ?, updated_at = ? "
                "WHERE push_date = ? AND source = ? AND ordinal = ? AND state = 'attempting'",
                ("sent" if sent else "failed", error[:1000], now if sent else None, now,
                 push_date, source, ordinal),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"topic push {push_date}/{source}/{ordinal} is not attempting")

    # --- newsletters (persisted daily digests — the Today page) -------------------------------

    def add_newsletter(self, title: str, body_md: str) -> int:
        """Persist one synthesized daily brief; returns its id."""
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO newsletters (title, body_md, created_at) VALUES (?,?,?)",
                (title, body_md, _iso(utcnow())),
            )
            if cur.lastrowid is None:
                raise RuntimeError("newsletter insert returned no row id")
            return int(cur.lastrowid)

    def list_newsletters(
        self, *, limit: int = 60, with_body: bool = False
    ) -> list[dict]:
        """Newest-first newsletters; bodies only when asked (archives list titles cheaply)."""
        cols = "id, title, created_at" + (", body_md" if with_body else "")
        return [
            dict(r)
            for r in self._conn.execute(
                f"SELECT {cols} FROM newsletters ORDER BY id DESC LIMIT ?", (limit,)
            )
        ]

    def get_newsletter(self, newsletter_id: int) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT id, title, body_md, created_at FROM newsletters WHERE id = ?",
            (newsletter_id,),
        ).fetchone()
        return dict(row) if row else None

    # --- briefs (persisted analysis briefs — the Library feed) ---------------------------------

    def add_brief(self, item_id: str, brief_md: str, *, kind: str = "brief") -> None:
        """Persist one successful brief (idempotent by item; re-analysis refreshes it)."""
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO briefs (item_id, kind, brief_md, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(item_id) DO UPDATE SET kind = excluded.kind, "
                "brief_md = excluded.brief_md",
                (item_id, kind, brief_md, _iso(utcnow())),
            )

    def get_brief(self, item_id: str) -> Optional[str]:
        """The persisted brief (full writeup) for one item, or None."""
        row = self._conn.execute(
            "SELECT brief_md FROM briefs WHERE item_id = ?", (item_id,)
        ).fetchone()
        return row["brief_md"] if row else None

    # --- X bookmark stories and tags ------------------------------------------------------------

    def bookmark_story_posts(self) -> list[tuple[str, str, Optional[dict]]]:
        """Eligible X bookmarks as ``(item_id, native_id, thread)``, oldest post first."""
        posts: list[tuple[str, str, Optional[dict]]] = []
        for row in self._conn.execute(
            "SELECT id, native_id, json_extract(payload, '$.enrichment.thread') AS thread "
            f"FROM items i WHERE source_kind = 'x_bookmark' AND {_MODEL_ITEM_SQL} "
            "ORDER BY COALESCE(published_at, first_seen_at), native_id, id"
        ):
            try:
                thread = json.loads(row["thread"]) if row["thread"] else None
            except (TypeError, json.JSONDecodeError):
                thread = None
            posts.append(
                (row["id"], row["native_id"], thread if isinstance(thread, dict) else None)
            )
        return posts

    def refresh_bookmark_stories(self) -> dict[str, str]:
        """Group every X bookmark into its story, persist changed ids, return ``{item: story}``."""
        stories = group_x_stories(self.bookmark_story_posts())
        now = _iso(utcnow())
        with self._tx() as conn:
            stored = {
                row["item_id"]: row["story_id"]
                for row in conn.execute("SELECT item_id, story_id FROM item_stories")
            }
            for item_id, story_id in stories.items():
                if stored.get(item_id) == story_id:
                    continue
                conn.execute(
                    "INSERT INTO item_stories (item_id, story_id, assigned_at) VALUES (?,?,?) "
                    "ON CONFLICT(item_id) DO UPDATE SET story_id = excluded.story_id, "
                    "assigned_at = excluded.assigned_at",
                    (item_id, story_id, now),
                )
        return stories

    def story_folds(self) -> dict[str, str]:
        """``{member item: story primary}`` for every member analysed through its primary."""
        return {
            row["item_id"]: row["folded_into"]
            for row in self._conn.execute(
                "SELECT item_id, folded_into FROM item_stories WHERE folded_into != ''"
            )
        }

    def fold_story_member(self, member_id: str, primary_id: str) -> dict[str, Any]:
        """Record ``member_id`` as analysed through its story primary's analysis, without a call.

        The member takes the primary's brief and tags, supporting evidence on each of the
        primary's results, and a ledger row naming the same outcome. The primary
        is marked unfolded in the same transaction. Re-folding is idempotent.
        """
        if member_id == primary_id:
            raise ValueError(f"a story member cannot fold into itself: {member_id}")
        now = _iso(utcnow())
        with self._tx() as conn:
            if conn.execute("SELECT 1 FROM items WHERE id = ?", (member_id,)).fetchone() is None:
                raise KeyError(f"unknown item: {member_id}")
            analysis = conn.execute(
                "SELECT result_ids, no_result_reason, focus_areas, focus_classified, "
                "focus_lead, item_verdict "
                "FROM inbox_item_analyses "
                "WHERE item_id = ? AND status = 'analysed'",
                (primary_id,),
            ).fetchone()
            if analysis is None:
                raise KeyError(f"story primary has no analysis: {primary_id}")
            try:
                result_ids = json.loads(analysis["result_ids"] or "[]")
            except (TypeError, json.JSONDecodeError):
                result_ids = []
            result_ids = [str(rid) for rid in result_ids] if isinstance(result_ids, list) else []
            brief = conn.execute(
                "SELECT kind, brief_md FROM briefs WHERE item_id = ?", (primary_id,)
            ).fetchone()
            if brief is not None:
                conn.execute(
                    "INSERT INTO briefs (item_id, kind, brief_md, created_at) VALUES (?,?,?,?) "
                    "ON CONFLICT(item_id) DO UPDATE SET kind = excluded.kind, "
                    "brief_md = excluded.brief_md",
                    (member_id, brief["kind"], brief["brief_md"], now),
                )
            attached = 0
            for result_id in result_ids:
                claim = conn.execute(
                    "SELECT claim_status, claim_text FROM inbox_result_evidence "
                    "WHERE result_id = ? AND item_id = ? LIMIT 1",
                    (result_id, primary_id),
                ).fetchone()
                if claim is None:
                    continue
                cur = conn.execute(
                    "INSERT OR IGNORE INTO inbox_result_evidence "
                    "(result_id, item_id, evidence_role, source_intent, claim_status, "
                    "claim_text, created_at) VALUES (?,?,'supporting','saved_by_operator',?,?,?)",
                    (result_id, member_id, claim["claim_status"], claim["claim_text"], now),
                )
                attached += int(cur.rowcount > 0)
                conn.execute(
                    "UPDATE inbox_result_evidence SET claim_status = ?, claim_text = ? "
                    "WHERE result_id = ? AND item_id = ?",
                    (claim["claim_status"], claim["claim_text"], result_id, member_id),
                )
            self._reconcile_source_evidence(conn, member_id, result_ids, now)
            if not result_ids:
                conn.execute(
                    "UPDATE items SET reference_at = COALESCE(reference_at, ?), "
                    "reference_note = CASE WHEN reference_note = '' THEN ? "
                    "ELSE reference_note END WHERE id = ?",
                    (now, AUTO_KEEP_NOTE, member_id),
                )
            reason = analysis["no_result_reason"] or (
                "" if result_ids else f"Shares the story analysis of {primary_id}."
            )
            conn.execute(
                "INSERT INTO inbox_item_analyses "
                "(item_id, status, result_ids, no_result_reason, recorded_at, "
                "focus_areas, focus_classified, focus_lead, item_verdict) "
                "VALUES (?, 'analysed', ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(item_id) DO UPDATE SET status = 'analysed', "
                "result_ids = excluded.result_ids, "
                "no_result_reason = excluded.no_result_reason, "
                "recorded_at = excluded.recorded_at, focus_areas = excluded.focus_areas, "
                "focus_classified = excluded.focus_classified, focus_lead = excluded.focus_lead, "
                "item_verdict = excluded.item_verdict",
                (member_id, json.dumps(result_ids), reason, now,
                 analysis["focus_areas"], analysis["focus_classified"], analysis["focus_lead"],
                 analysis["item_verdict"]),
            )
            story = conn.execute(
                "SELECT story_id FROM item_stories WHERE item_id IN (?, ?) "
                "ORDER BY item_id = ? DESC LIMIT 1",
                (member_id, primary_id, member_id),
            ).fetchone()
            conn.execute(
                "INSERT INTO item_stories (item_id, story_id, folded_into, assigned_at) "
                "VALUES (?,?,?,?) ON CONFLICT(item_id) DO UPDATE SET "
                "folded_into = excluded.folded_into",
                (member_id, story["story_id"] if story else f"item:{primary_id}", primary_id, now),
            )
            conn.execute(
                "UPDATE item_stories SET folded_into = '' WHERE item_id = ?", (primary_id,)
            )
            conn.execute("DELETE FROM item_tags WHERE item_id = ?", (member_id,))
            conn.execute(
                "INSERT INTO item_tags (item_id, tag, created_at) "
                "SELECT ?, tag, ? FROM item_tags WHERE item_id = ? ORDER BY rowid",
                (member_id, now, primary_id),
            )
        return {"primary_id": primary_id, "result_ids": result_ids, "attached": attached}

    def set_item_tags(self, item_id: str, tags: Iterable[str]) -> list[str]:
        """Replace an item's model tags with the known-vocabulary subset, in the given order."""
        kept = normalize_tags(list(tags))
        now = _iso(utcnow())
        with self._tx() as conn:
            conn.execute("DELETE FROM item_tags WHERE item_id = ?", (item_id,))
            conn.executemany(
                "INSERT INTO item_tags (item_id, tag, created_at) VALUES (?,?,?)",
                [(item_id, tag, now) for tag in kept],
            )
        return kept

    def get_item_tags(self, item_id: str) -> list[str]:
        """The item's model tags in assigned order (no ``project:`` tags)."""
        return [
            row["tag"]
            for row in self._conn.execute(
                "SELECT tag FROM item_tags WHERE item_id = ? ORDER BY rowid", (item_id,)
            )
        ]

    def list_briefs(
        self, *, kind: Optional[str] = None, limit: int = 200,
        destination: Optional[str] = None,
        for_model: bool = False,
    ) -> list[dict]:
        """Newest-first briefs, optionally filtered by kind and filing destination."""
        sql = (
            "SELECT b.item_id, b.kind, b.brief_md, b.created_at, i.title, i.url, i.source_kind "
            "FROM briefs b LEFT JOIN items i ON i.id = b.item_id "
        )
        params: list[Any] = []
        clauses: list[str] = []
        if for_model:
            clauses.extend((_MODEL_ITEM_SQL, _MODEL_BRIEF_SQL))
        if kind:
            clauses.append("b.kind = ?")
            params.append(kind)
        if destination is not None:
            clauses.append("json_extract(i.payload, '$.enrichment.filing.destination') = ?")
            params.append(destination)
        if clauses:
            sql += "WHERE " + " AND ".join(clauses) + " "
        sql += "ORDER BY b.created_at DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self._conn.execute(sql, params)]

    # --- reference lane (item-level Keep) ------------------------------------

    # The stamp is a pure human signal — zero LLM cost. reference_at/reference_note live ONLY on the
    # items row (never in the JSON payload), so re-ingesting the source item can't clobber them; the
    # ingest upsert simply never lists these columns.

    _MARK_SQL = (
        "UPDATE items SET reference_at = COALESCE(reference_at, ?), "
        "reference_note = CASE WHEN ? != '' THEN ? ELSE reference_note END WHERE id = ?"
    )
    # overwrite_note=False variant: the note only FILLS an empty slot — an operator-written
    # "why I kept this" is never clobbered by an automated re-mark (auto-keep, re-analysis).
    _MARK_SQL_SOFT = (
        "UPDATE items SET reference_at = COALESCE(reference_at, ?), "
        "reference_note = CASE WHEN ? != '' AND reference_note = '' THEN ? ELSE reference_note END "
        "WHERE id = ?"
    )

    def mark_reference(
        self, item_id: str, note: str = "", *, overwrite_note: bool = True
    ) -> bool:
        """Stamp an item as reference (idempotent). Returns True if the item exists.

        ``reference_at`` is set once — ``COALESCE`` preserves the original keep time on a re-mark.
        A non-empty ``note`` overwrites the stored "why I kept this" (``overwrite_note=True``,
        the operator path) or only fills an empty note (``False``, the automated path); an empty
        note always leaves it as-is.
        """
        sql = self._MARK_SQL if overwrite_note else self._MARK_SQL_SOFT
        with self._tx() as conn:
            cur = conn.execute(sql, (_iso(utcnow()), note, note, item_id))
            return cur.rowcount > 0

    def unmark_reference(self, item_id: str) -> bool:
        """Clear an item's reference flag + note (idempotent). Returns True if the item exists."""
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE items SET reference_at = NULL, reference_note = '' WHERE id = ?",
                (item_id,),
            )
            return cur.rowcount > 0

    def set_reference_note(self, item_id: str, note: str) -> bool:
        """Replace a kept item's reference note exactly; an empty ``note`` clears it.

        The keep stamp is untouched, so clearing a note never un-keeps the item. Returns True only
        when ``item_id`` is a kept (reference) item.
        """
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE items SET reference_note = ? "
                "WHERE id = ? AND reference_at IS NOT NULL",
                (note.strip(), item_id),
            )
            return cur.rowcount > 0

    def keep(self, item_id: str, note: str = "") -> bool:
        """Stamp an item's reference fields. Returns True if the item exists.

        ``reference_at`` is set once and a non-empty ``note`` replaces the stored note.
        """
        with self._tx() as conn:
            cur = conn.execute(self._MARK_SQL, (_iso(utcnow()), note, note, item_id))
            return cur.rowcount > 0

    def list_reference(
        self, *, tag: Optional[str] = None, kind: Optional[str] = None, limit: int = 200,
        for_model: bool = False,
    ) -> list[dict]:
        """Reference-flagged items (``reference_at IS NOT NULL``), most-recently-kept first.

        Each dict carries the reconstructed ``item`` (IntelItem) plus its ``reference_at`` /
        ``reference_note`` — store-only columns that never live on the item payload. ``kind``
        filters the ``source_kind`` column; ``tag`` filters ``provenance['topic_tag']`` (the centre
        facet, which lives in the JSON payload, so it's matched in Python — the reference set is
        small and deliberately curated, so scanning it is cheap and keeps ``limit`` honest).
        """
        clauses = ["reference_at IS NOT NULL"]
        params: list[Any] = []
        if kind:
            clauses.append("source_kind = ?")
            params.append(kind)
        if for_model:
            clauses.append(_MODEL_ITEM_SQL)
        where = " WHERE " + " AND ".join(clauses)
        sql = (
            f"SELECT payload, first_seen_at, reference_at, reference_note FROM items i{where} "
            "ORDER BY reference_at DESC"
        )
        if (
            not tag
        ):  # tag filters the JSON payload in Python below — only then is LIMIT deferred
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        out: list[dict] = []
        for r in rows:
            item = _hydrated(r)
            if tag and item.provenance.get("topic_tag") != tag:
                continue
            out.append(
                {
                    "item": item,
                    "reference_at": r["reference_at"],
                    "reference_note": r["reference_note"] or "",
                }
            )
            if len(out) >= limit:
                break
        return out

    def get_reference(self, item_id: str) -> dict | None:
        """One kept source, with the same metadata as the bounded Reference shelf."""
        row = self._conn.execute(
            "SELECT payload, first_seen_at, reference_at, reference_note FROM items "
            "WHERE id = ? AND reference_at IS NOT NULL",
            (item_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "item": _hydrated(row),
            "reference_at": row["reference_at"],
            "reference_note": row["reference_note"] or "",
        }

    # --- broad, mutually exclusive subject categories -----------------------

    # Membership rows live ONLY here — never in the item payload — so a source re-ingest can't
    # clobber them. Every read below hides tombstoned rows (``removed_at IS NOT NULL``); only
    # ``assign_collection`` looks at them, to enforce one live category and refuse resurrection.

    def assign_collection(
        self,
        item_id: str,
        collection: str,
        *,
        source: str = "auto",
        note: Optional[str] = None,
    ) -> bool:
        """Put one item in one category. True if a NEW live membership was written.

        Returns False — writing nothing — when the pair is already live, or when the operator has
        removed it before (a tombstone row). A different live category raises ``ValueError``.
        That refusal is what makes a nightly re-classification safe to run.

        An operator assignment (``source='operator'``) DOES clear its own tombstone, because putting
        an item back in a category by hand is an explicit reversal of the earlier removal.
        """
        with self._tx() as conn:
            row = conn.execute(
                "SELECT removed_at FROM collection_members WHERE item_id = ? AND collection = ?",
                (item_id, collection),
            ).fetchone()
            if row is not None and row["removed_at"] is None:
                return False  # already in this category

            live = conn.execute(
                "SELECT collection FROM collection_members "
                "WHERE item_id = ? AND collection != ? AND removed_at IS NULL",
                (item_id, collection),
            ).fetchone()
            if live is not None:
                raise ValueError(
                    f"Item {item_id!r} already belongs to category {live['collection']!r}; "
                    f"cannot assign category {collection!r}"
                )

            if row is not None:
                if source != "operator":
                    return False  # tombstoned: auto must never resurrect
                conn.execute(
                    "UPDATE collection_members SET removed_at = NULL, assigned_at = ?, "
                    "source = ?, note = ? WHERE item_id = ? AND collection = ?",
                    (_iso(utcnow()), source, note, item_id, collection),
                )
                return True

            conn.execute(
                "INSERT INTO collection_members (item_id, collection, assigned_at, source, note) "
                "VALUES (?,?,?,?,?)",
                (item_id, collection, _iso(utcnow()), source, note),
            )
            return True

    def remove_collection(self, item_id: str, collection: str) -> bool:
        """Take an item off a shelf, leaving a tombstone. True if a live membership was removed.

        The row is KEPT with ``removed_at`` stamped — deleting it would let the next auto pass
        re-assign exactly what the operator just rejected. Idempotent: removing twice returns False.
        """
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE collection_members SET removed_at = ? "
                "WHERE item_id = ? AND collection = ? AND removed_at IS NULL",
                (_iso(utcnow()), item_id, collection),
            )
            return cur.rowcount > 0

    _MEMBER_SQL = (
        "SELECT i.payload, i.first_seen_at, m.collection, m.assigned_at, m.source, m.note "
        "FROM collection_members m JOIN items i ON i.id = m.item_id "
        "WHERE m.collection = ? AND m.removed_at IS NULL "
        "ORDER BY m.assigned_at DESC, m.item_id ASC LIMIT ?"
    )

    def list_collection_members(
        self, collection: str, *, limit: int = 100
    ) -> list[IntelItem]:
        """Live members of one shelf as items, newest-assigned first."""
        rows = self._conn.execute(self._MEMBER_SQL, (collection, limit)).fetchall()
        return [_hydrated(r) for r in rows]

    def list_collection_entries(
        self, collection: str, *, limit: int = 100
    ) -> list[dict]:
        """Same rows as ``list_collection_members``, plus the membership columns the UI shows.

        Each dict: ``item`` (IntelItem) + ``collection`` / ``assigned_at`` / ``source`` / ``note``.
        Mirrors ``list_reference``: store-only columns never live on the item payload, so a view
        that needs them (why/when/how an item landed on a shelf) has to read them alongside.
        """
        rows = self._conn.execute(self._MEMBER_SQL, (collection, limit)).fetchall()
        return [
            {
                "item": _hydrated(r),
                "collection": r["collection"],
                "assigned_at": r["assigned_at"],
                "source": r["source"],
                "note": r["note"] or "",
            }
            for r in rows
        ]

    def list_collections(self) -> list[dict]:
        """Every shelf that currently holds something: ``{slug, count, latest}``, fullest-recent first.

        Only shelves with live members appear — a slug defined in configs/collections.json but not
        yet filled is absent here, so callers that need the full definition list read the config.
        """
        rows = self._conn.execute(
            "SELECT collection AS slug, COUNT(*) AS count, MAX(assigned_at) AS latest "
            "FROM collection_members WHERE removed_at IS NULL "
            "GROUP BY collection ORDER BY latest DESC"
        ).fetchall()
        return [
            {"slug": r["slug"], "count": r["count"], "latest": r["latest"]}
            for r in rows
        ]

    def list_collection_candidates(
        self, *, since_iso: Optional[str] = None, limit: int = 5000
    ) -> list[dict]:
        """Items the auto-classifier may look at: no live membership yet, newest first.

        Returns ``{"item": IntelItem, "reference_at": str|None}`` — ``reference_at`` is an items
        COLUMN, not a payload field, and the classifier's eligibility floor needs it, so it is
        carried out alongside the item rather than re-queried per row.

        ``since_iso`` bounds the window on ``first_seen_at`` (never ``captured_at``, which a re-fetch
        moves) but ALWAYS lets kept/reference items through regardless of age — an item the operator
        deliberately kept belongs on a shelf whenever the shelves were introduced. The relevance /
        source_kind parts of the floor are applied by the caller, because they read
        the JSON payload. ``limit`` is a scan cap, not the run's assignment budget.
        """
        rows = self._conn.execute(
            "SELECT i.payload, i.first_seen_at, i.reference_at FROM items i "
            "WHERE NOT EXISTS (SELECT 1 FROM collection_members m "
            "                  WHERE m.item_id = i.id AND m.removed_at IS NULL) "
            "  AND (? IS NULL OR i.first_seen_at >= ? OR i.reference_at IS NOT NULL) "
            f"  AND {_MODEL_ITEM_SQL} "
            "ORDER BY i.first_seen_at DESC LIMIT ?",
            (since_iso, since_iso, limit),
        ).fetchall()
        return [{"item": _hydrated(r), "reference_at": r["reference_at"]} for r in rows]

    # --- collection runs -----------------------------------------------------

    def last_success_at(
        self, sources: Optional[tuple[str, ...]] = None
    ) -> Optional[str]:
        """ISO time of the most recent successful collection run (optionally per source set).

        Downstream consumers can use this timestamp to check whether the store is fresh before
        acting on it.
        """
        sql = "SELECT MAX(finished_at) AS t FROM collection_runs WHERE status = 'ok'"
        params: list[Any] = []
        if sources:
            sql += f" AND source IN ({','.join('?' * len(sources))})"
            params = list(sources)
        row = self._conn.execute(sql, params).fetchone()
        return row["t"] if row and row["t"] else None

    def start_run(self, source: str) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO collection_runs (source, started_at, status) VALUES (?,?, 'running')",
                (source, _iso(utcnow())),
            )
        return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: int,
        *,
        items_seen: int = 0,
        items_new: int = 0,
        status: str = "ok",
        error: Optional[str] = None,
    ) -> None:
        with self._tx() as conn:
            conn.execute(
                """UPDATE collection_runs
                   SET finished_at = ?, status = ?, items_seen = ?, items_new = ?, error = ?
                   WHERE id = ?""",
                (_iso(utcnow()), status, items_seen, items_new, error, run_id),
            )

    # --- source-level Library actions -------------------------------------------------------

    def request_library_action(
        self,
        subject_kind: str,
        subject_id: str,
        action_kind: str,
        *,
        destination: str = "",
        actor: str = "operator",
    ) -> LibraryAction:
        """Create or retry one durable action on a stored item (``subject_kind`` ``item``)."""
        subject_kind = subject_kind.strip()
        subject_id = subject_id.strip()
        destination = destination.strip()
        if subject_kind != "item":
            raise ValueError(f"invalid Library subject kind: {subject_kind}")
        if not subject_id:
            raise ValueError("Library subject id is required")
        if action_kind not in {"keep", "send_candidate", "track", "queue"}:
            raise ValueError(f"invalid Library action kind: {action_kind}")
        material = f"{subject_kind}\0{subject_id}\0{action_kind}\0{destination}"
        key = hashlib.sha256(material.encode("utf-8")).hexdigest()
        now = _iso(utcnow())
        with self._tx() as conn:
            subject = conn.execute("SELECT 1 FROM items WHERE id = ?", (subject_id,)).fetchone()
            if subject is None:
                raise KeyError(f"unknown Library item: {subject_id}")

            row = conn.execute(
                "SELECT * FROM library_actions "
                "WHERE subject_kind = ? AND subject_id = ? "
                "AND action_kind = ? AND destination = ?",
                (subject_kind, subject_id, action_kind, destination),
            ).fetchone()
            if row and row["delivery_state"] in {"pending", "succeeded"}:
                return LibraryAction.from_row(row)
            if row:
                conn.execute(
                    "UPDATE library_actions SET delivery_state = 'pending', receipt = '', "
                    "error = '', updated_at = ? WHERE id = ?",
                    (now, row["id"]),
                )
                action_id = int(row["id"])
                event_kind = "retried"
                from_state = row["delivery_state"]
            else:
                cur = conn.execute(
                    "INSERT INTO library_actions "
                    "(subject_kind, subject_id, action_kind, destination, delivery_state, "
                    "idempotency_key, receipt, error, requested_at, updated_at) "
                    "VALUES (?,?,?,?,'pending',?,'','',?,?)",
                    (
                        subject_kind,
                        subject_id,
                        action_kind,
                        destination,
                        key,
                        now,
                        now,
                    ),
                )
                if cur.lastrowid is None:
                    raise RuntimeError("SQLite did not return a Library action id")
                action_id = int(cur.lastrowid)
                event_kind = "requested"
                from_state = ""
            conn.execute(
                "INSERT INTO library_action_events "
                "(action_id, event_kind, from_state, to_state, actor, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (action_id, event_kind, from_state, "pending", actor, now),
            )
            result = conn.execute(
                "SELECT * FROM library_actions WHERE id = ?", (action_id,)
            ).fetchone()
            return LibraryAction.from_row(result)

    def transition_library_action(
        self,
        action_id: int,
        *,
        expected_state: str = "pending",
        state: str,
        actor: str,
        receipt: str = "",
        error: str = "",
    ) -> bool:
        """Compare-and-set a Library action and record its immutable transition event."""
        if state not in {"succeeded", "failed"}:
            raise ValueError(f"invalid terminal Library action state: {state}")
        if state == "succeeded" and not receipt.strip():
            raise ValueError("a succeeded Library action requires a receipt")
        if state == "failed" and not error.strip():
            raise ValueError("a failed Library action requires an error")
        now = _iso(utcnow())
        with self._tx() as conn:
            row = conn.execute(
                "SELECT delivery_state, receipt, error FROM library_actions WHERE id = ?",
                (action_id,),
            ).fetchone()
            if row is None:
                return False
            if row["delivery_state"] in {"succeeded", "failed"}:
                return (
                    row["delivery_state"] == state
                    and row["receipt"] == receipt
                    and row["error"] == error
                )
            if row["delivery_state"] != expected_state:
                return False
            cur = conn.execute(
                "UPDATE library_actions SET delivery_state = ?, receipt = ?, error = ?, "
                "updated_at = ? WHERE id = ? AND delivery_state = ?",
                (state, receipt, error, now, action_id, expected_state),
            )
            if cur.rowcount != 1:
                return False
            conn.execute(
                "INSERT INTO library_action_events "
                "(action_id, event_kind, from_state, to_state, actor, receipt, error, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    action_id,
                    "transitioned",
                    expected_state,
                    state,
                    actor,
                    receipt,
                    error,
                    now,
                ),
            )
            return True

    def list_library_actions_for_subjects(
        self, subjects: Iterable[tuple[str, str]]
    ) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Read all actions for many typed subjects without one query per Library card."""
        keys = list(dict.fromkeys((kind.strip(), id.strip()) for kind, id in subjects))
        result: dict[tuple[str, str], list[dict[str, Any]]] = {key: [] for key in keys}
        for start in range(0, len(keys), 200):
            chunk = keys[start : start + 200]
            if not chunk:
                continue
            where = " OR ".join("(subject_kind = ? AND subject_id = ?)" for _ in chunk)
            params = tuple(value for key in chunk for value in key)
            rows = self._conn.execute(
                f"SELECT * FROM library_actions WHERE {where} "
                "ORDER BY updated_at DESC, id DESC",
                params,
            ).fetchall()
            for row in rows:
                key = (row["subject_kind"], row["subject_id"])
                result.setdefault(key, []).append(dict(row))
        return result

    def list_valuable_items(
        self, *, floor: float, save_kinds: Sequence[str]
    ) -> list[dict]:
        """Every model-allowed item that is a deliberate save (``save_kinds``), a kept reference,
        or scored ``relevance_to_me`` (else ``relevance``) >= ``floor``; newest first. Filtered in
        SQL over the whole store, so an old save is never hidden behind newer items. Each dict:
        ``item`` plus the store-only ``reference_at`` / ``reference_note``."""
        kinds = list(save_kinds)
        marks = ",".join("?" * len(kinds)) or "NULL"
        rows = self._conn.execute(
            "SELECT payload, first_seen_at, reference_at, reference_note FROM items i "
            f"WHERE {_MODEL_ITEM_SQL} AND (i.source_kind IN ({marks}) "
            "OR i.reference_at IS NOT NULL "
            "OR CAST(COALESCE(json_extract(i.payload, '$.scores.relevance_to_me'), "
            "json_extract(i.payload, '$.scores.relevance'), 0) AS REAL) >= ?) "
            "ORDER BY i.first_seen_at DESC, i.id",
            (*kinds, floor),
        ).fetchall()
        return [
            {"item": _hydrated(r), "reference_at": r["reference_at"],
             "reference_note": r["reference_note"] or ""}
            for r in rows
        ]

    # --- library documents (wiki mirror) ------------------------------------

    def upsert_library_document(
        self,
        *,
        id: str,
        doc_kind: str,
        tier: Optional[str],
        path: str,
        title: str,
        description: str = "",
        source_url: Optional[str] = None,
        tags: Iterable[str] = (),
        body_md: str = "",
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
    ) -> bool:
        """Insert or update one mirrored document; True when newly inserted."""
        now = _iso(utcnow())
        with self._tx() as conn:
            is_new = conn.execute(
                "SELECT 1 FROM library_documents WHERE id = ?", (id,)
            ).fetchone() is None
            conn.execute(
                """
                INSERT INTO library_documents (
                    id, doc_kind, tier, path, title, description, source_url, tags, body_md,
                    created_at, updated_at, synced_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET
                    doc_kind = excluded.doc_kind, tier = excluded.tier, path = excluded.path,
                    title = excluded.title, description = excluded.description,
                    source_url = excluded.source_url, tags = excluded.tags,
                    body_md = excluded.body_md, created_at = excluded.created_at,
                    updated_at = excluded.updated_at, synced_at = excluded.synced_at
                """,
                (id, doc_kind, tier, path, title, description, source_url,
                 json.dumps(list(tags)), body_md, created_at, updated_at, now),
            )
        return is_new

    @staticmethod
    def _library_doc_row(r: sqlite3.Row) -> dict:
        d = dict(r)
        try:
            d["tags"] = json.loads(d["tags"]) if d["tags"] else []
        except (TypeError, json.JSONDecodeError):
            d["tags"] = []
        return d

    def list_library_documents(
        self, *, doc_kind: Optional[str] = None, limit: int = 500
    ) -> list[dict]:
        """Mirrored documents, newest ``updated_at`` (else ``created_at``) first; tags decoded."""
        sql = "SELECT * FROM library_documents"
        params: list[Any] = []
        if doc_kind:
            sql += " WHERE doc_kind = ?"
            params.append(doc_kind)
        sql += " ORDER BY COALESCE(updated_at, created_at) DESC, id ASC LIMIT ?"
        params.append(limit)
        return [self._library_doc_row(r) for r in self._conn.execute(sql, params).fetchall()]

    def get_library_document(self, doc_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM library_documents WHERE id = ?", (doc_id,)
        ).fetchone()
        return self._library_doc_row(row) if row else None

    def prune_library_documents(self, doc_kind: str, keep_ids: Iterable[str]) -> int:
        """Delete ``doc_kind`` rows not in ``keep_ids`` (pages deleted or moved since the last
        sync). Returns rows removed."""
        keep = list(keep_ids)
        with self._tx() as conn:
            before = conn.total_changes
            if not keep:
                conn.execute("DELETE FROM library_documents WHERE doc_kind = ?", (doc_kind,))
            else:
                marks = ",".join("?" * len(keep))
                conn.execute(
                    f"DELETE FROM library_documents WHERE doc_kind = ? AND id NOT IN ({marks})",
                    (doc_kind, *keep),
                )
            return conn.total_changes - before

    # --- focus ---------------------------------------------------------------
    # Read-only projections for ``intel.focus``. Area matching lives there; these return only the
    # signals it needs.

    def _focus_notebook_scope(self, section: str) -> tuple[str, str, list[Any]]:
        """``(FROM … WHERE …, lead-time SQL, params)`` for one Focus notebook section.

        ``saves``: deliberate-save lanes and kept references of any lane, timed by
        ``_FOCUS_LEAD_AT_SQL``; an X story is one row, its primary (members folded into it share
        its brief and are counted as ``story_members``)."""
        if section == "saves":
            save_marks = ",".join("?" for _ in FOCUS_SAVE_KINDS)
            return (
                "FROM items i LEFT JOIN inbox_item_analyses a "
                "ON a.item_id=i.id AND a.status='analysed' "
                "LEFT JOIN briefs b ON b.item_id=i.id "
                f"WHERE (i.source_kind IN ({save_marks}) OR i.reference_at IS NOT NULL) "
                "AND NOT EXISTS (SELECT 1 FROM item_stories st "
                "WHERE st.item_id = i.id AND st.folded_into <> '')",
                _FOCUS_LEAD_AT_SQL,
                list(FOCUS_SAVE_KINDS),
            )
        raise ValueError(f"unknown Focus notebook section: {section}")

    def focus_notebook_rows(
        self,
        areas_of: Callable[..., str],
        *,
        section: str,
        area: str,
        words: Sequence[str] = (),
        limit: int,
        offset: int,
    ) -> tuple[int, list[dict[str, Any]]]:
        """One page of an area's notebook section, newest first, and the section's match total.

        ``areas_of(topic_tag, focus_areas, focus_classified, title, save_tags)`` returns the
        item's area keys as a JSON list. Every lower-case ``words`` entry must appear in the title
        or the stored brief/extraction. Only the page's rows read their payload (the fallback text
        for an item without a brief)."""
        scope, at_sql, params = self._focus_notebook_scope(section)
        search = "".join(
            " AND (instr(lower(COALESCE(i.title, '')), ?) > 0 "
            "OR instr(lower(COALESCE(b.brief_md, '')), ?) > 0)"
            for _ in words
        )
        matched = (
            f"WITH matched AS (SELECT i.id, {at_sql} AS at, {_FOCUS_AREAS_OF_SQL} AS areas "
            f"{scope}{search}) "
        )
        where = "WHERE EXISTS (SELECT 1 FROM json_each(matched.areas) WHERE value = ?)"
        query_params = (*params, *(w for word in words for w in (word, word)), area)
        self._conn.create_function("focus_areas_of", 5, areas_of, deterministic=True)
        try:
            found = self._conn.execute(
                f"{matched}SELECT id, at, COUNT(*) OVER () AS total FROM matched {where} "
                "ORDER BY julianday(at) DESC, id DESC LIMIT ? OFFSET ?",
                (*query_params, limit, offset),
            ).fetchall()
            if not found:
                total = 0 if not offset else int(self._conn.execute(
                    f"{matched}SELECT COUNT(*) AS n FROM matched {where}", query_params
                ).fetchone()["n"])
                return total, []
        finally:
            self._conn.create_function("focus_areas_of", 5, None)
        details = {
            row["id"]: dict(row)
            for row in self._conn.execute(
                "SELECT i.id, i.title, i.url, i.source, i.source_kind, i.reference_at, "
                "substr(b.brief_md, 1, 2000) AS brief_head, "
                "(SELECT COUNT(*) FROM item_stories st WHERE st.folded_into = i.id) "
                "AS story_members, "
                "CASE WHEN trim(COALESCE(b.brief_md, '')) = '' THEN substr(COALESCE("
                "NULLIF(trim(json_extract(i.payload, '$.summary')), ''), "
                "json_extract(i.payload, '$.text'), ''), 1, 1200) ELSE '' END AS text_head "
                "FROM items i LEFT JOIN briefs b ON b.item_id=i.id "
                "WHERE i.id IN (SELECT value FROM json_each(?))",
                (json.dumps([row["id"] for row in found]),),
            )
        }
        return int(found[0]["total"]), [
            {**details[row["id"]], "at": row["at"]} for row in found if row["id"] in details
        ]

    def focus_notebook_counts(
        self, areas_of: Callable[..., str], *, section: str
    ) -> dict[str, int]:
        """One notebook section's item count per distinct area assignment: the ``areas_of`` JSON
        key list (``"[]"`` = no area) mapped to how many items have exactly that assignment."""
        scope, _at_sql, params = self._focus_notebook_scope(section)
        self._conn.create_function("focus_areas_of", 5, areas_of, deterministic=True)
        try:
            return {
                row["areas"]: int(row["n"])
                for row in self._conn.execute(
                    f"SELECT areas, COUNT(*) AS n FROM (SELECT {_FOCUS_AREAS_OF_SQL} AS areas "
                    f"{scope}) GROUP BY areas",
                    params,
                )
            }
        finally:
            self._conn.create_function("focus_areas_of", 5, None)

    def get_item_focus_areas(self, item_id: str) -> Optional[list[str]]:
        """Known assignment ([] means reviewed/no match); None means never classified."""
        row = self._conn.execute(
            "SELECT focus_areas, focus_classified FROM inbox_item_analyses "
            "WHERE item_id = ? AND status = 'analysed'",
            (item_id,),
        ).fetchone()
        if row is None or not row["focus_classified"]:
            return None
        try:
            return _focus_area_keys(json.loads(row["focus_areas"] or "[]"))
        except json.JSONDecodeError:
            return []

    def result_focus_areas(self, result_id: str) -> list[str]:
        """The card's Focus area keys, distinct and in order: its Focus proposals' areas (any
        mode, newest first), else the analysed ``focus_areas`` of its evidence (primary first).
        A General proposal (blank area) names none."""
        keys = [
            row["area"] for row in self._conn.execute(
                "SELECT area FROM focus_proposals WHERE inbox_result_id = ? AND area != '' "
                "ORDER BY updated_at DESC, id DESC",
                (result_id,),
            )
        ]
        if not keys:
            for row in self._conn.execute(
                "SELECT a.focus_areas FROM inbox_result_evidence e "
                "JOIN inbox_item_analyses a ON a.item_id = e.item_id "
                "WHERE e.result_id = ? AND a.status = 'analysed' AND a.focus_classified "
                "ORDER BY e.evidence_role = 'primary' DESC, e.id",
                (result_id,),
            ):
                try:
                    keys += _focus_area_keys(json.loads(row["focus_areas"] or "[]"))
                except json.JSONDecodeError:
                    continue
        return list(dict.fromkeys(keys))

    # --- focus proposals ------------------------------------------------------
    # Runs, proposals and save verdicts live outside the Inbox; ``admit_focus_proposal`` is the
    # one path from a live proposal to an Inbox card. Dry-run proposals never reach the Inbox.

    def start_focus_review_run(
        self, area: str, mode: str, *, window_start: Optional[str], window_end: Optional[str]
    ) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO focus_review_runs "
                "(area, mode, window_start, window_end, started_at, status) "
                "VALUES (?,?,?,?,?,'running')",
                (area, mode, window_start, window_end, _iso(utcnow())),
            )
        return int(cur.lastrowid)

    def finish_focus_review_run(
        self,
        run_id: int,
        *,
        status: str,
        error: str = "",
        lead_ids: Iterable[str] = (),
        raw_output: str = "",
    ) -> None:
        if status not in ("ok", "failed"):
            raise ValueError(f"invalid focus review run status: {status}")
        with self._tx() as conn:
            conn.execute(
                "UPDATE focus_review_runs SET status = ?, finished_at = ?, error = ?, "
                "lead_ids = ?, raw_output = ? WHERE id = ?",
                (status, _iso(utcnow()), error, json.dumps(list(lead_ids)), raw_output, run_id),
            )

    def bookmark_proposal_cards(self, source_ids: Iterable[str]) -> list[dict[str, Any]]:
        """Existing decision cards citing any requested source, including human-closed cards.

        This deliberately has no Active/date filter: regrouping an old bookmark must not
        bypass its disposition. Historical automatic cards are returned without conversion.
        """
        ids = list(dict.fromkeys(source_ids))
        if not ids:
            return []
        rows = self._conn.execute(
            "SELECT r.id, r.review_state, r.archived_at, r.route_mode, r.inbox_admission, "
            "json_group_array(e.item_id) AS source_item_ids "
            "FROM inbox_results r JOIN inbox_result_evidence e ON e.result_id = r.id "
            "WHERE r.inbox_admission = 'decision' "
            "AND e.item_id IN (SELECT value FROM json_each(?)) "
            "GROUP BY r.id ORDER BY r.created_at, r.id",
            (json.dumps(ids),),
        ).fetchall()
        return [{**dict(row), "source_item_ids": _json_list(row["source_item_ids"])}
                for row in rows]

    def bookmark_action_cards(self, kind: str, project: str) -> list[dict[str, Any]]:
        """Daily-bookmark cards for exact-action/thread matching, including closed cards."""
        rows = self._conn.execute(
            "SELECT r.*, p.proposal, p.source_item_ids FROM focus_proposals p "
            "JOIN inbox_results r ON r.id = p.inbox_result_id "
            "WHERE p.mode = 'live' AND p.area = '' AND p.identity_key LIKE 'bookmark:%' "
            "AND p.kind = ? AND p.project = ? ORDER BY r.created_at, r.id",
            (kind, project),
        ).fetchall()
        return [{**dict(row), "source_item_ids": _json_list(row["source_item_ids"])}
                for row in rows]

    def upsert_focus_proposal(
        self, proposal: dict[str, Any], *, run_id: int, area: str, mode: str
    ) -> tuple[str, list[str]]:
        """Insert or refresh one proposal by ``(mode, area, identity_key)``.

        Returns ``(id, added)``: the cited source ids this proposal had not cited before (all of
        them for a new proposal). Sources accumulate across refreshes; a refresh keeps
        ``created_at`` and any linked Inbox result.
        """
        if mode not in ("dry_run", "live"):
            raise ValueError(f"invalid focus review mode: {mode}")
        proposal_id = focus_proposal_id(mode, area, proposal["identity_key"])
        importance = proposal.get("importance") or "medium"
        if importance not in IMPORTANCE_LEVELS:
            raise ValueError(f"invalid proposal importance: {importance}")
        now = _iso(utcnow())
        with self._tx() as conn:
            prior = conn.execute(
                "SELECT source_item_ids, source_urls FROM focus_proposals WHERE id = ?",
                (proposal_id,),
            ).fetchone()
            known_ids = _json_list(prior["source_item_ids"]) if prior else []
            known_urls = _json_list(prior["source_urls"]) if prior else []
            added = [i for i in dict.fromkeys(proposal.get("source_item_ids") or [])
                     if i not in known_ids]
            urls = list(dict.fromkeys([*known_urls, *(proposal.get("source_urls") or [])]))
            # change_md/why_fits/trial belong to the old card format; a refresh clears them.
            # importance/check_question come from triage; other proposers default to medium/''.
            conn.execute(
                "INSERT INTO focus_proposals (id, area, mode, identity_key, run_id, kind, title, "
                "what_it_is, proposal, decision_question, project, change_md, why_fits, trial, "
                "evidence, evidence_status, already_have, expires_on, source_item_ids, "
                "source_urls, importance, check_question, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,'','','',?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET run_id = excluded.run_id, kind = excluded.kind, "
                "title = excluded.title, what_it_is = excluded.what_it_is, "
                "proposal = excluded.proposal, decision_question = excluded.decision_question, "
                "project = excluded.project, change_md = '', why_fits = '', trial = '', "
                "evidence = excluded.evidence, evidence_status = excluded.evidence_status, "
                "already_have = excluded.already_have, "
                "expires_on = excluded.expires_on, source_item_ids = excluded.source_item_ids, "
                "source_urls = excluded.source_urls, importance = excluded.importance, "
                "check_question = excluded.check_question, updated_at = excluded.updated_at",
                (
                    proposal_id, area, mode, proposal["identity_key"], run_id, proposal["kind"],
                    proposal["title"], proposal["what_it_is"], proposal["proposal"],
                    proposal["decision_question"], proposal.get("project", ""),
                    proposal["evidence"], proposal["evidence_status"],
                    proposal.get("already_have", ""), proposal.get("expires_on") or None,
                    json.dumps([*known_ids, *added], ensure_ascii=False),
                    json.dumps(urls, ensure_ascii=False), importance,
                    proposal.get("check_question") or "", now, now,
                ),
            )
        return proposal_id, added

    def admit_focus_proposal(
        self, proposal_id: str, *, new_source_ids: Iterable[str], route_mode: str = "manual",
        show_me: bool = False,
    ) -> str:
        """Admit one live proposal as an Inbox Decision card; returns the card id.

        One card per proposal, linked by ``focus_proposals.inbox_result_id``. Cited ``items`` rows
        are its evidence (primary: first cited save, else first cited item).
        A refresh rewrites the card; a newly cited source also reopens a seen or dismissed card.
        Archived cards stay closed. Dry-run proposals never reach the Inbox. ``auto_candidate``
        (batch triage: a clear project owner) lets the automatic project-route delivery file it.
        ``show_me`` keeps an auto-filed card in the default Active view; a refresh takes the
        latest value. A card whose evidence includes a deliberate save (``FOCUS_SAVE_KINDS``) is
        always ``show_me``. The card takes the proposal's ``importance`` and ``check_question``
        when created or refreshed by new sources; proposals without them are medium with no check.
        """
        if route_mode not in RESULT_ROUTE_MODES:
            raise ValueError(f"invalid route_mode: {route_mode}")
        # The intent vocabulary live ingestion assigns; imported here to keep store import-light.
        from .inbox_analysis import source_intent_for_kind

        fresh = set(new_source_ids)
        now = _iso(utcnow())
        save_marks = ",".join("?" for _ in FOCUS_SAVE_KINDS)
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM focus_proposals WHERE id = ?", (proposal_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown Focus proposal: {proposal_id}")
            if row["mode"] != "live":
                raise ValueError("only live Focus proposals are admitted to the Inbox")
            cited = _json_list(row["source_item_ids"])
            found = {
                r["id"]: r for r in conn.execute(
                    "SELECT id, source_kind, "
                    f"(source_kind IN ({save_marks}) OR reference_at IS NOT NULL) AS is_save "
                    "FROM items WHERE id IN (SELECT value FROM json_each(?))",
                    (*FOCUS_SAVE_KINDS, json.dumps(cited)),
                )
            }
            items = [found[i] for i in cited if i in found]
            primary = next((r["id"] for r in items if r["is_save"]), items[0]["id"] if items else None)
            key = f"focus:{row['area']}:{row['identity_key']}"
            # Plain text for the project TODO note and search; the Inbox renders the fields.
            proposal_line = row["proposal"]
            if not proposal_line.startswith("Review the original source"):
                proposal_line += f" {REVIEW_ORIGINAL_LINE}"
            body = [
                row["what_it_is"],
                f"Proposal{' → ' + row['project'] if row['project'] else ''}: {proposal_line}",
            ]
            if row["already_have"]:
                body.append(f"Already have: {row['already_have']}")
            if row["expires_on"]:
                body.append(f"Expires: {row['expires_on']}")
            check_question = row["check_question"]
            draft = InboxResultDraft(
                category="project_change", domain="general", subject_identity=key,
                title=row["title"], body="\n\n".join(body),
                decision_question=row["decision_question"],
                admission_reason=(f"Focus review proposal for {row['area']}." if row["area"]
                                  else "Triage proposal."),
                importance=row["importance"],
                claim_status="supported" if row["evidence_status"] == "measured" else "unverified",
                suggested_destination=row["project"], route_mode=route_mode,
            )
            result_id = row["inbox_result_id"]
            card = conn.execute(
                "SELECT archived_at FROM inbox_results WHERE id = ?", (result_id,)
            ).fetchone() if result_id else None
            # The operator saved it, so the operator hears about it: a card built on an X bookmark
            # or YouTube playlist save stays in the default view, also after a refresh.
            show_me = show_me or any(r["source_kind"] in FOCUS_SAVE_KINDS for r in items) or (
                card is not None and conn.execute(
                    "SELECT 1 FROM inbox_result_evidence e JOIN items i ON i.id = e.item_id "
                    f"WHERE e.result_id = ? AND i.source_kind IN ({save_marks}) LIMIT 1",
                    (result_id, *FOCUS_SAVE_KINDS),
                ).fetchone() is not None
            )
            if card is None:
                result_id = make_inbox_result_id("", key)
                conn.execute(
                    "INSERT INTO inbox_results (id, canonical_key, category, domain, "
                    "subject_identity, title, body, decision_question, admission_reason, "
                    "inbox_admission, importance, result_kind, route_mode, suggested_destination, "
                    "review_state, show_me, check_question, created_at, updated_at) "
                    "VALUES (?,?,?,?,?,?,?,?,?,'decision',?,'new',?,?,'new',?,?,?,?)",
                    (
                        result_id, key, draft.category, draft.domain, key, draft.title,
                        draft.body, draft.decision_question, draft.admission_reason,
                        draft.importance, draft.route_mode, draft.suggested_destination,
                        int(show_me), check_question, now, now,
                    ),
                )
                conn.execute(
                    "UPDATE focus_proposals SET inbox_result_id = ? WHERE id = ?",
                    (result_id, proposal_id),
                )
            elif card["archived_at"] is not None:
                return result_id
            for item in items:
                conn.execute(
                    "INSERT OR IGNORE INTO inbox_result_evidence (result_id, item_id, "
                    "evidence_role, source_intent, claim_status, claim_text, created_at) "
                    "VALUES (?,?,?,?,?,'',?)",
                    (
                        result_id, item["id"],
                        "primary" if card is None and item["id"] == primary else "supporting",
                        source_intent_for_kind(item["source_kind"]), draft.claim_status, now,
                    ),
                )
            if card is None:
                return result_id
            new_sources = [i for i in cited if i in fresh]
            if new_sources:
                # New evidence is a new judgment: the refresh takes the proposal's importance and
                # check question.
                self._refresh_inbox_result(
                    conn, result_id, draft, primary_item_id=primary,
                    reason="Focus review cited new source(s): " + ", ".join(new_sources), now=now,
                )
                conn.execute(
                    "UPDATE inbox_results SET check_question = ? WHERE id = ?",
                    (check_question, result_id),
                )
            else:
                # Same sources: keep the card's importance and check question.
                conn.execute(
                    "UPDATE inbox_results SET title = ?, body = ?, decision_question = ?, "
                    "suggested_destination = ?, updated_at = ? WHERE id = ?",
                    (draft.title, draft.body, draft.decision_question,
                     draft.suggested_destination, now, result_id),
                )
            conn.execute("UPDATE inbox_results SET show_me = ? WHERE id = ?",
                         (int(show_me), result_id))
        return result_id

    def upsert_focus_save_verdict(
        self,
        *,
        item_id: str,
        area: str,
        mode: str,
        run_id: int,
        verdict: str,
        reason: str,
        proposal_id: Optional[str] = None,
    ) -> None:
        """The latest verdict for one save in one area and mode replaces any earlier one."""
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO focus_save_verdicts (item_id, area, mode, run_id, verdict, reason, "
                "proposal_id, created_at) VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(item_id, area, mode) DO UPDATE SET run_id = excluded.run_id, "
                "verdict = excluded.verdict, reason = excluded.reason, "
                "proposal_id = excluded.proposal_id, created_at = excluded.created_at",
                (item_id, area, mode, run_id, verdict, reason, proposal_id, _iso(utcnow())),
            )

    def _focus_sources(self, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        """Display fields for proposal sources."""
        wanted = json.dumps(list(dict.fromkeys(ids)))
        save_marks = ",".join("?" for _ in FOCUS_SAVE_KINDS)
        found: dict[str, dict[str, Any]] = {}
        for row in self._conn.execute(
            "SELECT id, title, url, source, source_kind, COALESCE(author, '') AS author, "
            f"(source_kind IN ({save_marks}) OR reference_at IS NOT NULL) AS is_save "
            "FROM items WHERE id IN (SELECT value FROM json_each(?))",
            (*FOCUS_SAVE_KINDS, wanted),
        ):
            found[row["id"]] = {**dict(row), "is_save": bool(row["is_save"])}
        return found

    def list_focus_proposals(
        self,
        area: str,
        *,
        modes: tuple[str, ...] = ("live", "dry_run"),
        limit: int = 50,
        for_model: bool = False,
    ) -> list[dict[str, Any]]:
        """Newest-first proposals for one area with linked Inbox state and resolved sources."""
        if not modes or limit <= 0:
            return []
        marks = ",".join("?" for _ in modes)
        eligibility = (
            "AND NOT EXISTS (SELECT 1 FROM json_each(p.source_item_ids) s "
            f"LEFT JOIN items i ON i.id = s.value WHERE NOT ({_MODEL_ITEM_SQL})) "
            if for_model else ""
        )
        rows = [
            dict(row)
            for row in self._conn.execute(
                "SELECT p.*, COALESCE(r.review_state, '') AS review_state "
                "FROM focus_proposals p LEFT JOIN inbox_results r ON r.id = p.inbox_result_id "
                f"WHERE p.area = ? AND p.mode IN ({marks}) "
                f"{eligibility}"
                "ORDER BY p.updated_at DESC, p.id DESC LIMIT ?",
                (area, *modes, limit),
            )
        ]
        for row in rows:
            row["source_item_ids"] = _json_list(row["source_item_ids"])
            row["source_urls"] = _json_list(row["source_urls"])
        sources = self._focus_sources(i for row in rows for i in row["source_item_ids"])
        for row in rows:
            row["sources"] = [sources[i] for i in row["source_item_ids"] if i in sources]
        return rows

    def focus_proposals_for_results(
        self, result_ids: Iterable[str]
    ) -> dict[str, dict[str, Any]]:
        """The Focus proposal behind each admitted Inbox card, with its resolved sources."""
        rows = [
            dict(row)
            for row in self._conn.execute(
                "SELECT id, area, identity_key, inbox_result_id, source_item_ids, kind, "
                "what_it_is, proposal, project, already_have, evidence_status, evidence "
                "FROM focus_proposals WHERE inbox_result_id IN (SELECT value FROM json_each(?))",
                (json.dumps(list(dict.fromkeys(result_ids))),),
            )
        ]
        for row in rows:
            row["source_item_ids"] = _json_list(row["source_item_ids"])
        sources = self._focus_sources(i for row in rows for i in row["source_item_ids"])
        return {
            row["inbox_result_id"]: {
                **row, "sources": [sources[i] for i in row["source_item_ids"] if i in sources]
            }
            for row in rows
        }

    # --- batch triage -----------------------------------------------------------------------
    # One run record per triage call; per-item buckets for ok runs; the urgent push ledger.

    def start_triage_run(self, *, window_start: str, window_end: str) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO triage_runs (window_start, window_end, started_at, status) "
                "VALUES (?,?,?,'running')",
                (window_start, window_end, _iso(utcnow())),
            )
        return int(cur.lastrowid)

    def finish_triage_run(
        self,
        run_id: int,
        *,
        status: str,
        item_count: int,
        items: Iterable[Mapping[str, str]] = (),
        carried_ids: Iterable[str] = (),
        warnings: Iterable[str] = (),
        error: str = "",
        raw_output: str = "",
        general: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Close one run; ``items`` (item_id, bucket, group_key, reason) are kept only when ok.

        ``general`` (mode, pushes) is the run's General output, kept when ok.
        An ok run's ``window_end`` is the next run's start, so the window advances only here.
        """
        if status not in ("ok", "failed"):
            raise ValueError(f"invalid triage run status: {status}")
        rows = list(items) if status == "ok" else []
        counts = dict.fromkeys(("urgent", "proposal", "worth_knowing", "ignore"), 0)
        for row in rows:
            counts[row["bucket"]] += 1
        now = _iso(utcnow())
        with self._tx() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO triage_items "
                "(run_id, item_id, bucket, group_key, reason, created_at) VALUES (?,?,?,?,?,?)",
                [(run_id, r["item_id"], r["bucket"], r["group_key"], r["reason"], now)
                 for r in rows],
            )
            conn.execute(
                "UPDATE triage_runs SET status = ?, finished_at = ?, item_count = ?, "
                "bucket_counts = ?, carried_ids = ?, warnings = ?, error = ?, raw_output = ?, "
                "general_json = ? WHERE id = ?",
                (status, now, item_count, json.dumps(counts), json.dumps(list(carried_ids)),
                 json.dumps(list(warnings), ensure_ascii=False), error, raw_output,
                 json.dumps(dict(general), ensure_ascii=False) if general and status == "ok"
                 else "", run_id),
            )

    def latest_triage_run(self, status: Optional[str] = None) -> Optional[dict[str, Any]]:
        """The newest run (optionally with one status), JSON columns decoded."""
        row = self._conn.execute(
            "SELECT * FROM triage_runs WHERE (? IS NULL OR status = ?) ORDER BY id DESC LIMIT 1",
            (status, status),
        ).fetchone()
        if row is None:
            return None
        return {
            **dict(row),
            "bucket_counts": json.loads(row["bucket_counts"] or "{}"),
            "carried_ids": _json_list(row["carried_ids"]),
            "warnings": _json_list(row["warnings"]),
        }

    def triage_general_outputs(self, start_date: str, end_date: str) -> list[dict[str, Any]]:
        """General output of ok runs whose ``window_end`` date is in ``[start_date, end_date]``.

        Oldest first, each ``{run_id, window_end, mode, pushes}``.
        """
        return [
            {"run_id": row["id"], "window_end": row["window_end"], **json.loads(row["general_json"])}
            for row in self._conn.execute(
                "SELECT id, window_end, general_json FROM triage_runs WHERE status = 'ok' "
                "AND general_json <> '' AND substr(window_end, 1, 10) BETWEEN ? AND ? ORDER BY id",
                (start_date, end_date),
            )
        ]

    def triage_source_rows(
        self,
        *,
        since: str,
        until: str,
        min_relevance: float,
        carried_ids: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        """Triage input, oldest first.

        Items whose lead time is in ``[since, until)`` and that are saves (save lanes or kept
        references) or scored at least ``min_relevance``; plus the ``carried_ids`` an earlier run
        deferred. ``extraction`` is the per-item brief, or ''; ``condensed`` the item's condensed
        summary, or ''. ``item_verdict`` is the per-item reader's compact verdict JSON, or ''.
        """
        save_marks = ",".join("?" for _ in FOCUS_SAVE_KINDS)
        rows = self._conn.execute(
            "SELECT i.id, i.title, i.url, i.source, i.source_kind, "
            "COALESCE(i.author, '') AS author, i.first_seen_at, i.reference_at, "
            "i.reference_note, COALESCE(b.brief_md, '') AS extraction, "
            "COALESCE(json_extract(i.payload, '$.enrichment.condensed'), '') AS condensed, "
            "COALESCE(json_extract(i.payload, '$.summary'), '') AS summary, "
            "COALESCE(json_extract(i.payload, '$.text'), '') AS text, "
            "COALESCE(json_extract(i.payload, '$.scores.relevance_to_me'), "
            "json_extract(i.payload, '$.scores.relevance'), 0) AS relevance, "
            "COALESCE(a.item_verdict, '') AS item_verdict, "
            f"(i.source_kind IN ({save_marks}) OR i.reference_at IS NOT NULL) AS is_save, "
            f"{_FOCUS_LEAD_AT_SQL} AS lead_at "
            "FROM items i LEFT JOIN briefs b ON b.item_id = i.id "
            "LEFT JOIN inbox_item_analyses a ON a.item_id = i.id AND a.status = 'analysed' "
            f"WHERE {_MODEL_ITEM_SQL} AND {_MODEL_BRIEF_SQL} "
            "AND ((julianday(lead_at) >= julianday(?) AND julianday(lead_at) < julianday(?) "
            "AND (is_save OR relevance >= ?)) "
            "OR i.id IN (SELECT value FROM json_each(?))) "
            "ORDER BY julianday(lead_at), i.id",
            (*FOCUS_SAVE_KINDS, since, until, min_relevance,
             json.dumps(list(carried_ids))),
        ).fetchall()
        return [{**dict(row), "is_save": bool(row["is_save"])} for row in rows]

    def triage_existing_cards(self, *, since: str) -> list[dict[str, Any]]:
        """Non-dismissed, unarchived Inbox cards updated since ``since``: triage's dedupe list."""
        return [
            dict(row)
            for row in self._conn.execute(
                "SELECT title, suggested_destination FROM inbox_results r "
                "WHERE review_state <> 'dismissed' AND archived_at IS NULL "
                "AND julianday(updated_at) >= julianday(?) "
                "AND NOT EXISTS (SELECT 1 FROM inbox_result_evidence e "
                "LEFT JOIN items i ON i.id = e.item_id "
                f"WHERE e.result_id = r.id AND NOT ({_MODEL_ITEM_SQL})) "
                "ORDER BY updated_at DESC, id DESC",
                (since,),
            )
        ]

    def list_triage_worth_knowing(self, *, limit: int = 200) -> list[dict[str, Any]]:
        """Worth-knowing items from ok runs: newest run first, then by story group."""
        return [
            dict(row)
            for row in self._conn.execute(
                "SELECT t.run_id, r.finished_at AS run_finished_at, t.item_id, t.group_key, "
                "t.reason, t.created_at, COALESCE(i.title, '') AS title, "
                "COALESCE(i.url, '') AS url, COALESCE(i.source, '') AS source, "
                "COALESCE(i.source_kind, '') AS source_kind, COALESCE(i.author, '') AS author, "
                "i.first_seen_at FROM triage_items t "
                "JOIN triage_runs r ON r.id = t.run_id AND r.status = 'ok' "
                "LEFT JOIN items i ON i.id = t.item_id WHERE t.bucket = 'worth_knowing' "
                "ORDER BY t.run_id DESC, t.group_key, t.item_id LIMIT ?",
                (limit,),
            )
        ]

    def claim_triage_urgent(
        self, *, run_id: int, group_key: str, item_ids: Iterable[str], text: str, home: str = "",
        mirror: bool = False,
    ) -> Optional[int]:
        """Record an urgent push before sending it; None when any item was already pushed.

        Every earlier row counts, whatever its state: a claimed or failed send may have reached
        Telegram, so it is never retried. A non-empty ``home`` with ``mirror`` records a pending
        mirror into that topic, claimed separately with ``claim_triage_urgent_mirror``.
        """
        ids = json.dumps(list(dict.fromkeys(item_ids)))
        now = _iso(utcnow())
        with self._tx() as conn:
            if conn.execute(
                "SELECT 1 FROM triage_urgent_pushes p, json_each(p.item_ids) j "
                "WHERE j.value IN (SELECT value FROM json_each(?)) LIMIT 1",
                (ids,),
            ).fetchone():
                return None
            cur = conn.execute(
                "INSERT INTO triage_urgent_pushes "
                "(run_id, group_key, item_ids, text, state, home, home_state, created_at, "
                "updated_at) VALUES (?,?,?,?,'claimed',?,?,?,?)",
                (run_id, group_key, ids, text, home,
                 "pending" if home and mirror else "", now, now),
            )
        return int(cur.lastrowid)

    def claim_triage_urgent_mirror(self, push_id: int) -> bool:
        """Reserve a pending home mirror."""
        with self._tx() as conn:
            cursor = conn.execute(
                "UPDATE triage_urgent_pushes SET home_state = 'claimed', updated_at = ? "
                "WHERE id = ? AND home_state = 'pending'",
                (_iso(utcnow()), push_id),
            )
        return cursor.rowcount == 1

    def settle_triage_urgent(self, push_id: int, *, sent: bool, error: str = "",
                             mirror: bool = False) -> None:
        """Settle a claimed urgent send, or (``mirror``) its claimed home-topic mirror."""
        state, column = ("home_state", "home_error") if mirror else ("state", "error")
        with self._tx() as conn:
            conn.execute(
                f"UPDATE triage_urgent_pushes SET {state} = ?, {column} = ?, updated_at = ? "
                f"WHERE id = ? AND {state} = 'claimed'",
                ("sent" if sent else "failed", error, _iso(utcnow()), push_id),
            )

    def recent_triage_urgents(self, *, since: str) -> list[dict[str, Any]]:
        """Urgent pushes claimed since ``since``, oldest first, item ids decoded."""
        return [
            {**dict(row), "item_ids": _json_list(row["item_ids"])}
            for row in self._conn.execute(
                "SELECT * FROM triage_urgent_pushes WHERE julianday(created_at) >= julianday(?) "
                "ORDER BY id",
                (since,),
            )
        ]
