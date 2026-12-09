"""Normalized intelligence-item contract (the integration backbone).

Every source adapter emits an ``IntelItem``; everything downstream (routing, digest,
action gate) consumes only this type. See docs/architecture.md#collection-lanes-and-adapters.

Design notes
------------
- The schema is a *hybrid*: a small set of queryable top-level fields are promoted to
  real SQLite columns (see store.py), while the open-ended parts (enrichment, scores,
  action, provenance) live in JSON. This makes the contract safe to evolve without a
  migration for every new field — a deliberate choice given the schema is still being
  validated against live source and xurl output before lock.
- ``id`` is deterministic from (source, native_id) so re-ingesting the same item is an
  idempotent UPSERT, never a duplicate.
- All timestamps are timezone-aware UTC and serialized as ISO-8601 strings.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional

from .vocabulary import VOCABULARY


# --- controlled vocabularies (kept loose; validated at adapter boundary, not here) ---

SOURCES = (
    "rss",
    "hackernews",
    "github",
    "telegram",
    "x-list",
    "x-bookmark",
    "x-following",
    "x-search",
    "manual",
)
STATUSES = (
    "raw",
    "enriched",
    "scored",
    "routed",
    "delivered",
    "actioned",
    "dismissed",
    "failed",
)

# Only these source formats may supply stored item content to a model. The storage schema can
# represent other kinds without making them eligible for external processing.
_MODEL_INPUT_KINDS = frozenset({
    "agent_report",
    "github", "hackernews", "manual", "rss", "telegram", "twitter",
    "x_bookmark", "x_following", "x_list", "x_search", "youtube", "youtube_save",
})


def model_input_allowed(source: object, source_kind: object) -> bool:
    """Reject session provenance in either field, even when the other field looks ordinary."""
    if not isinstance(source, str) or not isinstance(source_kind, str):
        return False
    family = source.partition(":")[0].strip().casefold()
    return bool(family) and family != "sessions" and source_kind in _MODEL_INPUT_KINDS


# --- source text normalization ---------------------------------------------------------

# The HTML element vocabulary (WHATWG element index + a few legacy ones still found in feeds).
# Both the "is this markup at all?" gate and the tag stripper are keyed on THIS list rather than
# on "anything that looks like a tag", because a lot of stored prose is prompt XML: saved tweets
# and READMEs contain <phase_1 name="excavate">, <global_constraints>, <file-path of downloaded
# artifact>. Those are the author's words and must survive verbatim; treating any <word> as a tag
# deleted them.
_HTML_ELEMENTS = (
    "a|abbr|address|area|article|aside|audio|b|base|bdi|bdo|blockquote|body|br|button|canvas|"
    "caption|center|cite|code|col|colgroup|data|datalist|dd|del|details|dfn|dialog|div|dl|dt|em|"
    "embed|fieldset|figcaption|figure|font|footer|form|h1|h2|h3|h4|h5|h6|head|header|hgroup|hr|"
    "html|i|iframe|img|input|ins|kbd|label|legend|li|link|main|map|mark|menu|meta|meter|nav|"
    "noscript|object|ol|optgroup|option|output|p|param|picture|pre|progress|q|rp|rt|ruby|s|samp|"
    "script|section|select|slot|small|source|span|strike|strong|style|sub|summary|sup|svg|table|"
    "tbody|td|template|textarea|tfoot|th|thead|time|tr|track|tt|u|ul|var|video|wbr"
)

# An HTML element tag: '<'/'</' + a known element name + a real delimiter. The '(?=[\s/>])'
# lookahead is what stops '<article_plan>' matching the 'article' element, and '[^<>]*' (not
# '[^>]*') keeps a stray '<' in prose from swallowing words up to the next real tag: in
# "a < b and <p>c", only '<p>' is a tag.
_TAG_RE = re.compile(
    rf"<(?:/\s*)?(?:{_HTML_ELEMENTS})(?=[\s/>])[^<>]*>|<![^<>]*>", re.IGNORECASE
)

# Markup gate: a real element tag, an HTML comment, or a doctype/CDATA opener. Deliberately
# NOT a bare '<', so prose like "if a < b" is never mistaken for markup.
_MARKUP_RE = re.compile(
    rf"<(?:/\s*)?(?:{_HTML_ELEMENTS})(?=[\s/>])|<!--|<!\w", re.IGNORECASE
)

# Elements whose CONTENTS are noise, not prose. The '(?<!/)>' rules out a self-closing
# '<svg/>' (nothing to drop), and the '\Z' branch means an UNCLOSED opener drops to end of
# string rather than leaving its payload behind.
_DROP_ELEMENT_RE = re.compile(
    r"<(script|style|svg)\b[^>]*(?<!/)>.*?(?:</\1\s*>|\Z)", re.IGNORECASE | re.DOTALL
)
_COMMENT_RE = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)

# Block boundaries worth a newline, so paragraph structure survives for the LLM.
_BLOCK_BREAK_RE = re.compile(
    r"</(?:p|div|li|tr|h[1-6]|blockquote|figcaption)\s*>|<br\s*/?>", re.IGNORECASE
)


def plain_text(raw: Optional[str]) -> Optional[str]:
    """Markup-bearing source text -> plain prose. None/empty in, same out.

    Inline markup such as SVG can dominate very large feed content. Removing it before storage
    avoids spending model tokens on markup and sending otherwise short prose through the
    multi-call condensing path.

    Text with no HTML element in it is returned byte-for-byte unchanged (transcripts,
    tweets and agent-authored markdown are already plain — reflowing them would be damage, not
    repair), and only KNOWN HTML elements are ever stripped, so prompt XML like
    ``<phase_1 name="excavate">`` in a saved tweet survives verbatim.
    Never raises: malformed or truncated HTML just yields whatever prose is recoverable.

    ``plain_text(plain_text(x)) == plain_text(x)`` for every input — a repair pass may re-run
    over the whole store, so a second pass must be a no-op. That is why an angle bracket the
    SOURCE escaped stays escaped in the output: a feed that writes ``&lt;script&gt;`` means the
    word, not the element, and unescaping it to a bare ``<script>`` would let the next pass
    delete the rest of the article.
    """
    if raw is None or not raw.strip() or not _MARKUP_RE.search(raw):
        return raw
    text = _DROP_ELEMENT_RE.sub(" ", raw)
    text = _COMMENT_RE.sub(" ", text)
    text = _BLOCK_BREAK_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)  # a space, so "a<b>c" cannot become the word "ac"
    text = html.unescape(text)  # stored hackernews bodies are full of &#x2F; / &quot;
    # Re-escape anything unescaping just turned INTO a tag — see the fixpoint note above.
    text = _TAG_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), text
    )
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(
        r"[ \t]*\n[ \t]*", "\n", text
    )  # no leading/trailing blanks on any line
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line between paragraphs
    return text.strip()


def utcnow() -> datetime:
    """Timezone-aware current UTC time."""
    return datetime.now(timezone.utc)


def make_item_id(source: str, native_id: str) -> str:
    """Deterministic, collision-resistant id for idempotent upserts.

    Same (source, native_id) -> same id, always. Re-ingesting updates in place.
    """
    digest = hashlib.sha256(f"{source}:{native_id}".encode("utf-8")).hexdigest()
    return f"{source}:{digest[:16]}"


def _iso(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


@dataclass(slots=True)
class IntelItem:
    """One normalized item from any source.

    Required to construct: source, source_kind, native_id, title, url.
    ``id`` and ``dedupe_key`` are derived if not supplied.
    """

    source: str
    source_kind: str
    native_id: str
    title: str
    url: str

    # identity / dedupe (derived if omitted)
    id: str = ""
    dedupe_key: str = ""

    # timing
    captured_at: datetime = field(default_factory=utcnow)
    published_at: Optional[datetime] = None
    #: When this item FIRST entered the store. Set once by ``store.upsert_item`` and preserved
    #: across every re-fetch — unlike ``captured_at``, which a re-fetch OVERWRITES (rows routinely
    #: have it moved long after first sight), which is why age windows must key on this and never
    #: on capture time.
    #:
    #: STORE-OWNED, and deliberately NOT part of the JSON payload (see ``to_dict``): the real
    #: ``items.first_seen_at`` column is the single source of truth and store reads overlay it onto
    #: the hydrated item. A payload copy would silently diverge from the column the moment an old
    #: row was re-serialised — exactly the failure mode ``captured_at`` already demonstrated.
    #: ``None`` on an item that has not been through the store; ingest paths never set it.
    first_seen_at: Optional[datetime] = None

    # core content
    canonical_url: Optional[str] = None
    raw_url: Optional[str] = None
    author: Optional[str] = None
    text: Optional[str] = None
    summary: Optional[str] = None

    # open-ended / evolvable (stored as JSON)
    enrichment: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    route: list[str] = field(default_factory=list)
    action: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    status: str = "raw"

    def __post_init__(self) -> None:
        if not self.native_id:
            raise ValueError("native_id is required (it anchors the deterministic id)")
        if not self.id:
            self.id = make_item_id(self.source, self.native_id)
        if not self.dedupe_key:
            # canonical_url is the strongest cross-source dedupe signal; fall back to
            # native_id so an item is always uniquely keyed within its source.
            self.dedupe_key = self.canonical_url or self.url or self.native_id

    # --- serialization -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (timestamps -> ISO strings).

        ``first_seen_at`` is omitted on purpose: it is owned by its own ``items`` column, which no
        re-serialisation may shadow with a stale copy. ``from_dict`` still accepts it, so the store
        can hydrate it from that column.
        """
        d = asdict(self)
        d["captured_at"] = _iso(self.captured_at)
        d["published_at"] = _iso(self.published_at)
        d.pop("first_seen_at", None)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IntelItem":
        d = dict(d)
        ca = d.get("captured_at")
        pa = d.get("published_at")
        fs = d.get("first_seen_at")
        d["captured_at"] = (
            datetime.fromisoformat(ca) if isinstance(ca, str) else (ca or utcnow())
        )
        d["published_at"] = datetime.fromisoformat(pa) if isinstance(pa, str) else pa
        d["first_seen_at"] = datetime.fromisoformat(fs) if isinstance(fs, str) else fs
        # tolerate unknown future keys without crashing older code
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})


# --- Inbox results (the live review model) ------------------------------------------------------

RESULT_CATEGORIES = ("tool", "learning", "method", "opportunity", "project_change")
RESULT_DOMAINS = tuple(domain.slug for domain in VOCABULARY.result_domains)
RESULT_KINDS = ("new", "update")
IMPORTANCE_LEVELS = ("high", "medium", "low")
PRIORITY_IMPORTANCE = {1: "high", 2: "medium", 3: "low"}
RESULT_ROUTE_MODES = ("manual", "auto_candidate")
RESULT_REVIEW_STATES = ("new", "seen", "dismissed")
INBOX_ADMISSIONS = ("decision", "reference")
EVIDENCE_ROLES = ("primary", "supporting")
SOURCE_INTENTS = ("saved_by_operator", "curated_feed", "generic_feed")
CLAIM_STATUSES = ("supported", "contested", "unverified", "superseded")
RESULT_ACTION_KINDS = (
    "keep",
    "send_candidate",
    "queue",
    "track",
    "acknowledge",
    "withdraw",
    "install",
    "uninstall",
)
RESULT_ACTION_STATES = ("pending", "succeeded", "failed")


def automatic_project_route_eligible(category: object, destination: object) -> bool:
    """Return whether one normalized result may be routed automatically to a project.

    Any currently ACTIVE project (a key of ``configs/projects.json``; ``_dormant`` entries are
    skipped by the loader) may receive an automatic review note. Fit is the analysis model's
    judgement under the brief's routing contract; this gate only enforces membership. Dormant,
    retired or unknown
    destinations fail closed, so historical rows keep their stored destination string and simply
    stop being eligible once that project leaves the active map.
    """
    if category not in RESULT_CATEGORIES:
        return False
    if not isinstance(destination, str) or not destination:
        return False
    from .brief_engine import load_project_map  # lazy: brief_engine imports this module

    return destination in load_project_map()


_GENERIC_DECISION_STEM_RE = re.compile(
    r"^(?:(?:should|could|can|would)\s+(?P<actor>.+?)\s+)?"
    r"(?P<verb>review|consider|evaluate|investigate|explore|assess|research|"
    r"look into|check out|compare)\b(?P<object>.*)\?$",
    re.IGNORECASE,
)
_DECISION_DETAIL_RE = re.compile(
    r"\b(?:against|because|before|after|for|from|in|into|on|using|via|whether|with|"
    r"within|based on|instead of|rather than)\b",
    re.IGNORECASE,
)
_GENERIC_DECISION_RE = re.compile(
    r"^(?:(?:should|could|can|would)\s+.+?\s+)?"
    r"(?:act on|decide (?:what to do about|whether to act on)|do something about)\b",
    re.IGNORECASE,
)


def validate_decision_question(value: object) -> str:
    """Return one specific decision question; reject null, prose, and generic review filler."""
    if not isinstance(value, str):
        raise ValueError("decision_question must be a string")
    question = re.sub(r"\s+", " ", value).strip()
    if not question:
        raise ValueError("decision_question is empty")
    if not question.endswith("?"):
        raise ValueError("decision_question must end with '?'")
    if question[:-1].strip().casefold() in {"none", "null", "n/a", "unknown"}:
        raise ValueError("decision_question is not a real question")
    if _GENERIC_DECISION_RE.match(question):
        raise ValueError("decision_question is generic; state the concrete choice")
    generic = _GENERIC_DECISION_STEM_RE.match(question)
    # Comparisons need the same concrete qualification as reviews/evaluations; the verb
    # alone is not filler when the question specifies the test target or adoption outcome.
    if generic and not _DECISION_DETAIL_RE.search(generic.group("object")):
        raise ValueError(
            "decision_question is generic; state what the review would decide"
        )
    return question


def validate_admission_reason(value: object) -> str:
    """Return the recorded reason a source created an operator decision."""
    if not isinstance(value, str):
        raise ValueError("admission_reason must be a string")
    reason = re.sub(r"\s+", " ", value).strip()
    if not reason:
        raise ValueError("admission_reason is empty")
    return reason


def canonical_result_key(category: str, subject_identity: str) -> str:
    """Stable exact-match key for one result subject inside one browse category.

    The key is deliberately narrower than a topic/domain facet. Semantic migration grouping may
    merge aliases, but ordinary live ingestion can only attach silently when the classifier names
    the same concrete subject.
    """
    identity = html.unescape(subject_identity or "").lower()
    identity = re.sub(r"[^a-z0-9]+", "-", identity).strip("-")
    if not identity:
        identity = hashlib.sha256((subject_identity or "").encode("utf-8")).hexdigest()[
            :16
        ]
    return f"{category}:{identity[:180]}"


def make_inbox_result_id(
    primary_item_id: str,
    canonical_key: str,
    *,
    result_kind: str = "new",
    updates_result_id: str = "",
) -> str:
    """Deterministic result id so a retry cannot create a second card."""
    material = "\0".join(
        (primary_item_id, canonical_key, result_kind, updates_result_id or "")
    )
    return f"inbox:{hashlib.sha256(material.encode('utf-8')).hexdigest()[:20]}"


@dataclass(slots=True)
class InboxResultDraft:
    """One normalized result candidate from an item analysis."""

    category: str
    domain: str
    subject_identity: str
    title: str
    body: str
    decision_question: str
    admission_reason: str = ""
    importance: str = "medium"
    result_kind: str = "new"
    claim_status: str = "unverified"
    claim_text: str = ""
    missing_details: list[str] = field(default_factory=list)
    suggested_destination: str = ""
    route_mode: str = "manual"
    install_target: str = ""

    @property
    def canonical_key(self) -> str:
        return canonical_result_key(self.category, self.subject_identity)


@dataclass(slots=True)
class InboxResult:
    """A stable operator-visible result, independent of its source evidence and actions."""

    id: str
    canonical_key: str
    category: str
    domain: str
    subject_identity: str
    title: str
    body: str
    decision_question: str
    admission_reason: str = ""
    inbox_admission: str = "decision"
    importance: str = "medium"
    result_kind: str = "new"
    updates_result_id: Optional[str] = None
    route_mode: str = "manual"
    suggested_destination: str = ""
    install_target: str = ""
    review_state: str = "new"
    missing_details: list[str] = field(default_factory=list)
    dismiss_reason: str = ""
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    archived_at: Optional[str] = None
    archived_reason: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: Any) -> "InboxResult":
        d = dict(row)
        value = d.get("missing_details")
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                d["missing_details"] = parsed if isinstance(parsed, list) else []
            except json.JSONDecodeError:
                d["missing_details"] = []
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass(slots=True)
class InboxResultEvidence:
    """One typed source-item link supporting a result."""

    result_id: str
    item_id: str
    evidence_role: str
    source_intent: str
    claim_status: str
    claim_text: str = ""
    id: Optional[int] = None
    created_at: Optional[str] = None

    @classmethod
    def from_row(cls, row: Any) -> "InboxResultEvidence":
        d = dict(row)
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass(slots=True)
class InboxResultAction:
    """Current delivery state for one explicit action on one result/destination."""

    result_id: str
    action_kind: str
    destination: str
    delivery_state: str
    idempotency_key: str
    receipt: str = ""
    error: str = ""
    id: Optional[int] = None
    requested_at: Optional[str] = None
    updated_at: Optional[str] = None

    @classmethod
    def from_row(cls, row: Any) -> "InboxResultAction":
        d = dict(row)
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass(slots=True)
class InboxResultActionEvent:
    """Immutable request/transition record for an Inbox result action."""

    action_id: int
    event_kind: str
    from_state: str = ""
    to_state: str = ""
    actor: str = ""
    receipt: str = ""
    error: str = ""
    created_at: Optional[str] = None
    id: Optional[int] = None

    @classmethod
    def from_row(cls, row: Any) -> "InboxResultActionEvent":
        d = dict(row)
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass(slots=True)
class LibraryAction:
    """Current delivery state for one explicit action on a stored Library subject."""

    subject_kind: str
    subject_id: str
    action_kind: str
    destination: str
    delivery_state: str
    idempotency_key: str
    receipt: str = ""
    error: str = ""
    id: Optional[int] = None
    requested_at: Optional[str] = None
    updated_at: Optional[str] = None

    @classmethod
    def from_row(cls, row: Any) -> "LibraryAction":
        d = dict(row)
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in d.items() if k in allowed})
