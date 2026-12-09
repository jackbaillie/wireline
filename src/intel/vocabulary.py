"""Controlled vocabularies: every closed value set a model chooses from, defined once.

Defaults are general-purpose. Two files can replace them:

* ``configs/collections.json`` (committed) defines the subject collections. Their slugs are also
  the scorer's topic-tag vocabulary.
* ``configs/vocabulary.json`` (optional) replaces any of ``tags``, ``result_domains``,
  ``library_shelves``, ``filing_categories`` and ``telegram_topics`` wholesale; a section it
  omits keeps the default below.

Prompts render their allowed values from these tuples, so a prompt never carries a second copy.
The values are loaded once at import; a malformed file raises ``ValueError`` naming the problem.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple

_STACK_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOCABULARY_PATH = _STACK_ROOT / "configs" / "vocabulary.json"
DEFAULT_COLLECTIONS_PATH = _STACK_ROOT / "configs" / "collections.json"

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_UNDERSCORE_SLUG_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")


class Tag(NamedTuple):
    slug: str
    description: str


class Domain(NamedTuple):
    slug: str
    title: str
    description: str


class Shelf(NamedTuple):
    slug: str
    title: str


class FilingCategory(NamedTuple):
    name: str
    shelf: str
    description: str


class TelegramTopic(NamedTuple):
    slug: str
    description: str
    pushes: bool          # triage may send its daily pushes here
    mirror_urgent: bool   # an urgent story whose home is this topic is mirrored here too


DEFAULT_TAGS: tuple[Tag, ...] = (
    Tag("ai", "models, agents, prompting and AI tooling"),
    Tag("software", "software engineering, languages and developer tools"),
    Tag("infrastructure", "self-hosting, cloud, networking and operations"),
    Tag("security", "vulnerabilities, incidents, defences and security tooling"),
    Tag("science", "research findings in science and engineering"),
    Tag("business", "startups, products, growth and distribution"),
    Tag("finance", "markets, economics and personal finance"),
    Tag("policy", "law, regulation and public policy"),
    Tag("worth-remembering", "only when no other tag fits"),
)

DEFAULT_RESULT_DOMAINS: tuple[Domain, ...] = (
    Domain("ai", "AI", "models, agents, AI tooling and AI evaluation"),
    Domain("software", "Software", "software engineering, libraries and developer tools"),
    Domain("infrastructure", "Infrastructure", "hosting, cloud, networking and operations"),
    Domain("security", "Security", "vulnerabilities, defensive tooling, incidents and security methods"),
    Domain("science", "Science", "research methods and findings"),
    Domain("business", "Business", "products, customers, pricing and distribution"),
    Domain("finance", "Finance", "financial tools, data and methods"),
    Domain("policy", "Policy", "law, regulation and compliance"),
    Domain("general", "General", "anything that fits no other domain"),
)

DEFAULT_LIBRARY_SHELVES: tuple[Shelf, ...] = (
    Shelf("technology", "Technology research"),
    Shelf("security", "Security research"),
    Shelf("saved", "Saved"),
)

DEFAULT_FILING_CATEGORIES: tuple[FilingCategory, ...] = (
    FilingCategory("AI & agents", "technology",
                   "models, agent frameworks, prompting or LLM tooling"),
    FilingCategory("Software & infra", "technology",
                   "general software, self-hosting, infrastructure or developer tooling"),
    FilingCategory("Security", "security",
                   "vulnerabilities, incidents, defensive tools and security methods"),
    FilingCategory("Science", "technology", "research methods, papers and findings"),
    FilingCategory("Business & finance", "saved",
                   "products, companies, distribution, markets and money"),
    FilingCategory("Worth remembering", "saved",
                   "anything else genuinely worth keeping: a reference, a technique, a product, "
                   "or an idea"),
)

DEFAULT_TELEGRAM_TOPICS: tuple[TelegramTopic, ...] = (
    TelegramTopic("general", "everything in scope that has no more specific topic", True, True),
    TelegramTopic("technology", "AI, software and infrastructure", True, True),
    TelegramTopic("security", "security incidents and vulnerabilities (Urgent only)", False, False),
)

#: Telegram topics that exist regardless of configuration: ``urgent`` takes triage's urgent
#: stories, ``errors`` operational alerts (``intel.alerts``).
RESERVED_TELEGRAM_TOPICS = ("urgent", "errors")
GENERAL_TOPIC = "general"


def _entries(data: Any, where: str) -> list[dict]:
    if not isinstance(data, list) or not data:
        raise ValueError(f"{where}: expected a non-empty JSON array")
    for index, entry in enumerate(data, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"{where}: entry {index} must be an object")
    return data


def _text(entry: dict, key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{where}: {key!r} must be a non-empty string without outer whitespace")
    return value


def _flag(entry: dict, key: str, where: str) -> bool:
    value = entry.get(key)
    if type(value) is not bool:
        raise ValueError(f"{where}: {key!r} must be true or false")
    return value


def _exact_keys(entry: dict, keys: set[str], where: str) -> None:
    if set(entry) != keys:
        raise ValueError(f"{where}: keys must be exactly {sorted(keys)}, got {sorted(entry)}")


def _unique(values: list[str], where: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value.casefold() in seen:
            raise ValueError(f"{where}: duplicate value {value!r}")
        seen.add(value.casefold())


def _slug(entry: dict, where: str, pattern: re.Pattern[str]) -> str:
    slug = _text(entry, "slug", where)
    if not pattern.fullmatch(slug):
        raise ValueError(f"{where}: invalid slug {slug!r}")
    return slug


def _parse_tags(data: Any, where: str) -> tuple[Tag, ...]:
    tags = []
    for i, e in enumerate(_entries(data, where), 1):
        at = f"{where} entry {i}"
        _exact_keys(e, {"slug", "description"}, at)
        tags.append(Tag(_slug(e, at, _SLUG_RE), _text(e, "description", at)))
    _unique([t.slug for t in tags], where)
    return tuple(tags)


def _parse_domains(data: Any, where: str) -> tuple[Domain, ...]:
    domains = []
    for i, e in enumerate(_entries(data, where), 1):
        at = f"{where} entry {i}"
        _exact_keys(e, {"slug", "title", "description"}, at)
        domains.append(Domain(_slug(e, at, _UNDERSCORE_SLUG_RE), _text(e, "title", at),
                              _text(e, "description", at)))
    _unique([d.slug for d in domains], where)
    if "general" not in {d.slug for d in domains}:
        raise ValueError(f"{where}: must include the 'general' domain (the fallback)")
    return tuple(domains)


def _parse_shelves(data: Any, where: str) -> tuple[Shelf, ...]:
    shelves = []
    for i, e in enumerate(_entries(data, where), 1):
        at = f"{where} entry {i}"
        _exact_keys(e, {"slug", "title"}, at)
        shelves.append(Shelf(_slug(e, at, _UNDERSCORE_SLUG_RE), _text(e, "title", at)))
    _unique([s.slug for s in shelves], where)
    if "all" in {s.slug for s in shelves}:
        raise ValueError(f"{where}: 'all' is reserved")
    return tuple(shelves)


def _parse_categories(data: Any, where: str, shelves: tuple[Shelf, ...]) -> tuple[FilingCategory, ...]:
    known = {s.slug for s in shelves}
    categories = []
    for i, e in enumerate(_entries(data, where), 1):
        at = f"{where} entry {i}"
        _exact_keys(e, {"name", "shelf", "description"}, at)
        shelf = _text(e, "shelf", at)
        if shelf not in known:
            raise ValueError(f"{at}: shelf {shelf!r} is not a library_shelves slug")
        categories.append(FilingCategory(_text(e, "name", at), shelf, _text(e, "description", at)))
    _unique([c.name for c in categories], where)
    return tuple(categories)


def _parse_topics(data: Any, where: str) -> tuple[TelegramTopic, ...]:
    topics = []
    for i, e in enumerate(_entries(data, where), 1):
        at = f"{where} entry {i}"
        _exact_keys(e, {"slug", "description", "pushes", "mirror_urgent"}, at)
        slug = _slug(e, at, _UNDERSCORE_SLUG_RE)
        if slug in RESERVED_TELEGRAM_TOPICS:
            raise ValueError(f"{at}: {slug!r} is a reserved topic")
        topics.append(TelegramTopic(slug, _text(e, "description", at),
                                    _flag(e, "pushes", at), _flag(e, "mirror_urgent", at)))
    _unique([t.slug for t in topics], where)
    if GENERAL_TOPIC not in {t.slug for t in topics}:
        raise ValueError(f"{where}: must include the {GENERAL_TOPIC!r} topic")
    return tuple(topics)


class Vocabulary(NamedTuple):
    tags: tuple[Tag, ...]
    result_domains: tuple[Domain, ...]
    library_shelves: tuple[Shelf, ...]
    filing_categories: tuple[FilingCategory, ...]
    telegram_topics: tuple[TelegramTopic, ...]


_SECTIONS = ("tags", "result_domains", "library_shelves", "filing_categories", "telegram_topics")


def load_vocabulary(path: str | Path | None = None) -> Vocabulary:
    """The defaults, with each section present in ``path`` (default ``configs/vocabulary.json``)
    replacing its default. A missing file means all defaults."""
    config_path = Path(path) if path else DEFAULT_VOCABULARY_PATH
    data: dict[str, Any] = {}
    if config_path.exists():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{config_path}: cannot read vocabulary: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{config_path}: expected a JSON object")
        unknown = sorted(set(data) - set(_SECTIONS) - {"_comment"})
        if unknown:
            raise ValueError(f"{config_path}: unknown sections {unknown}")

    def where(section: str) -> str:
        return f"{config_path}: {section}"

    shelves = (_parse_shelves(data["library_shelves"], where("library_shelves"))
               if "library_shelves" in data else DEFAULT_LIBRARY_SHELVES)
    if "filing_categories" in data:
        categories = _parse_categories(data["filing_categories"], where("filing_categories"), shelves)
    else:
        categories = _parse_categories([c._asdict() for c in DEFAULT_FILING_CATEGORIES],
                                       where("default filing_categories"), shelves)
    return Vocabulary(
        tags=_parse_tags(data["tags"], where("tags")) if "tags" in data else DEFAULT_TAGS,
        result_domains=(_parse_domains(data["result_domains"], where("result_domains"))
                        if "result_domains" in data else DEFAULT_RESULT_DOMAINS),
        library_shelves=shelves,
        filing_categories=categories,
        telegram_topics=(_parse_topics(data["telegram_topics"], where("telegram_topics"))
                         if "telegram_topics" in data else DEFAULT_TELEGRAM_TOPICS),
    )


# --- subject collections -------------------------------------------------------------------------

_COLLECTION_FIELDS = frozenset({"slug", "title", "description", "guidance"})


def normalise_key(value: object) -> str:
    """Kebab-case comparison key for a topic tag or an X-list label."""
    if not isinstance(value, str):
        return ""
    return re.sub(r"-+", "-", re.sub(r"[\s_]+", "-", value.strip().casefold())).strip("-")


def load_collections(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and strictly validate the ordered collection definitions.

    Each entry has ``slug``, ``title``, ``description``, ``guidance`` and an optional ``aliases``
    list: extra topic tags or curated X-list labels that also map to the collection.
    """
    config_path = Path(path) if path else DEFAULT_COLLECTIONS_PATH
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{config_path}: cannot read collection definitions: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError(f"{config_path}: expected a non-empty JSON array of collection definitions")

    definitions: list[dict[str, Any]] = []
    claimed: dict[str, str] = {}
    for index, entry in enumerate(data, start=1):
        at = f"{config_path}: entry {index}"
        if not isinstance(entry, dict):
            raise ValueError(f"{at} must be an object")
        fields = frozenset(entry) - {"aliases"}
        if fields != _COLLECTION_FIELDS:
            missing = sorted(_COLLECTION_FIELDS - fields)
            extra = sorted(fields - _COLLECTION_FIELDS)
            raise ValueError(f"{at} fields differ; missing={missing}, extra={extra}")
        cleaned: dict[str, Any] = {
            field: _text(entry, field, at) for field in ("slug", "title", "description", "guidance")
        }
        slug = cleaned["slug"]
        if not _SLUG_RE.fullmatch(slug):
            raise ValueError(f"{at}: invalid slug {slug!r}")
        aliases = entry.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ValueError(f"{at}: 'aliases' must be a list of strings")
        keys = [slug, *(normalise_key(a) for a in aliases)]
        for key in keys:
            if not key:
                raise ValueError(f"{at}: empty alias")
            if claimed.get(key, slug) != slug:
                raise ValueError(f"{at}: {key!r} already maps to {claimed[key]!r}")
            claimed[key] = slug
        cleaned["aliases"] = keys[1:]
        definitions.append(cleaned)
    if len({d["slug"] for d in definitions}) != len(definitions):
        raise ValueError(f"{config_path}: duplicate collection slug")
    return definitions


VOCABULARY = load_vocabulary()
COLLECTIONS = tuple(load_collections())
