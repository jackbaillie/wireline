"""Inbox — one review feed over the unified Inbox result tables.

A *result* is what the pipeline actually learned: a tool, a piece of learning, a method, an
opportunity, or a change that affects one of the operator's projects. It has a stable identity of
its own, so later sources attach to it as extra evidence instead of arriving as another near-copy.
Each active card carries a decision question and the reason the analysis admitted it. Its detail
pane shows the source description, admission reason, and primary source before live controls.
Archive details retain those fields, source evidence, and settled action receipts without controls.

Reads go through `intel.store.ItemStore.list_inbox_results` / `count_inbox_results`. The active
feed and read-only archive are two scopes over the same persisted result history. Writes go
through `intel.result_actions` and review-state setters only after the store confirms that the
result still belongs to the canonical active feed.

The page is a split pane: a scannable list on the left, the selected result's full detail on the
right. Selection is server-side navigation (`?sel=<result id>` plus the current filters), so every
view is a shareable URL and the whole page — filters, actions, empty states — works with
JavaScript switched off. The keyboard triage and the async posts are enhancements on top.

Two things live beside the active split. Each active list row carries a quick Approve / Dismiss
pair as a sibling of the row link: Approve posts the ordinary send action with the project the
card already suggests, resolved to a real discovered target key, and is disabled when there is no
single answer. And `/inbox/result/<id>/brief` is the deep read — the whole stored brief
for the source the result came from, on its own reading page. Both are ordinary requests; neither
needs JavaScript.
"""

from __future__ import annotations

import re

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from .. import md_view
from ..intel_bridge import active_project_targets, intel_store

bp = Blueprint("inbox", __name__)
# The deep-read page renders a whole stored brief; the same safe markdown subset the Library uses.
bp.add_app_template_filter(md_view.render, "md_view")

SCOPES = ("current", "archive")
REVIEW_STATES = ("new", "seen", "dismissed")
# Active-only views of cards already filed into a project: by the pipeline, or by the operator.
_FILED = ("auto", "operator", "none")
CATEGORIES = ("tool", "learning", "method", "opportunity", "project_change")


_ACTIONS = (
    "choose",
    "keep",
    "send",
    "dismiss",
    "done",
    "restore",
)
_ASYNC_HEADER = "X-Command-Centre-Async"
_LIST_LIMIT = 5000
_GLANCE = 240
_ACTOR = "operator"
# Host discovery is an SSH round trip (~0.7 s) and the page re-renders after every triage click;
# an error-free answer this recent is reused for the pickers and send validation.
_TARGETS_MAX_AGE = 300.0

# Tab order the operator reads left to right: everything, then the five kinds of result.
CATEGORY_TABS = (
    ("", "All"),
    ("tool", "Tools"),
    ("learning", "Learning"),
    ("method", "Methods"),
    ("opportunity", "Opportunities"),
    ("project_change", "Changes"),
)
CATEGORY_LABELS = {
    "tool": "Tool",
    "learning": "Learning",
    "method": "Method",
    "opportunity": "Opportunity",
    "project_change": "Project change",
}
# How much one result matters, decided per result. Exactly three ranks, in plain words.
IMPORTANCE_LABELS = {"high": "High", "medium": "Medium", "low": "Low"}
IMPORTANCE_DEFAULT = "medium"
# Domain titles come from the pipeline vocabulary (intel.vocabulary, result_domains).
# How the source reached the operator — the honest provenance line, not a quality score.
INTENT_LABELS = {
    "saved_by_operator": "you saved this",
    "curated_feed": "from a source you curated",
    "generic_feed": "from a general feed",
}
# The primary source supports the current decision; other evidence remains linked when it refreshes.
EVIDENCE_ROLE_LABELS = {
    "primary": "decision source",
    "supporting": "supporting source",
}
EVIDENCE_ROLE_BADGE = {"primary": "badge-live", "supporting": "badge-closed"}
CLAIM_LABELS = {
    "supported": "the source backs this up",
    "contested": "other sources disagree",
    "unverified": "not verified",
    "superseded": "superseded by later evidence",
}
CLAIM_TONE = {
    "supported": "ok",
    "contested": "warn",
    "unverified": "",
    "superseded": "closed",
}
ACTION_LABELS = {
    "keep": "Keep as reference",
    "queue": "Queue review",
    "send_candidate": "Send to project",
    "track": "Add to my to-do",
    "acknowledge": "Acknowledge",
    "withdraw": "Withdraw",
}


def _action_label(action: dict) -> str:
    kind = action.get("action_kind", "")
    return ACTION_LABELS.get(kind, kind)


ACTION_TONE = {"succeeded": "ok", "failed": "fail", "pending": "warn"}

# Every result offers the same choices. Category describes the result; it does not limit what
# the operator may do with it.
COMMON_VERBS = ("send", "keep")
VERB_LABELS = {
    "keep": "Keep as reference",
    "send": "Send to project",
}
VERB_HINTS = {
    "keep": "file the source in the Library and mark this seen — no project is touched",
    "send": (
        "add it, with your note, to the chosen project's own docs/TODO.md to-do; "
        "it does not do the work"
    ),
}
_SEND_NOTE_LIMIT = 500


def _filed_projects(actions: list[dict]) -> list[str]:
    """Projects holding a receipted review candidate (``server:orchard`` → ``orchard``)."""
    return list(
        dict.fromkeys(
            str(a.get("destination") or "").rpartition(":")[2]
            for a in actions
            if a.get("action_kind") == "send_candidate"
            and a.get("delivery_state") == "succeeded"
            and not a.get("superseded")
            and a.get("receipt")
            and a.get("destination")
        )
    )


def _todo_projects(actions: list[dict]) -> list[str]:
    """Projects whose own docs/TODO.md holds the card (operator sends, ``todo:server:orchard``)."""
    return list(
        dict.fromkeys(
            str(a.get("destination") or "").rpartition(":")[2]
            for a in actions
            if str(a.get("destination") or "").startswith("todo:")
            and a.get("delivery_state") == "succeeded"
        )
    )


_WS = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"[.!?…](?=\s)")


def _clean(text: object) -> str:
    return _WS.sub(" ", str(text or "")).strip()


def _shorten(text: str, limit: int = _GLANCE) -> str:
    """Cap prose at the last sentence boundary under ``limit`` (word boundary as a fallback)."""
    text = _clean(text)
    if len(text) <= limit:
        return text
    head = text[:limit]
    ends = list(_SENTENCE_END.finditer(head))
    if ends and ends[-1].end() > limit * 0.5:
        return head[: ends[-1].end()].rstrip()
    cut = head.rfind(" ")
    return (head[:cut] if cut > 0 else head).rstrip() + " …"


def _source_kind_label(kind: str) -> str:
    key = (kind or "").strip().lower().replace("_", "-")
    return {
        "x-bookmark": "X bookmark",
        "x-list": "X list post",
        "rss": "article",
        "telegram": "Telegram post",
        "github": "GitHub repo",
    }.get(key, key.replace("-", " ").title() if key else "source item")


def _category_label(category: str) -> str:
    return CATEGORY_LABELS.get(
        category, (category or "").replace("_", " ").capitalize()
    )


def _importance_rank(value: object) -> str:
    """One of the three ranks. Anything missing or unexpected reads as medium, never as blank."""
    rank = str(value or "").strip().lower()
    return rank if rank in IMPORTANCE_LABELS else IMPORTANCE_DEFAULT


def _domain_label(domain: str) -> str:
    from intel.vocabulary import VOCABULARY  # the pipeline path is wired by intel_store

    titles = {d.slug: d.title for d in VOCABULARY.result_domains}
    return titles.get(domain, (domain or "").replace("_", " ").capitalize())


def _paragraphs(text: str) -> list[str]:
    return [
        _clean(part) for part in re.split(r"\n\s*\n", str(text or "")) if _clean(part)
    ]


def _primary(result: dict) -> dict:
    """The primary evidence row — the source of the currently displayed decision."""
    return next(
        (
            e
            for e in result.get("evidence") or []
            if e.get("evidence_role") == "primary"
        ),
        {},
    )


def _decorate_action(row: dict) -> dict:
    """One action log line. A send whose project entry was withdrawn reads as withdrawn (and no
    longer counts as filed); a failed withdrawal keeps its error on the line."""
    action = {
        **row,
        "label": _action_label(row),
        "tone": ACTION_TONE.get(row.get("delivery_state", ""), ""),
    }
    if row.get("withdrawn_at"):
        action.update(delivery_state="withdrawn", tone="closed", updated_at=row["withdrawn_at"])
    elif row.get("withdraw_error"):
        action["error"] = " ".join(filter(None, (row.get("error"), row["withdraw_error"])))
    return action


def _decorate(result: dict) -> dict:
    """Add every label the templates need so the template stays free of business rules."""
    result["category_label"] = _category_label(result.get("category", ""))
    result["domain_label"] = _domain_label(result.get("domain", ""))
    result["importance"] = _importance_rank(result.get("importance"))
    result["importance_label"] = IMPORTANCE_LABELS[result["importance"]]
    # The choice the operator is being asked to make. Cards written before the field existed have
    # none; the page says so rather than inventing one.
    result["decision_question"] = _clean(result.get("decision_question"))
    result["admission_reason"] = _clean(result.get("admission_reason"))
    result["glance"] = _shorten(result.get("body", ""))
    result["paragraphs"] = _paragraphs(result.get("body", ""))
    result["day"] = (result.get("created_at") or "")[:10]
    result["is_update"] = result.get("result_kind") == "update"
    # Filled in once the projects on disk are known (see `_quick_send_keys`) and once the
    # selected result's source has been looked up: a row never guesses either for itself.
    result["quick_send_key"] = ""
    result["has_full_brief"] = False
    evidence = []
    for row in result.get("evidence") or []:
        kind = row.get("source_kind") or ""
        role = row.get("evidence_role") or ""
        evidence.append(
            {
                **row,
                "source_kind_label": _source_kind_label(kind),
                "role_label": EVIDENCE_ROLE_LABELS.get(role, role or "source"),
                "role_badge": EVIDENCE_ROLE_BADGE.get(role, "badge-closed"),
                "intent_label": INTENT_LABELS.get(
                    row.get("source_intent", ""), row.get("source_intent", "")
                ),
                "claim_label": CLAIM_LABELS.get(
                    row.get("claim_status", ""), row.get("claim_status", "")
                ),
                "claim_tone": CLAIM_TONE.get(row.get("claim_status", ""), ""),
            }
        )
    result["evidence"] = evidence
    # Keep files the primary source in the Library; a card without one (a Focus proposal with no
    # source item) offers Send only.
    result["verbs"] = COMMON_VERBS if _primary(result) else ("send",)
    result["focus"] = None
    result["source_kinds"] = sorted(
        {e.get("source_kind") or "" for e in evidence} - {""}
    )
    result["actions"] = [_decorate_action(row) for row in result.get("actions") or []]
    result["filed"] = _filed_projects(result["actions"])
    result["in_todo"] = _todo_projects(result["actions"])
    # No receipt of its own: an earlier card on the same source already filed this story.
    story_filing = result.get("story_filing")
    if story_filing:
        project = str(story_filing.get("destination") or "").rpartition(":")[2]
        if project and project not in result["filed"]:
            result["filed"].append(project)
    # A show_me card stays in the default view after its automatic filing; it always names where
    # it was filed, even when the succeeded send kept no receipt.
    if result.get("show_me") and result.get("auto_filed") and not result["filed"]:
        send = next((a for a in result["actions"] if a.get("action_kind") == "send_candidate"
                     and a.get("delivery_state") == "succeeded" and not a.get("superseded")
                     and a.get("destination")), None)
        project = (str(send["destination"]).rpartition(":")[2] if send
                   else str(result.get("suggested_destination") or ""))
        if project:
            result["filed"].append(project)
    # Filed sends get their own "Filed → project" badge; the generic badge covers the rest.
    result["settled"] = [
        a
        for a in result["actions"]
        if a["delivery_state"] == "succeeded" and a.get("action_kind") != "send_candidate"
    ]
    result["failed"] = [a for a in result["actions"] if a["delivery_state"] == "failed"]
    return result


def _attach_focus(results: list[dict], proposals: dict[str, dict]) -> None:
    """Link each admitted Focus card to its proposal; sources not already attached as evidence
    show here from the proposal. ``card`` holds the source-first fields; proposals written
    before them (no ``proposal`` text) keep the generic layout."""
    from intel.focus import focus_source_line

    for result in results:
        proposal = proposals.get(result["id"])
        if proposal is None:
            continue
        evidence_ids = {e.get("item_id") for e in result["evidence"]}
        # Batch-triage proposals carry no Focus area (``area`` is ''); they have no area section.
        result["focus"] = {
            "area": proposal["area"],
            "sources": [
                {**source, "source_kind_label": _source_kind_label(source["source_kind"])}
                for source in proposal["sources"]
                if source["id"] not in evidence_ids
            ],
            "card": {
                **{key: proposal[key] for key in (
                    "kind", "what_it_is", "proposal", "project", "already_have",
                    "evidence_status", "evidence",
                )},
                "source": focus_source_line(proposal["sources"]),
            } if proposal["proposal"] else None,
        }


def _project_options(targets) -> list[dict[str, str]]:
    """Template-ready targets whose submitted value always includes the host."""
    return [
        {
            "key": target.key,
            "name": target.name,
            "label": (
                target.name
                if not target.ssh_target  # this host's own checkout
                else f"{target.name} ({target.host})"
            ),
        }
        for target in targets
    ]


def _quick_send_keys(results: list[dict], projects: list[dict[str, str]]) -> None:
    """Resolve each row's suggested project name to the one host-qualified target key.

    A result stores a bare project name ("wireline"); the send action only accepts a discovered
    key ("server:wireline"). A name that matches no discovered project — or the same repo name on
    two hosts — has no unambiguous answer, so the row's one-click Approve stays disabled and the
    operator picks the target in the detail pane. Approve never invents a destination.
    """
    targets_by_name: dict[str, list[dict[str, str]]] = {}
    for project in projects:
        targets_by_name.setdefault(project["name"], []).append(project)
    for result in results:
        matches = targets_by_name.get(
            (result.get("suggested_destination") or "").strip(), ()
        )
        result["quick_send_key"] = matches[0]["key"] if len(matches) == 1 else ""
        result["quick_send_label"] = matches[0]["label"] if len(matches) == 1 else ""


_NO_AREA = "none"


def _card_area(result: dict) -> str:
    """The card's Focus area key, or ``none``."""
    return (result.get("focus") or {}).get("area") or _NO_AREA


def _area_titles() -> dict[str, str]:
    """Focus area titles; keys stand in when unreadable."""
    from intel.focus import load_focus_registry

    try:
        return {area.key: area.title for area in load_focus_registry().areas}
    except (OSError, ValueError):
        return {}


def _facets(results: list[dict]) -> dict[str, list]:
    """Filter options that actually exist in the current list — never a dead dropdown entry."""
    domains: dict[str, int] = {}
    areas: dict[str, int] = {}
    sources: dict[str, int] = {}
    destinations: dict[str, int] = {}
    days: dict[str, int] = {}
    for result in results:
        domain = result.get("domain") or ""
        if domain:
            domains[domain] = domains.get(domain, 0) + 1
        area = _card_area(result)
        areas[area] = areas.get(area, 0) + 1
        for kind in result["source_kinds"]:
            sources[kind] = sources.get(kind, 0) + 1
        destination = (result.get("suggested_destination") or "").strip()
        if destination:
            destinations[destination] = destinations.get(destination, 0) + 1
        if result["day"]:
            days[result["day"]] = days.get(result["day"], 0) + 1
    titles = _area_titles() if set(areas) - {_NO_AREA} else {}
    area_options = sorted(
        ((key, titles.get(key) or key.replace("-", " "), n) for key, n in areas.items() if key != _NO_AREA),
        key=lambda option: option[1].lower(),
    )
    if area_options and _NO_AREA in areas:
        area_options.append((_NO_AREA, "no area", areas[_NO_AREA]))
    return {
        # A single domain (every new card is ``general``) is no choice at all.
        "domains": [(d, _domain_label(d), n) for d, n in sorted(domains.items())] if len(domains) > 1 else [],
        "areas": area_options,
        "sources": [(s, _source_kind_label(s), n) for s, n in sorted(sources.items())],
        "destinations": sorted(destinations.items()),
        "days": sorted(days.items(), reverse=True),
    }


def _apply_filters(results: list[dict], active: dict) -> list[dict]:
    """Domain / area / source kind / destination / day, applied after the facets are counted."""
    if active["domain"]:
        results = [r for r in results if r.get("domain") == active["domain"]]
    if active["area"]:
        results = [r for r in results if _card_area(r) == active["area"]]
    if active["source"]:
        results = [r for r in results if active["source"] in r["source_kinds"]]
    if active["dest"]:
        results = [
            r
            for r in results
            if (r.get("suggested_destination") or "").strip() == active["dest"]
        ]
    if active["day"]:
        results = [r for r in results if r["day"] == active["day"]]
    return results


def _pin_first(results: list[dict], pins: dict[str, dict[str, str]]) -> list[dict]:
    """Pinned cards first, most recently pinned first; everything else keeps the store's order.

    A pin is a Send or Keep applied with its own note (see ``_applied_note``). A dismissed card
    is never pinned, whatever cleared it.
    """
    pinned: list[dict] = []
    rest: list[dict] = []
    for result in results:
        pin = pins.get(result["id"]) if result.get("review_state") != "dismissed" else None
        result["pinned_at"] = pin["pinned_at"] if pin else ""
        result["pin_note"] = pin["note"] if pin else ""
        (pinned if pin else rest).append(result)
    pinned.sort(key=lambda r: r["pinned_at"], reverse=True)
    return pinned + rest


def _read_args(args) -> dict:
    scope = args.get("scope", "current")
    if scope not in SCOPES:
        scope = "current"
    category = args.get("cat", "")
    if category not in CATEGORIES:
        category = ""
    review = args.get("review", _default_review(scope))
    if review not in (*REVIEW_STATES, "any"):
        review = _default_review(scope)
    return {
        "scope": scope,
        "cat": category,
        "review": review,
        "updates": args.get("updates") == "1",
        "saved": args.get("saved") == "1",
        # Active only: cards already filed into a project — by the pipeline itself (``auto``) or
        # by the operator's own Send/Queue (``operator``) — or ``none``: the queue without any
        # auto-filed card, show_me ones included.
        "filed": args.get("filed") if scope == "current" and args.get("filed") in _FILED else "",
        "domain": (args.get("domain") or "").strip(),
        "area": (args.get("area") or "").strip(),
        "source": (args.get("source") or "").strip(),
        "dest": (args.get("dest") or "").strip(),
        "day": (args.get("day") or "").strip(),
        "q": (args.get("q") or "").strip(),
    }


def _link_args(active: dict) -> dict:
    """The current view as url_for kwargs — every list link and every form carries it."""
    return {
        "scope": active["scope"] if active["scope"] != "current" else None,
        "cat": active["cat"] or None,
        "review": active["review"]
        if active["review"] != _default_review(active["scope"])
        else None,
        "updates": "1" if active["updates"] else None,
        "saved": "1" if active["saved"] else None,
        "filed": active["filed"] or None,
        "domain": active["domain"] or None,
        "area": active["area"] or None,
        "source": active["source"] or None,
        "dest": active["dest"] or None,
        "day": active["day"] or None,
        "q": active["q"] or None,
    }


def _default_review(scope: str) -> str:
    return "any" if scope == "archive" else "new"


def _async_requested() -> bool:
    """Progressive enhancement signal: an ordinary form post still gets a redirect."""
    return request.headers.get(
        _ASYNC_HEADER
    ) == "inbox" or "application/json" in request.headers.get("Accept", "")


def _back_url(result_id: str) -> str:
    """Rebuild the list URL from the form's own named fields — never from a supplied URL."""
    form = request.form
    scope = form.get("scope") if form.get("scope") in SCOPES else "current"
    review = form.get("review", "")
    return url_for(
        "inbox.inbox_page",
        scope=scope if scope != "current" else None,
        cat=form.get("cat") if form.get("cat") in CATEGORIES else None,
        review=review
        if review in (*REVIEW_STATES, "any") and review != _default_review(scope)
        else None,
        updates="1" if form.get("updates") == "1" else None,
        saved="1" if form.get("saved") == "1" else None,
        filed=form.get("filed")
        if scope == "current" and form.get("filed") in _FILED
        else None,
        domain=(form.get("domain") or "").strip() or None,
        area=(form.get("area") or "").strip() or None,
        source=(form.get("source") or "").strip() or None,
        dest=(form.get("dest") or "").strip() or None,
        day=(form.get("day") or "").strip() or None,
        q=(form.get("q") or "").strip() or None,
        view=form.get("view") if form.get("view") == "detail" else None,
        sel=result_id or None,
    )


def _respond(
    *, store, result_id: str, message: str, category: str, ok: bool, status: int = 200
):
    if _async_requested():
        counts = store.count_inbox_results()
        row = store.get_inbox_result(result_id)
        review_state = (row or {}).get("review_state") or ""
        is_active = bool((row or {}).get("is_active"))
        return jsonify(
            {
                "ok": ok,
                "result_id": result_id,
                # the result's state after the action, so the page can tell whether the row
                # still belongs to the Active feed and the review filter it is showing
                "review_state": review_state,
                "is_active": is_active,
                # a pinned card stays in every Active view, at the top (see ``_pin_first``)
                "pinned": is_active
                and review_state != "dismissed"
                and result_id in current_app.config["CENTRE_DB"].inbox_pins(),
                "message": message,
                "category": category,
                "counts": {**counts, "decision_all": counts.get("all", 0)},
            }
        ), status
    if message:
        flash(message, category)
    return redirect(_back_url(result_id))


def _next_analysis_at(db) -> str:
    """Next analyzer fire from the Ops poller's existing systemd snapshot."""
    snapshot = db.latest_snapshot("ops")
    if snapshot is None:
        return ""
    for timer in snapshot["payload"].get("timers", []):
        unit = timer.get("activates") or timer.get("unit") or ""
        if unit.removesuffix(".service").removesuffix(".timer") == "wireline-inbox-analyze":
            return timer.get("next") or ""
    return ""



@bp.get("/inbox")
def inbox_page():
    config = current_app.config["CENTRE"]
    db = current_app.config["CENTRE_DB"]

    active = _read_args(request.args)
    requested_id = (request.args.get("sel") or "").strip()

    with intel_store(config) as store:
        counts = store.count_inbox_results()
        analysis_summary = store.inbox_last_analysis_summary()

        # A stale Active URL or an old Library link must never make an inactive row look live.
        if active["scope"] == "current" and requested_id:
            requested = store.get_inbox_result(requested_id)
            if requested is not None and not store.is_active_inbox_result(requested_id):
                return redirect(
                    url_for(
                        "inbox.inbox_page",
                        scope="archive",
                        review="any",
                        sel=requested_id,
                        view="detail"
                        if request.args.get("view") == "detail"
                        else None,
                    )
                )
            # Auto-filed cards live under their own filter; a link to one opens it there. A
            # show_me auto-filed card is also in the default view. The operator-filed view keeps
            # the cards it lists.
            if requested is None or not requested["auto_filed"]:
                homes: tuple[str, ...] = ("", "none")
            else:
                homes = ("", "auto") if requested.get("show_me") else ("auto",)
            if (
                requested is not None
                and active["filed"] not in homes
                and not (active["filed"] == "operator" and requested["operator_filed"])
            ):
                return redirect(
                    url_for(
                        "inbox.inbox_page",
                        filed=homes[0] or None,
                        review="any",
                        sel=requested_id,
                        view="detail"
                        if request.args.get("view") == "detail"
                        else None,
                    )
                )

        def listed(review_state: str | None) -> list[dict]:
            return [
                _decorate(r)
                for r in store.list_inbox_results(
                    scope=active["scope"],
                    review_state=review_state,
                    category=active["cat"] or None,
                    result_kind="update" if active["updates"] else None,
                    saved_only=active["saved"],
                    query=active["q"],
                    auto_filed=(active["filed"] == "auto")
                    if active["scope"] == "current" and active["filed"] != "operator"
                    else None,
                    operator_filed=active["filed"] == "operator",
                    show_me_in_queue=active["filed"] != "none",
                    limit=_LIST_LIMIT,
                )
            ]

        results = listed(None if active["review"] == "any" else active["review"])
        if active["scope"] == "current":
            pins = db.inbox_pins()
            if pins and active["review"] == "new":
                # Apply marks a card seen; a pinned one stays in the New view anyway.
                results += [r for r in listed("seen") if r["id"] in pins]
            results = _pin_first(results, pins)
        _attach_focus(results, store.focus_proposals_for_results(r["id"] for r in results))
        facets = _facets(results)
        shown = _apply_filters(results, active)
        selected = next(
            (r for r in shown if r["id"] == requested_id),
            shown[0] if shown else None,
        )
        if selected is not None:
            selected["parent"] = (
                store.get_inbox_result(selected["updates_result_id"])
                if selected.get("updates_result_id")
                else None
            )
            primary = _primary(selected)
            selected["primary_source"] = primary
            selected["supporting_evidence"] = [
                evidence
                for evidence in selected["evidence"]
                if evidence.get("evidence_role") == "supporting"
            ]
            selected["primary_excerpt"] = ""
            if primary.get("item_id"):
                source_item = store.get_item(primary["item_id"])
                if source_item is not None:
                    selected["primary_excerpt"] = _shorten(
                        source_item.summary or source_item.text or "", limit=420
                    )
            selected["has_full_brief"] = bool(
                (store.get_brief(primary["item_id"]) or "").strip()
                if primary.get("item_id")
                else ""
            )
        total = len(results)

        projects = []
        project_errors = {}
        if active["scope"] == "current":
            discovery = active_project_targets(config, max_age=_TARGETS_MAX_AGE)
            projects = _project_options(discovery.targets)
            project_errors = discovery.errors
            _quick_send_keys(shown, projects)
    next_analysis_at = _next_analysis_at(db)

    return render_template(
        "inbox.html",
        inbox_section=active["scope"],
        results=shown,
        total=total,
        counts=counts,
        analysis_summary=analysis_summary,
        next_analysis_at=next_analysis_at,
        facets=facets,
        active=active,
        selected=selected,
        link_args=_link_args(active),
        projects=projects,
        project_errors=project_errors,
        category_tabs=CATEGORY_TABS,
        review_states=REVIEW_STATES,
        verb_labels=VERB_LABELS,
        verb_hints=VERB_HINTS,
        detail_only=request.args.get("view") == "detail",
        displayed_count=len(shown),
        filtered=any(active[k] for k in ("domain", "area", "source", "dest", "day", "q")),
    )


_TRIAGE_WORTH_LIMIT = 200


def _triage_worth_runs(rows: list[dict]) -> list[dict]:
    """Group the store's newest-run-first Worth knowing rows by triage run, order kept."""
    runs: dict[int, dict] = {}
    for row in rows:
        run = runs.setdefault(
            row["run_id"],
            {"id": row["run_id"], "finished_at": row.get("run_finished_at") or "", "entries": []},
        )
        url = row.get("url") or ""
        run["entries"].append(
            {
                "title": _clean(row.get("title")) or url or row["item_id"],
                "url": url,
                "lane": _source_kind_label(row.get("source_kind") or ""),
                "author": _clean(row.get("author")),
                "reason": _clean(row.get("reason")),
                "at": row.get("first_seen_at") or row.get("created_at") or "",
            }
        )
    return list(runs.values())


@bp.get("/inbox/worth-knowing")
def inbox_worth_knowing():
    """Read-only list of what the batch triage put in its Worth knowing bucket, by run."""
    config = current_app.config["CENTRE"]
    with intel_store(config) as store:
        counts = store.count_inbox_results()
        runs = _triage_worth_runs(store.list_triage_worth_knowing(limit=_TRIAGE_WORTH_LIMIT))
    return render_template(
        "inbox_worth_knowing.html",
        inbox_section="worth_knowing",
        counts=counts,
        runs=runs,
    )


@bp.get("/inbox/result/<result_id>/brief")
def inbox_result_brief(result_id: str):
    """Deep read — the whole brief written for the source this result came from.

    The Inbox detail pane summarises; this page is the complete stored document, rendered with
    the same safe markdown subset the Library uses and never truncated. There are three ways for
    it not to exist — no such result, no source attached to it, no brief stored for that source —
    and all three are a plain 404 rather than an empty reading page.
    """
    config = current_app.config["CENTRE"]
    active = _read_args(request.args)
    with intel_store(config) as store:
        row = store.get_inbox_result(result_id)
        if row is None:
            abort(404)
        if not row.get("is_active") and active["scope"] == "current":
            active["scope"] = "archive"
            active["review"] = "any"
        result = _decorate(row)
        source = _primary(result)
        item_id = source.get("item_id") or ""
        if not item_id:
            abort(404)
        brief_md = (store.get_brief(item_id) or "").strip()
        if not brief_md:
            abort(404)
        item = store.get_item(item_id)
    return render_template(
        "inbox_brief.html",
        result=result,
        source=source,
        brief_md=brief_md,
        source_url=(item.url if item is not None else "")
        or source.get("source_url")
        or "",
        back_url=url_for(
            "inbox.inbox_page",
            sel=result_id,
            view="detail",
            **_link_args(active),
        ),
    )


@bp.post("/inbox/result/<result_id>/<action>")
def inbox_result_action(result_id: str, action: str):
    """Every Inbox write: one explicit verb against one result id, one honest answer back."""
    if action not in _ACTIONS:
        abort(404)
    config = current_app.config["CENTRE"]
    db = current_app.config["CENTRE_DB"]
    with intel_store(config, write=True) as store:

        result = store.get_inbox_result(result_id)
        if result is None:
            return _respond(
                store=store,
                result_id=result_id,
                ok=False,
                status=404,
                message="That result no longer exists.",
                category="warn",
            )
        if not store.is_active_inbox_result(result_id):
            return _respond(
                store=store,
                result_id=result_id,
                ok=False,
                status=409,
                message="Archived results are read-only.",
                category="warn",
            )
        from intel import result_actions  # deferred: needs the wired intel path
        if action == "choose":
            selected_action = (request.form.get("selected_action") or "").strip()
            if selected_action not in COMMON_VERBS:
                return _respond(
                    store=store,
                    result_id=result_id,
                    ok=False,
                    status=400,
                    message="Choose an action.",
                    category="warn",
                )
            action = selected_action
        state_actions = {"dismiss", "done", "restore"}
        if action not in state_actions and action not in COMMON_VERBS:
            return _respond(
                store=store,
                result_id=result_id,
                ok=False,
                status=400,
                message=f"{action.capitalize()} is not available for this result type.",
                category="warn",
            )
        ok, message, category = _run(
            action,
            store=store,
            config=config,
            service=result_actions,
            result=result,
        )
        db.record_audit(f"inbox.{action}", result_id)
        if ok:
            note = _applied_note(action)
            if note:
                db.pin_inbox_result(result_id, action=action, note=note)
            elif action in {"done", "dismiss"} and db.unpin_inbox_result(result_id):
                message = f"{message} Unpinned."
        return _respond(
            store=store,
            result_id=result_id,
            ok=ok,
            message=message,
            category=category,
            status=200 if ok else 400,
        )


def _applied_note(action: str) -> str:
    """The note the operator saved with this Send or Keep — the field that action uses."""
    if action == "send":
        return _clean(request.form.get("send_note"))
    if action == "keep":
        return _clean(request.form.get("reference_note"))
    return ""


def _run(
    action: str, *, store, config, service, result: dict
) -> tuple[bool, str, str]:
    result_id = result["id"]
    if action == "keep":
        return _outcome(
            service.keep_result(
                store,
                result_id,
                note=(request.form.get("reference_note") or "").strip(),
                actor=_ACTOR,
            )
        )
    if action == "send":
        destination = (request.form.get("destination") or "").strip()
        if not destination:
            return False, "Choose which project this should go to.", "warn"
        note = _clean(request.form.get("send_note"))
        if len(note) > _SEND_NOTE_LIMIT:
            return False, f"Keep the note to {_SEND_NOTE_LIMIT} characters or fewer.", "warn"
        from intel.project_delivery import target_by_key

        discovery = active_project_targets(config, max_age=_TARGETS_MAX_AGE)
        target = target_by_key(discovery.targets, destination)
        if target is None:
            detail = next(iter(discovery.errors.values()), "")
            suffix = f" {detail}" if detail else ""
            return False, f"That project target is unavailable.{suffix}", "warn"
        # Every operator send goes to the repo's own docs/TODO.md; the
        # shared send also marks its WIRELINE.md entry there done and withdraws other filings.
        ok, message, category = _outcome(
            service.send_project_todo(
                store,
                result_id,
                target=target,
                targets=tuple(discovery.targets),
                note=note,
                actor=_ACTOR,
            )
        )
        return ok, message, category if " (" not in message else "warn"
    if action == "dismiss":
        reason = _dismiss_reason()
        receipt = ""
        if reason:
            # Preserve this decision's context: closing a card is not a subject ban.
            try:
                from intel.brief_engine import append_inbox_feedback

                receipt = append_inbox_feedback(
                    reason,
                    result_id=result_id,
                    card_title=result.get("title") or "",
                    decision_question=result.get("decision_question") or "",
                    path=config.intel_state_dir / "inbox-feedback.md",
                )
            except (OSError, ValueError) as exc:
                return False, f"Could not save the dismissal reason: {exc}", "warn"
        if not store.set_inbox_review_state(
            result_id, "dismissed", actor=_ACTOR, reason=reason
        ):
            if receipt:
                return (
                    False,
                    "The reason was saved, but the result could not be dismissed.",
                    "warn",
                )
            return False, "Could not dismiss that result.", "warn"
        message = (
            f"Dismissed — {reason}. Feedback saved. {receipt}" if reason else "Dismissed."
        )
        withdrawn, clean = _withdraw_filed(store, config, service, result_id)
        todos = _todo_projects(result.get("actions") or [])
        if todos:  # never withdrawn: the operator put it there
            withdrawn = f"{withdrawn} It stays in {', '.join(todos)}'s to-do.".strip()
        return True, f"{message} {withdrawn}".rstrip(), "ok" if clean else "warn"
    if action == "done":
        # Clears the card from the queue and nothing else: a project filing stays where it is.
        # Dismiss withdraws filings; this is the operator's "seen it".
        if not store.set_inbox_review_state(result_id, "seen", actor=_ACTOR):
            return False, "Could not mark that done.", "warn"
        filed = ", ".join(_decorate(dict(result))["filed"])
        return True, (f"Done. It stays in {filed}'s to-do list." if filed else "Done."), "ok"
    if action == "restore":
        # Restoring never re-files: a withdrawn entry comes back only with an explicit send.
        if not store.set_inbox_review_state(result_id, "new", actor=_ACTOR):
            return False, "Could not put that result back.", "warn"
        return True, "Back in the new feed.", "ok"
    abort(404)


def _withdraw_filed(
    store, config, service, result_id: str, *, keep: str | None = None, targets=None
) -> tuple[str, bool]:
    """Withdraw the card's earlier Wireline list entries (all of them, or all but ``keep``).

    Runs only after the dismiss or send succeeded and never undoes it: the outcome comes back as
    text for that action's message (``False`` when anything failed), and each failure also stays
    on its send action, so the card's action log shows it.
    """
    result = store.get_inbox_result(result_id)
    if result is None or not service.withdrawable_deliveries(result, keep_destination=keep):
        return "", True
    try:
        if targets is None:
            targets = active_project_targets(config, max_age=_TARGETS_MAX_AGE).targets
        outcomes = service.withdraw_result_deliveries(
            store, result_id, targets=targets, keep_destination=keep, actor=_ACTOR
        )
    except Exception as exc:  # the dismiss or send itself has already succeeded
        return f"Could not withdraw its earlier project entries: {type(exc).__name__}: {exc}", False
    return " ".join(f"{outcome.message}." for outcome in outcomes), all(
        outcome.ok for outcome in outcomes
    )



def _outcome(outcome) -> tuple[bool, str, str]:
    """Print exactly what the durable action service reported — success is never assumed."""
    return outcome.ok, outcome.message, "ok" if outcome.ok else "warn"


def _dismiss_reason() -> str:
    """Store only the operator's optional free-text dismissal note."""
    return _clean(request.form.get("note"))[:300]
