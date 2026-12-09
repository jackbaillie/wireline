"""Pure-text model of a project's Wireline list (``docs/WIRELINE.md``).

``project_delivery`` uses this module for local lists and embeds its source verbatim at the top of
the helper program it runs over SSH, so both hosts edit lists with the same code. Keep it
stdlib-only with no package imports, and Python 3.8 compatible.

Layout::

    # Wireline list
    <intro>

    ## Inbox
    Last reviewed: ...            (review state, stays directly under the heading)
    <preamble prose and not-yet-sorted ("loose") entries>
    ### High
    - [ ] **Title** — ...
      <indented continuation lines>
    ### Medium
    ### Low

    ## Done
    - [x] **Title** — ...
      Done: 2026-11-08 — <note>

An entry block is a ``- [ ]``/``- [x]`` line plus the indented nonblank lines after it. Moving a
block keeps its bytes, except the checkbox tick and the appended ``Done:`` line. Done entries
are never edited, refreshed, withdrawn or deleted.
"""

import hashlib
import re
from typing import Dict, List, Optional, Tuple

LIST_INTRO = (
    "# Wireline list\n\nEntries are delivered by Wireline for review; "
    "the repo\u2019s own work lives in docs/TODO.md.\n"
)
HEADING = "## Inbox"
DONE_HEADING = "## Done"
LEVELS = ("high", "medium", "low")
MAX_ENTRY_BYTES = 256 * 1024
MAX_NOTE_CHARS = 500
SECTION_END = re.compile(r"^#{1,2} ")
# ``###``-and-deeper headings end an entry but stay inside the Inbox section.
SUBHEADING = re.compile(r"^#{3,}[ \t]")
LEVEL_HEADING = re.compile(r"^### (High|Medium|Low)[ \t\r]*$")
ENTRY = re.compile(r"^- \[[ xX]\] ")
TICKED = re.compile(r"^- \[[xX]\] ")
FENCE = re.compile(r"^ {0,3}(?:```|~~~)")
OWNED_MARKER = re.compile(r"^[ \t]*<!-- (inbox-result|library-subject):(\S+?) -->[ \t]*\r?$")
TITLE = re.compile(r"\*\*(.+?)\*\*")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Review state written by the repo's own review pass, never by delivery:
# ``Last reviewed: YYYY-MM-DD`` directly under the heading, and per-entry lines such as
# ``  Review 2026-10-16: keep — <reason>`` immediately after an entry's paragraph. Both end a
# marker-owned paragraph, so guarded updates never treat them as part of an entry.
LAST_REVIEWED = re.compile(r"^Last reviewed: \d{4}-\d{2}-\d{2}\s*$")
REVIEW_STATE = re.compile(r"^(?:Last reviewed: \d{4}-\d{2}-\d{2}\s*|\s+Review \d{4}-\d{2}-\d{2}:.*)$")
# Lines a refresh keeps from the old entry: repo/operator-owned metadata, not decision text.
KEPT_ON_REFRESH = re.compile(
    r"^[ \t]+(?:Agent last seen: |Operator note\b|Review \d{4}-\d{2}-\d{2}:)"
)


class ProjectDeliveryError(RuntimeError):
    """A target or Wireline list write failed without executing project work."""


OPEN_ENTRY = re.compile(r"^- \[ \] \S")


def entry_shape_error(entry: str) -> Optional[str]:
    """Why ``entry`` is not exactly one open list entry, or None.

    The first line must be ``- [ ] …``; every later line must be indented, nonblank and must not
    start a heading or another list item. Model-written text inside an entry can then never add
    a section, a second entry or a line outside its own block.
    """
    lines = entry.split("\n")
    if "\r" in entry or not OPEN_ENTRY.match(lines[0]):
        return "list entry must be one '- [ ]' line"
    for line in lines[1:]:
        content = line.strip()
        if not content or line[0] not in " \t" or content.startswith(("#", "- ")):
            return "list entry continuation lines must be indented text"
    return None


def marker_is_line(text: str, marker: str) -> bool:
    return any(line.strip() == marker for line in text.splitlines())


def _section(lines: List[str], title: str, label: str) -> Optional[Tuple[int, int]]:
    """``(heading, end)`` of the one ``title`` section; None when absent."""
    found = [i for i, line in enumerate(lines) if line.strip() == title]
    if len(found) > 1:
        raise ProjectDeliveryError(label + " conflict: ambiguous " + title + " section")
    if not found:
        return None
    end = next(
        (i for i in range(found[0] + 1, len(lines)) if SECTION_END.match(lines[i])), len(lines)
    )
    return found[0], end


def _in_done(lines: List[str], index: int, label: str) -> bool:
    done = _section(lines, DONE_HEADING, label)
    return done is not None and done[0] < index < done[1]


def _level_heading(level: str) -> str:
    return "### " + level.capitalize()


def _spliced(lines: List[str], low: int, at: int, new: List[str]) -> str:
    """Put ``new`` at ``at`` (after any blank lines back to ``low``), one blank line each side."""
    keep = at
    while keep > low and not lines[keep - 1].strip():
        keep -= 1
    body = lines[:keep] + [""] + new + ([""] if at < len(lines) else []) + lines[at:]
    return "\n".join(body) + "\n"


def inserted(text: Optional[str], entry: str, importance: str = "medium") -> str:
    """Append ``entry`` to the end of its ``### <Importance>`` subsection of ``## Inbox``.

    A missing subsection is created in High, Medium, Low order, after any loose entries.
    """
    if importance not in LEVELS:
        raise ProjectDeliveryError("invalid importance: " + repr(importance))
    heading_line = _level_heading(importance)
    if not text or not text.strip():
        return LIST_INTRO + "\n" + HEADING + "\n\n" + heading_line + "\n\n" + entry + "\n"
    lines = text.rstrip("\n").split("\n")
    heading = next((i for i, line in enumerate(lines) if line.strip() == HEADING), None)
    if heading is None:
        return "\n".join(lines) + "\n\n" + HEADING + "\n\n" + heading_line + "\n\n" + entry + "\n"
    end = next(
        (i for i in range(heading + 1, len(lines)) if SECTION_END.match(lines[i])), len(lines)
    )
    levels: Dict[str, int] = {}
    for index in range(heading + 1, end):
        match = LEVEL_HEADING.match(lines[index])
        if match and match.group(1).lower() not in levels:
            levels[match.group(1).lower()] = index
    if importance in levels:
        start = levels[importance] + 1
        stop = next((i for i in range(start, end) if SUBHEADING.match(lines[i])), end)
        return _spliced(lines, start, stop, [entry])
    later = [levels[level] for level in LEVELS[LEVELS.index(importance) + 1:] if level in levels]
    return _spliced(lines, heading + 1, min(later) if later else end, [heading_line, "", entry])


def _owning_checklist(lines: List[str], index: int, heading: int, label: str) -> int:
    """Walk up from a marker to the checklist line that owns it.

    Review lines may sit inside an entry (not only after its marker), so skip them; a
    blank line or section end means the entry has no checklist line of its own.
    """
    start = index
    while start > heading + 1:
        start -= 1
        if SECTION_END.match(lines[start]) or not lines[start].strip():
            break
        if ENTRY.match(lines[start]):
            break
    if not ENTRY.match(lines[start]):
        raise ProjectDeliveryError(label + " conflict: missing checklist entry")
    if any(SECTION_END.match(line) for line in lines[heading + 1:start]):
        raise ProjectDeliveryError(label + " conflict: marker outside inbox section")
    return start


def _entry_end(lines: List[str], stop: int) -> bool:
    line = lines[stop]
    return (
        not line.strip()
        or line.startswith("- ")
        or bool(SECTION_END.match(line))
        or bool(SUBHEADING.match(line))
    )


def refresh_candidate_text(
    text: Optional[str],
    entry: str,
    marker: str,
    require_existing: bool,
    importance: str = "medium",
) -> str:
    """Rewrite the marked checklist with ``entry`` (a refreshed decision), retaining all other bytes.

    Keeps the entry's checkbox, its ``Note:``/``Requested:`` lines (older operator sends) and its
    repo-owned ``Agent last seen``/``Operator note``/``Review`` lines. A missing entry is inserted
    unless ``require_existing``; an entry in ``## Done`` is never touched.
    """
    label = "candidate refresh"
    text = text or ""
    lines = text.splitlines(keepends=True)
    markers = [i for i, line in enumerate(lines) if line.strip() == marker]
    headings = [i for i, line in enumerate(lines) if line.strip() == HEADING]
    if len(markers) > 1 or len(headings) > 1:
        raise ProjectDeliveryError(label + " conflict: ambiguous marker or inbox section")
    if not markers:
        if require_existing:
            raise ProjectDeliveryError(label + " conflict: delivered entry is missing")
        return inserted(text, entry, importance)
    index = markers[0]
    if _in_done(lines, index, label):
        return text
    heading = headings[0] if headings else None
    if heading is None or index <= heading:
        raise ProjectDeliveryError(label + " conflict: marker outside inbox section")
    start = _owning_checklist(lines, index, heading, label)
    stop = index + 1
    while stop < len(lines) and not _entry_end(lines, stop) and not REVIEW_STATE.match(lines[stop]):
        stop += 1
    newline = "\r\n" if lines[index].endswith("\r\n") else "\n"
    body = [
        line + newline for line in entry.splitlines()
        if line.strip() != marker and not line.startswith(("  Note:", "  Requested:"))
    ]
    body[0] = re.sub(r"^- \[[ xX]\]", lines[start][:5], body[0])
    body += [line for line in lines[start:stop] if line.startswith(("  Note:", "  Requested:"))]
    body += [line for line in lines[start + 1:stop] if KEPT_ON_REFRESH.match(line)]
    if body and not body[-1].endswith(("\r", "\n")):
        body[-1] += newline
    body.append(lines[index])
    return "".join(lines[:start] + body + lines[stop:])


def withdraw_candidate_text(text: Optional[str], marker: str) -> Tuple[Optional[str], str]:
    """Remove the open checklist entry that owns ``marker``; returns ``(text, outcome)``.

    The entry runs from its ``- [ ]`` line through the marker line and on through the lines that
    directly follow it (review ``Review YYYY-MM-DD:`` lines), up to a blank line, the next entry
    or a heading. One adjacent blank line goes with it so no double blank remains; every other
    byte is kept. ``"ticked"``: a ticked entry, or any entry in ``## Done``, is the repo's own
    record and stays. ``"absent"``: the marker is gone already.
    """
    label = "candidate withdrawal"
    lines = (text or "").splitlines(keepends=True)
    markers = [i for i, line in enumerate(lines) if line.strip() == marker]
    if not markers:
        return text, "absent"
    headings = [i for i, line in enumerate(lines) if line.strip() == HEADING]
    if len(markers) > 1 or len(headings) > 1:
        raise ProjectDeliveryError(label + " conflict: ambiguous marker or inbox section")
    index = markers[0]
    if _in_done(lines, index, label):
        return text, "ticked"
    heading = headings[0] if headings else None
    if heading is None or index <= heading:
        raise ProjectDeliveryError(label + " conflict: marker outside inbox section")
    start = _owning_checklist(lines, index, heading, label)
    if TICKED.match(lines[start]):
        return text, "ticked"
    stop = index + 1
    while stop < len(lines) and not _entry_end(lines, stop):
        stop += 1
    # Later indented paragraphs belong to this entry too; left behind they would read as part of
    # the entry above.
    stop = _block_end(lines, stop, len(lines))
    before, after = lines[:start], lines[stop:]
    if after and not after[0].strip():
        after = after[1:]
    elif not after and before and not before[-1].strip():
        before = before[:-1]
    # A level subsection this withdrawal emptied loses its heading too.
    previous = len(before) - 1
    while previous >= 0 and not before[previous].strip():
        previous -= 1
    following = next((line for line in after if line.strip()), None)
    if (previous >= 0 and LEVEL_HEADING.match(before[previous])
            and (following is None or SECTION_END.match(following)
                 or SUBHEADING.match(following))):
        before = before[:previous]
        while before and not before[-1].strip() and (not after or not after[0].strip()):
            before = before[:-1]
    return "".join(before + after), "withdrawn"


def list_version(text: Optional[str]) -> str:
    """Opaque optimistic-concurrency token for a list's content (``absent`` when missing)."""
    if text is None:
        return "absent"
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _indented(line: str) -> bool:
    return bool(line.strip()) and line[:1] in (" ", "\t")


def _block_end(lines: List[str], index: int, high: int) -> int:
    """End of an entry block whose first continuation line is ``index``.

    The block takes indented lines, blank lines followed by more indented lines (a later
    paragraph of the same entry), and everything inside an indented code fence, so a body with
    blank lines or a fenced snippet never splits from its entry. A fence left open stops at the
    next ``#``/``##``/level heading.
    """
    fenced = False
    while index < high:
        line = lines[index]
        if fenced:
            if SECTION_END.match(line) or LEVEL_HEADING.match(line):
                break
            if FENCE.match(line.lstrip(" \t")):
                fenced = False
            index += 1
            continue
        if _indented(line):
            if FENCE.match(line.lstrip(" \t")):
                fenced = True
            index += 1
            continue
        if line.strip():
            break
        following = index
        while following < high and not lines[following].strip():
            following += 1
        if following < high and _indented(lines[following]):
            index = following
            continue
        break
    return index


def _items(lines: List[str], low: int, high: int) -> List[Tuple[str, int, int, str]]:
    """Classify ``lines[low:high]`` as ``block``/``level``/``heading``/``blank``/``prose`` runs."""
    items: List[Tuple[str, int, int, str]] = []
    index = low
    fenced = False
    while index < high:
        line = lines[index]
        if fenced or FENCE.match(line):
            if FENCE.match(line):
                fenced = not fenced
            items.append(("prose", index, index + 1, ""))
            index += 1
            continue
        if ENTRY.match(line):
            start = index
            index = _block_end(lines, index + 1, high)
            items.append(("block", start, index, ""))
            continue
        match = LEVEL_HEADING.match(line)
        if match:
            items.append(("level", index, index + 1, match.group(1).lower()))
        elif SUBHEADING.match(line):
            items.append(("heading", index, index + 1, line.strip()))
        else:
            items.append(("blank" if not line.strip() else "prose", index, index + 1, ""))
        index += 1
    return items


def _entry(lines: List[str], start: int, stop: int, section: str) -> Dict[str, object]:
    first = lines[start]
    key = ""
    result_id = None
    for line in lines[start + 1:stop]:
        owned = OWNED_MARKER.match(line)
        if owned:
            key = owned.group(1) + ":" + owned.group(2)
            if owned.group(1) == "inbox-result":
                result_id = owned.group(2)
            break
    content = first[6:].rstrip("\r\n")
    if not key:
        key = "text:" + hashlib.sha1(content.rstrip().encode("utf-8")).hexdigest()[:12]
    title = TITLE.search(content)
    return {
        "key": key,
        "result_id": result_id,
        "checked": bool(TICKED.match(first)),
        "section": section,
        "title": title.group(1) if title else content.strip(),
        "text": "".join(lines[start:stop]).rstrip("\r\n"),
        "start": start,
        "stop": stop,
    }


def _layout(text: str) -> Dict[str, object]:
    lines = text.splitlines(keepends=True)
    inbox = _section(lines, HEADING, "list review")
    done = _section(lines, DONE_HEADING, "list review")
    items: List[Tuple[str, int, int, str]] = []
    entries: List[Dict[str, object]] = []
    if inbox is not None:
        items = _items(lines, inbox[0] + 1, inbox[1])
        section = "loose"
        for kind, start, stop, value in items:
            if kind == "level":
                section = value
            elif kind == "heading":
                section = "loose"
            elif kind == "block":
                entries.append(_entry(lines, start, stop, section))
    if done is not None:
        for kind, start, stop, _value in _items(lines, done[0] + 1, done[1]):
            if kind == "block":
                entries.append(_entry(lines, start, stop, "done"))
    seen: Dict[str, int] = {}
    for entry in entries:
        key = str(entry["key"])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            entry["key"] = key + "~" + str(seen[key])
    return {"lines": lines, "inbox": inbox, "done": done, "items": items, "entries": entries}


_PUBLIC_ENTRY_FIELDS = ("key", "result_id", "checked", "section", "title", "text")


def list_entries(text: Optional[str]) -> List[Dict[str, object]]:
    """Inbox and Done entry blocks in file order.

    ``key`` comes from the entry's ``inbox-result``/``library-subject``
    marker, else ``text:<sha1 of the checklist text after the checkbox>[:12]``; repeated keys
    get a ``~2``, ``~3`` suffix in file order.
    """
    if not text:
        return []
    layout = _layout(text)
    return [
        {field: entry[field] for field in _PUBLIC_ENTRY_FIELDS}
        for entry in layout["entries"]  # type: ignore[union-attr]
    ]


def _counts(sections: List[str]) -> Dict[str, int]:
    return {name: sections.count(name) for name in LEVELS + ("loose", "done")}


def _terminated(line: str, newline: str) -> str:
    return line if line.endswith("\n") else line + newline


def _note(value: object) -> str:
    if not isinstance(value, str) or "\x00" in value:
        raise ProjectDeliveryError("list review notes must be text without NUL bytes")
    return " ".join(value.split())[:MAX_NOTE_CHARS].rstrip()


def validated_review(
    levels: object, done: object, today: object
) -> Tuple[Dict[str, str], Dict[str, str], str]:
    if not isinstance(today, str) or not DATE.match(today):
        raise ProjectDeliveryError("list review date must be YYYY-MM-DD")
    if not isinstance(levels, dict) or not isinstance(done, dict):
        raise ProjectDeliveryError("list review levels and done must be objects")
    for key, level in levels.items():
        if not isinstance(key, str) or level not in LEVELS:
            raise ProjectDeliveryError("invalid list review level for " + repr(key))
    notes: Dict[str, str] = {}
    for key, note in done.items():
        if not isinstance(key, str):
            raise ProjectDeliveryError("invalid list review key")
        notes[key] = _note(note) or "done"
    return dict(levels), notes, today


def review_list_text(
    text: Optional[str],
    levels: Dict[str, str],
    done: Dict[str, str],
    today: str,
    sweep: bool = True,
) -> Tuple[Optional[str], Dict[str, object]]:
    """Rank, sort and close out Inbox entries; returns ``(text, result)``.

    ``levels`` moves entries to that ``### High|Medium|Low`` subsection; ``done`` ticks entries
    and moves them to ``## Done`` with ``  Done: <today> — <note>``. With ``sweep``, already
    ticked Inbox entries also move to Done (``ticked``) and loose entries without a level go to
    Medium. Within a subsection, entries already there keep their order and moved-in entries
    follow in file order. Unknown keys (including entries already in Done) are reported in
    ``unknown``. Returns the input text unchanged (same object) when nothing moves.
    """
    levels, done, today = validated_review(levels, done, today)
    if text:
        layout = _layout(text)
    else:
        layout = {"lines": [], "inbox": None, "done": None, "items": [], "entries": []}
    entries: List[Dict[str, object]] = layout["entries"]  # type: ignore[assignment]
    inbox_entries = [entry for entry in entries if entry["section"] != "done"]
    present = {str(entry["key"]) for entry in inbox_entries}
    unknown = [key for key in dict.fromkeys(list(levels) + list(done)) if key not in present]
    targets: Dict[str, str] = {}
    for entry in inbox_entries:
        key = str(entry["key"])
        section = str(entry["section"])
        if key in done or (sweep and entry["checked"]):
            targets[key] = "done"
        elif key in levels:
            targets[key] = levels[key]
        else:
            targets[key] = "medium" if sweep and section == "loose" else section
    moved = [
        str(entry["key"]) for entry in inbox_entries
        if targets[str(entry["key"])] not in ("done", entry["section"])
    ]
    finished = [str(entry["key"]) for entry in inbox_entries if targets[str(entry["key"])] == "done"]
    after = [targets[str(entry["key"])] for entry in inbox_entries] + [
        "done" for entry in entries if entry["section"] == "done"
    ]
    result: Dict[str, object] = {
        "moved": moved, "done": finished, "unknown": unknown, "counts": _counts(after)
    }
    if not moved and not finished:
        result["counts"] = _counts([str(entry["section"]) for entry in entries])
        return text, result
    if any(kind == "heading" for kind, _start, _stop, _value in layout["items"]):  # type: ignore[union-attr]
        names = [value for kind, _s, _t, value in layout["items"] if kind == "heading"]  # type: ignore[union-attr]
        raise ProjectDeliveryError("list review conflict: unsupported Inbox subsection " + repr(names[0]))
    return _render(layout, targets, done, today), result


def _render(
    layout: Dict[str, object], targets: Dict[str, str], notes: Dict[str, str], today: str
) -> str:
    lines: List[str] = layout["lines"]  # type: ignore[assignment]
    heading, end = layout["inbox"]  # type: ignore[misc]
    items: List[Tuple[str, int, int, str]] = layout["items"]  # type: ignore[assignment]
    entries: List[Dict[str, object]] = layout["entries"]  # type: ignore[assignment]
    newline = "\r\n" if lines[heading].endswith("\r\n") else "\n"
    first = next(
        (i for i, item in enumerate(items) if item[0] in ("block", "level")), len(items)
    )
    preamble_end = items[first][1] if first < len(items) else end
    out = lines[:heading] + [_terminated(lines[heading], newline)]
    out += [_terminated(line, newline) for line in lines[heading + 1:preamble_end]]
    while len(out) > heading + 1 and not out[-1].strip():
        out.pop()

    def add(chunk: List[str]) -> None:
        if out[-1].strip():
            out.append(newline)
        out.extend(_terminated(line, newline) for line in chunk)

    # Prose found among entries stays in the Inbox, above the subsections, in file order.
    paragraph: List[str] = []
    for kind, start, _stop, _value in items[first:]:
        if kind == "prose":
            paragraph.append(lines[start])
        elif paragraph:
            add(paragraph)
            paragraph = []
    if paragraph:
        add(paragraph)
    inbox = [entry for entry in entries if entry["section"] != "done"]
    by_key = {str(entry["key"]): entry for entry in inbox}

    def block(key: str) -> List[str]:
        entry = by_key[key]
        return lines[int(entry["start"]):int(entry["stop"])]  # type: ignore[call-overload]

    for entry in inbox:
        if targets[str(entry["key"])] == "loose":
            add(block(str(entry["key"])))
    for level in LEVELS:
        staying = [
            str(e["key"]) for e in inbox if e["section"] == level and targets[str(e["key"])] == level
        ]
        arriving = [
            str(e["key"]) for e in inbox if e["section"] != level and targets[str(e["key"])] == level
        ]
        if not staying and not arriving:
            continue  # an emptied subsection is dropped on rewrite
        add([_level_heading(level)])
        for key in staying + arriving:
            add(block(key))
    finished: List[str] = []
    for entry in inbox:
        key = str(entry["key"])
        if targets[key] != "done":
            continue
        moved = [_terminated(line, newline) for line in block(key)]
        if not TICKED.match(moved[0]):
            moved[0] = "- [x] " + moved[0][6:]
        note = notes.get(key) or "ticked"
        moved.append("  Done: " + today + " \u2014 " + note + newline)
        if finished:
            finished.append(newline)
        finished.extend(moved)
    head = out[:heading]
    body = out[heading:]
    rest = lines[end:]
    done = layout["done"]
    if finished and done is None:
        body.append(newline)
        body += [DONE_HEADING + newline, newline] + finished
        finished = []
    if rest and body[-1].strip():
        body.append(newline)
    if finished:
        done_start, done_end = done  # type: ignore[misc]
        if done_start < heading:
            head = _appended(lines[:heading], done_start, done_end, finished, newline)
        else:
            rest = _appended(rest, done_start - end, done_end - end, finished, newline)
    return "".join(head + body + rest)


def _appended(
    segment: List[str], start: int, stop: int, chunk: List[str], newline: str
) -> List[str]:
    """``segment`` with ``chunk`` at the end of the section whose heading is ``start``."""
    keep = stop
    while keep > start + 1 and not segment[keep - 1].strip():
        keep -= 1
    out = segment[:keep]
    out[-1] = _terminated(out[-1], newline)
    out += [newline] + chunk
    if stop < len(segment):
        out += [newline] + segment[stop:]
    return out


def mark_done_text(
    text: Optional[str], result_id: str, note: str, today: str
) -> Tuple[Optional[str], bool]:
    """Tick the open Inbox entry for ``result_id`` and move only it to ``## Done``."""
    if not isinstance(result_id, str) or not result_id or any(c in result_id for c in "\r\n\x00 "):
        raise ProjectDeliveryError("invalid result id")
    key = "inbox-result:" + result_id
    entry = next(
        (entry for entry in list_entries(text) if entry["key"] == key), None
    )
    if entry is None or entry["section"] == "done" or entry["checked"]:
        validated_review({}, {key: note}, today)
        return text, False
    updated, _result = review_list_text(text, {}, {key: note}, today, sweep=False)
    return updated, True


# --- the repo's own docs/TODO.md (every operator send) ------------------------------------------
# Append-only: Wireline inserts its entry blocks into a ``## From Wireline`` section (created at
# the END of the file when missing) and never changes any byte it did not insert (a repo's TODO.md
# can hold an operator section that must stay byte-identical).

TODO_SECTION = "## From Wireline"
TODO_MARKER = re.compile(r"<!-- wireline-todo:(\S+?) -->")


def todo_marker(result_id: str) -> str:
    if not isinstance(result_id, str) or not result_id or any(c in result_id for c in "\r\n\x00 ->"):
        raise ProjectDeliveryError("invalid result id")
    return "<!-- wireline-todo:" + result_id + " -->"


def _one_line(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n\x00"):
        raise ProjectDeliveryError("invalid " + label)
    return value


def todo_upsert_text(
    text: Optional[str], result_id: str, entry: str, lines: List[str]
) -> Tuple[str, bool]:
    """``(text, added)``: the entry for ``result_id`` (``entry`` is its ``- [ ] …`` first line,
    ending with its marker) with any of ``lines`` (indented by two spaces) it does not have yet.

    An existing entry (its marker anywhere in the file) only gains the missing lines, right after
    its last indented line; a new one goes at the end of the ``## From Wireline`` section, which is
    appended to the end of the file when missing. All other bytes are kept.
    """
    marker = todo_marker(result_id)
    entry = _one_line(entry, "to-do entry")
    if not entry.startswith("- [ ] ") or not entry.endswith(marker):
        raise ProjectDeliveryError("to-do entry must be a '- [ ]' line ending with its marker")
    wanted = ["  " + _one_line(line, "to-do entry line").strip() for line in lines]
    if len((entry + "".join(wanted)).encode("utf-8")) > MAX_ENTRY_BYTES:
        raise ProjectDeliveryError("to-do entry is too large")
    text = text or ""
    rows = text.splitlines(keepends=True)
    newline = "\r\n" if rows and rows[0].endswith("\r\n") else "\n"
    start = next((i for i, row in enumerate(rows) if marker in row and ENTRY.match(row)), None)
    if start is not None:
        stop = start + 1
        while stop < len(rows) and rows[stop].startswith("  ") and rows[stop].strip():
            stop += 1
        have = {row.rstrip("\r\n") for row in rows[start + 1:stop]}
        new = [line for line in dict.fromkeys(wanted) if line not in have]
        if not new:
            return text, False
        head = rows[:stop]
        head[-1] = _terminated(head[-1], newline)
        return "".join(head + [line + newline for line in new] + rows[stop:]), True
    block = [entry + newline] + [line + newline for line in dict.fromkeys(wanted)]
    heading = next((i for i, row in enumerate(rows) if row.rstrip("\r\n") == TODO_SECTION), None)
    if heading is None:
        prefix = text if not text or text.endswith(("\n", "\r")) else text + newline
        gap = newline if prefix.strip() else ""
        return prefix + gap + TODO_SECTION + newline + newline + "".join(block), True
    end = next((i for i in range(heading + 1, len(rows)) if SECTION_END.match(rows[i])), len(rows))
    insert_at = end
    while insert_at > heading + 1 and not rows[insert_at - 1].strip():
        insert_at -= 1  # after the section's last line, before its trailing blank lines
    head = rows[:insert_at]
    if head:
        head[-1] = _terminated(head[-1], newline)
    if insert_at == heading + 1:
        block = [newline] + block
    tail = rows[insert_at:]
    if tail and tail[0].strip():
        block = block + [newline]
    return "".join(head + block + tail), True
