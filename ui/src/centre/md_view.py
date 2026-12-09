"""Newsletter-grade markdown rendering — the reading surface Discord butchered.

Escape-first, line-based, deliberately small: headings, links, bold, emphasis, bullet lists,
``>`` quotes and paragraphs, the subset the newsletter prompt and the wiki pages produce. Not a
general markdown engine; if the input grows past this subset, extend here (with tests) rather
than importing one.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

from markupsafe import Markup, escape

_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_CODE = re.compile(r"`([^`]+)`")
# ``_text_`` / ``*text*`` not inside a word, so snake_case names and ``2 * 3 * 4`` stay as they are.
_EM = re.compile(r"(?<![\w*])([_*])(?![\s_*])([^_*\n]+?)(?<!\s)\1(?![\w*])")
_TAG = re.compile(r"(<[^>]*>)")
# Obsidian-style ``[[slug]]``, ``[[slug|label]]`` and ``[[slug#heading]]`` wiki links.
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")

# Resolves a wiki link target to a URL, or None when no page has that slug.
WikiLink = Callable[[str], Optional[str]]

# Brief-era section labels (**TL;DR** — …, **What it is** — …): every stored brief uses the
# bold-lead line convention, but the label VOCABULARY drifted across prompt eras (five-section
# reports → compact explainers). Lifting known labels into one visual grammar makes old and new
# briefs read consistently in the Library without rewriting stored documents. The closed set is
# the safety: a paragraph that merely OPENS with bold emphasis stays a paragraph.
_SECTION_LABELS = {
    "tl;dr", "what it is", "why it matters", "why it might matter", "key details",
    "queue reason", "caveat / source", "caveat", "useful detail", "source", "context",
    "suggested direction", "confidence",
}
_SECTION = re.compile(r"^(?:[-*]\s+)?\*\*([^*]{1,40}?)\*\*\s*[:—–-]?\s*(.*)$")


def _inline(text: str, wikilink: Optional[WikiLink] = None) -> str:
    safe = str(escape(text))
    if wikilink is not None:
        def _wiki(match: re.Match) -> str:
            label = match.group(2) or match.group(1)
            url = wikilink(match.group(1).strip())
            if url is None:
                return f'<span class="md-wikilink-missing">{label}</span>'
            return f'<a href="{escape(url)}">{label}</a>'
        safe = _WIKILINK.sub(_wiki, safe)
    safe = _LINK.sub(r'<a href="\2" target="_blank" rel="noopener">\1</a>', safe)
    safe = _BOLD.sub(r"<strong>\1</strong>", safe)
    safe = _CODE.sub(r"<code>\1</code>", safe)
    # Emphasis only in text between the tags made above, never inside an href or attribute.
    return "".join(part if part.startswith("<") else _EM.sub(r"<em>\2</em>", part)
                   for part in _TAG.split(safe))


def render(text: str, wikilink: Optional[WikiLink] = None) -> Markup:
    """Markdown subset -> HTML: #/##/### headings, bullets grouped into lists, ``>`` quote lines,
    paragraphs.

    With ``wikilink``, ``[[slug]]`` links become links to the URL it returns."""
    out: list[str] = []
    bullets: list[str] = []

    def _flush_bullets() -> None:
        if bullets:
            out.append("<ul>" + "".join(f"<li>{b}</li>" for b in bullets) + "</ul>")
            bullets.clear()

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            _flush_bullets()
            continue
        sec = _SECTION.match(line)
        if sec and sec.group(1).strip().rstrip(":").lower() in _SECTION_LABELS:
            _flush_bullets()
            label = str(escape(sec.group(1).strip().rstrip(":").lower()))
            body = _inline(sec.group(2), wikilink) if sec.group(2) else ""
            out.append(f'<p class="md-sec"><span class="md-lab">{label} ▸</span> {body}</p>')
            continue
        if line.startswith("### "):
            _flush_bullets()
            out.append(f"<h4>{_inline(line[4:], wikilink)}</h4>")
        elif line.startswith("## "):
            _flush_bullets()
            out.append(f"<h3>{_inline(line[3:], wikilink)}</h3>")
        elif line.startswith("# "):
            _flush_bullets()
            out.append(f"<h3>{_inline(line[2:], wikilink)}</h3>")
        elif line.startswith(("- ", "* ", "• ")):
            bullets.append(_inline(line[2:], wikilink))
        elif line == ">" or line.startswith("> "):
            _flush_bullets()
            out.append(f"<blockquote><p>{_inline(line[2:], wikilink)}</p></blockquote>")
        else:
            _flush_bullets()
            out.append(f"<p>{_inline(line, wikilink)}</p>")
    _flush_bullets()
    return Markup("\n".join(out))
