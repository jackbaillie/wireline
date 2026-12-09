"""Email delivery — the 'full daily read', sent in PARALLEL with Discord (never replacing it).

Two transports behind one seam (``send_email``), chosen by ``EMAIL_PROVIDER``:
- **resend** (default): a Resend HTTP API key over stdlib ``urllib`` — a **send-only**, instantly
  revocable credential with no mailbox access (much lower blast radius than a Gmail app-password).
- **smtp**: stdlib ``smtplib``+STARTTLS (e.g. a *burner* Gmail app-password) — no third-party SaaS.
Adding another provider is one function + a branch; the callers don't change. The body is the
newsletter's own markdown blocks rendered to text/plain plus a self-contained editorial HTML email.

Inert until ``EMAIL_ENABLED=1`` + the chosen provider's creds are set — ``from_env`` returns None otherwise.
"""
from __future__ import annotations

import html as _html
import json
import os
import re
import smtplib
import urllib.error
import urllib.request
from datetime import datetime, timezone
from dataclasses import dataclass
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_STORY = re.compile(r"^(\d+)\.\s+\*\*(.+?)\*\*\s*$")
_WHY = re.compile(r"^\*\*(Why you care|Why it matters):\*\*\s*(.*)$", re.IGNORECASE)
_FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
# Palette — light theme, dark-mode tolerant: tinted (never pure-black) neutrals and mid-strength
# accents survive Gmail/Apple Mail auto-inversion without cratering contrast.
_ACCENT = "#175CD3"
_INK = "#172033"
_MUTED = "#526176"
_PAGE_BG = "#EFF2F6"
_RULE = "#E6EAF0"
_SAVED_BG = "#FAF6EA"      # "Saved by you" band — warm paper tint, quiet not garish
_SAVED_RULE = "#ECE2C6"
_SAVED_ACCENT = "#8A6116"
_BODY_STYLE = f"margin:0 0 12px;color:{_INK};font-family:{_FONT};font-size:16px;line-height:1.6"
_LINK_STYLE = (
    f"color:{_ACCENT};font-family:{_FONT};font-weight:600;text-decoration:underline;"
    "text-decoration-thickness:1px;text-underline-offset:2px"
)
# Source links sit on their own line; inline-block + vertical padding grows the tap target.
_SOURCE_LINK_STYLE = _LINK_STYLE + ";display:inline-block;padding:4px 0"
_RESEND_ENDPOINT = "https://api.resend.com/emails"
# Resend's API is behind Cloudflare, which 403s the default "Python-urllib" UA with error 1010
# (same gotcha as the Discord webhook). Always send a real User-Agent.
_USER_AGENT = "wireline/0.1 (+https://github.com)"


@dataclass
class EmailConfig:
    provider: str = "resend"           # "resend" | "smtp"
    to_addr: str = ""
    from_addr: str = ""
    sender_name: str = "Wireline"
    api_key: str = ""                  # resend
    smtp_host: str = "smtp.gmail.com"  # smtp
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""

    @classmethod
    def from_env(cls) -> Optional["EmailConfig"]:
        """Build from env, or None when disabled / missing creds for the chosen provider (email no-ops)."""
        if os.getenv("EMAIL_ENABLED", "0") != "1":
            return None
        to_addr = os.getenv("EMAIL_TO", "").strip()
        if not to_addr:
            return None
        provider = os.getenv("EMAIL_PROVIDER", "resend").strip().lower()
        sender_name = os.getenv("EMAIL_SENDER_NAME", "Wireline").strip()
        if provider == "resend":
            key = os.getenv("RESEND_API_KEY", "").strip()
            if not key:
                return None
            # onboarding@resend.dev works out-of-the-box (to your Resend account email) with no domain.
            return cls(provider="resend", api_key=key, to_addr=to_addr, sender_name=sender_name,
                       from_addr=(os.getenv("EMAIL_FROM", "").strip() or "onboarding@resend.dev"))
        # smtp
        user = os.getenv("SMTP_USER", "").strip()
        password = os.getenv("SMTP_PASSWORD", "").strip()
        if not (user and password):
            return None
        return cls(provider="smtp", to_addr=to_addr, sender_name=sender_name,
                   from_addr=(os.getenv("EMAIL_FROM", "").strip() or user),
                   smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com").strip(),
                   smtp_port=int(os.getenv("SMTP_PORT", "587")),
                   smtp_user=user, smtp_password=password)


def _bold_plain(text: str) -> str:
    escaped = _html.escape(text, quote=False)
    return _BOLD.sub(r"<strong>\1</strong>", escaped)


def _inline(text: str, *, link_style: str = _LINK_STYLE) -> str:
    """Escape text and render the newsletter's deliberately small inline-markdown subset."""
    out: list[str] = []
    cursor = 0
    for match in _LINK.finditer(text):
        out.append(_bold_plain(text[cursor:match.start()]))
        label = _bold_plain(match.group(1))
        href = _html.escape(match.group(2), quote=True)
        out.append(f'<a href="{href}" style="{link_style}">{label}</a>')
        cursor = match.end()
    out.append(_bold_plain(text[cursor:]))
    return "".join(out)


def _render_bullets(items: list[str], *, color: str = _INK) -> str:
    if not items:
        return ""
    rows = "".join(
        f'<li style="margin:0 0 8px;padding:0 0 0 4px;color:{color};font-family:{_FONT};'
        f'font-size:16px;line-height:1.6">{_inline(item)}</li>'
        for item in items
    )
    return f'<ul style="margin:0 0 12px;padding:0 0 0 20px">{rows}</ul>'

def _render_subheading(text: str) -> str:
    return (
        f'<h3 style="margin:16px 0 8px;color:{_INK};font-family:{_FONT};font-size:18px;'
        f'font-weight:700;line-height:1.4;letter-spacing:-0.01em">{_inline(text)}</h3>'
    )


def _render_generic(lines: list[str]) -> str:
    out: list[str] = []
    bullets: list[str] = []

    def _flush() -> None:
        if bullets:
            out.append(_render_bullets(bullets))
            bullets.clear()

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("### "):
            _flush()
            out.append(_render_subheading(s[4:]))
            continue
        if s.startswith("# "):
            _flush()
            out.append(
                f'<h1 style="margin:0 0 14px;color:{_INK};font-family:{_FONT};font-size:24px;'
                f'line-height:1.25;letter-spacing:-0.02em">{_inline(s[2:])}</h1>'
            )
        elif s.startswith(("- ", "* ")):
            bullets.append(s[2:])
        else:
            _flush()
            out.append(f'<p style="{_BODY_STYLE}">{_inline(s)}</p>')
    _flush()
    return "".join(out)


def _split_sections(blocks: list[str]) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    title = ""
    lines: list[str] = []
    for line in "\n\n".join(block for block in blocks if block.strip()).splitlines():
        s = line.strip()
        if s.startswith("## "):
            if title or lines:
                sections.append((title, lines))
            title, lines = s[3:].strip(), []
        else:
            lines.append(s)
    if title or lines:
        sections.append((title, lines))
    return sections


def _section_heading(title: str, *, accent: str = _ACCENT) -> str:
    """`## ` heading — bold title over a short accent bar, the section's visual anchor."""
    return (
        f'<h2 style="margin:0;color:{_INK};font-family:{_FONT};font-size:21px;font-weight:800;'
        f'line-height:1.3;letter-spacing:-0.01em">{_inline(title)}</h2>'
        f'<div style="width:44px;height:3px;margin:10px 0 0;background:{accent};'
        'border-radius:2px;font-size:3px;line-height:3px">&nbsp;</div>'
    )


def _render_story(
    number: str, headline: str, lines: list[str], *, first: bool,
    accent: str = _ACCENT, rule: str = _RULE,
) -> str:
    body: list[str] = []
    bullets: list[str] = []

    def _flush_bullets() -> None:
        if bullets:
            body.append(_render_bullets(bullets))
            bullets.clear()

    for line in lines:
        if not line:
            continue
        if line.startswith("### "):
            _flush_bullets()
            body.append(_render_subheading(line[4:]))
            continue
        why = _WHY.match(line)
        if why:
            _flush_bullets()
            body.append(
                f'<div style="margin:12px 0;padding:10px 14px;background:#EEF4FC;'
                f'border-left:3px solid {_ACCENT};border-radius:0 8px 8px 0">'
                f'<p style="margin:0;color:#1D3B66;font-family:{_FONT};font-size:15px;'
                f'line-height:1.55"><strong style="color:#0F4C9A">{_html.escape(why.group(1))}:</strong> '
                f'{_inline(why.group(2))}</p></div>'
            )
        elif line.startswith(("- ", "* ")):
            bullets.append(line[2:])
        elif line.lower().startswith(("source:", "sources:")):
            _flush_bullets()
            body.append(
                f'<p style="margin:2px 0 0;color:{_MUTED};font-family:{_FONT};font-size:14px;'
                f'line-height:1.5">{_inline(line, link_style=_SOURCE_LINK_STYLE)}</p>'
            )
        else:
            _flush_bullets()
            body.append(f'<p style="{_BODY_STYLE}">{_inline(line)}</p>')
    _flush_bullets()
    edge = ("margin-top:14px" if first
            else f"margin-top:18px;padding-top:20px;border-top:1px solid {rule}")
    return (
        f'<div style="{edge}">'
        f'<h3 style="margin:0 0 8px;color:{_INK};font-family:{_FONT};font-size:18px;'
        'font-weight:700;line-height:1.4;letter-spacing:-0.01em">'
        f'<span style="color:{accent}">{_html.escape(number).zfill(2)}</span>&nbsp;&nbsp;'
        f'{_inline(headline)}</h3>{"".join(body)}</div>'
    )


def _render_story_section(
    title: str, lines: list[str], *, accent: str = _ACCENT, rule: str = _RULE
) -> str:
    intro: list[str] = []
    stories: list[tuple[str, str, list[str]]] = []
    current: Optional[tuple[str, str, list[str]]] = None
    for line in lines:
        match = _STORY.match(line)
        if match:
            if current is not None:
                stories.append(current)
            current = (match.group(1), match.group(2), [])
        elif current is None:
            intro.append(line)
        else:
            current[2].append(line)
    if current is not None:
        stories.append(current)
    if not stories:
        return (
            _section_heading(title, accent=accent)
            + f'<div style="margin-top:14px">{_render_generic(lines)}</div>'
        )
    parts = [_section_heading(title, accent=accent)]
    lead = _render_generic(intro)
    if lead:
        parts.append(f'<div style="margin-top:14px">{lead}</div>')
    parts.extend(
        _render_story(number, headline, body, first=(index == 0 and not lead),
                      accent=accent, rule=rule)
        for index, (number, headline, body) in enumerate(stories)
    )
    return "".join(parts)


def _render_actions(title: str, lines: list[str]) -> str:
    bullets = [line[2:] for line in lines if line.startswith(("- ", "* "))]
    extra = [line for line in lines if line and not line.startswith(("- ", "* "))]
    return (
        '<div style="padding:18px 18px 8px;background:#EDF6F0;border:1px solid #CDE4D7;'
        'border-radius:10px">'
        f'<h2 style="margin:0 0 12px;color:#14532D;font-family:{_FONT};font-size:19px;'
        f'font-weight:800;line-height:1.3;letter-spacing:-0.01em">{_inline(title)}</h2>'
        f'{_render_bullets(bullets, color="#1D4A38")}{_render_generic(extra)}</div>'
    )


def _render_sources(lines: list[str]) -> str:
    """The `## Sources` footer: one small muted line of provenance links, not a headed section."""
    text = " ".join(line for line in lines if line)
    muted_link = _SOURCE_LINK_STYLE.replace(_ACCENT, _MUTED).replace("font-weight:600", "font-weight:500")
    return (
        f'<p style="margin:0;color:{_MUTED};font-family:{_FONT};font-size:13px;line-height:1.6">'
        f'<strong>Sources</strong> · {_inline(text, link_style=muted_link)}</p>'
    )


def _preheader_text(blocks: list[str]) -> str:
    """First story headline, markdown stripped — the inbox preview line under the subject."""
    for block in blocks:
        for line in block.splitlines():
            match = _STORY.match(line.strip())
            if match:
                return _BOLD.sub(r"\1", _LINK.sub(r"\1", match.group(2)))
    return ""


def _section_cell(inner: str, *, padding: str = "24px 22px 10px", extra: str = "") -> str:
    return f'<tr><td style="padding:{padding}{extra}">{inner}</td></tr>'


def _masthead_parts(title: str, date: Optional[object]) -> tuple[str, str]:
    name = (title or "Daily Brief").strip()
    raw_date = date
    if " — " in name:
        candidate_name, candidate_date = name.rsplit(" — ", 1)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate_date.strip()):
            name, raw_date = candidate_name.strip(), raw_date or candidate_date.strip()
    raw_date = raw_date or datetime.now(timezone.utc)
    if isinstance(raw_date, datetime):
        display_date = raw_date.strftime("%A, %B %-d, %Y")
    else:
        value = str(raw_date).strip()
        try:
            display_date = datetime.fromisoformat(value).strftime("%A, %B %-d, %Y")
        except ValueError:
            display_date = value
    return name, display_date


def md_to_html(
    blocks: list[str], *, title: str = "Daily Brief", date: Optional[object] = None,
    preheader: Optional[str] = None,
) -> str:
    """Render markdown blocks as a self-contained, mobile-first email newsletter.

    Table skeleton (single 600px column), every style inline, system font stack, no scripts or
    remote assets — renders in Gmail iOS/Android and Apple Mail. Light palette declared via the
    ``color-scheme`` meta so client dark modes recolor gracefully instead of inverting badly.
    """
    name, display_date = _masthead_parts(title, date)
    rows: list[str] = []
    for section_title, lines in _split_sections(blocks):
        if section_title == "Worth acting on today":
            rows.append(_section_cell(_render_actions(section_title, lines),
                                      padding="24px 22px 14px"))
        elif section_title.lower() == "sources":
            rows.append(_section_cell(_render_sources(lines), padding="14px 22px 18px",
                                      extra=f";border-top:1px solid {_RULE}"))
        elif section_title.lower() == "saved by you":
            rows.append(_section_cell(
                _render_story_section(section_title, lines,
                                      accent=_SAVED_ACCENT, rule=_SAVED_RULE),
                padding="24px 22px 22px",
                extra=(f";background:{_SAVED_BG};border-top:1px solid {_SAVED_RULE};"
                       f"border-bottom:1px solid {_SAVED_RULE}"),
            ))
        elif section_title:
            rows.append(_section_cell(_render_story_section(section_title, lines)))
        else:
            rows.append(_section_cell(_render_generic(lines)))
    preheader = preheader or _preheader_text(blocks) or f"{name} · {display_date}"
    escaped_title = _html.escape(name, quote=True)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        '<meta name="supported-color-schemes" content="light dark">'
        f'<title>{escaped_title}</title></head>'
        f'<body style="margin:0;padding:0;background:{_PAGE_BG};color:{_INK};'
        f'font-family:{_FONT};-webkit-text-size-adjust:100%">'
        # Hidden preheader: inbox preview line after the subject; the zero-width filler keeps
        # the first body words from bleeding into it.
        f'<div style="display:none;font-size:1px;line-height:1px;max-height:0;max-width:0;'
        f'opacity:0;overflow:hidden;color:{_PAGE_BG};mso-hide:all">'
        f'{_html.escape(preheader, quote=False)}{"&nbsp;&zwnj;" * 48}</div>'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" '
        f'style="width:100%;border-collapse:collapse;background:{_PAGE_BG}"><tr>'
        '<td align="center" style="padding:16px 10px 36px">'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" '
        f'style="width:100%;max-width:600px;border-collapse:separate;border-spacing:0;'
        f'background:#FFFFFF;border:1px solid {_RULE};border-radius:12px">'
        f'<tr><td style="height:4px;background:{_ACCENT};border-radius:11px 11px 0 0;'
        'font-size:4px;line-height:4px">&nbsp;</td></tr>'
        f'<tr><td style="padding:24px 22px 18px;border-bottom:1px solid {_RULE}">'
        f'<p style="margin:0 0 10px;color:{_ACCENT};font-family:{_FONT};font-size:12px;'
        'font-weight:800;line-height:1.2;letter-spacing:0.14em;text-transform:uppercase">'
        'Wireline intelligence</p>'
        f'<h1 style="margin:0 0 6px;color:{_INK};font-family:{_FONT};font-size:28px;'
        f'font-weight:800;line-height:1.2;letter-spacing:-0.02em">{_html.escape(name)}</h1>'
        f'<p style="margin:0;color:{_MUTED};font-family:{_FONT};font-size:14px;line-height:1.5">'
        f'{_html.escape(display_date)}</p></td></tr>'
        f'{"".join(rows)}'
        f'<tr><td style="padding:18px 22px 22px;border-top:1px solid {_RULE};text-align:center">'
        f'<p style="margin:0;color:#68768A;font-family:{_FONT};font-size:12px;line-height:1.6">'
        'Prepared by Wireline · Personal intelligence, distilled.</p></td></tr>'
        '</table></td></tr></table></body></html>'
    )


class EmailNotSent(RuntimeError):
    """The transport failed before the provider could have accepted the email, so a retry cannot
    duplicate it. Any other exception from a send leaves delivery unknown."""


def send_email(
    subject: str, html_body: str, text_body: str, *, config: EmailConfig,
    _smtp=smtplib.SMTP, _urlopen=urllib.request.urlopen,
) -> bool:
    """Dispatch a send to the configured transport. Returns True on success; raises on transport
    failure — ``EmailNotSent`` when the email was certainly not accepted (callers wrap the call so a
    delivery failure only logs — the Discord copy already went out)."""
    if config.provider == "resend":
        return _send_resend(subject, html_body, text_body, config=config, _urlopen=_urlopen)
    return _send_smtp(subject, html_body, text_body, config=config, _smtp=_smtp)


def _send_resend(subject, html_body, text_body, *, config: EmailConfig, _urlopen) -> bool:
    """Send via the Resend HTTP API (send-only key; no mailbox access). Stdlib urllib, no deps."""
    payload = json.dumps({
        "from": f"{config.sender_name} <{config.from_addr}>",
        "to": [config.to_addr],
        "subject": subject,
        "html": html_body,
        "text": text_body,
    }).encode("utf-8")
    req = urllib.request.Request(
        _RESEND_ENDPOINT, data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {config.api_key}",
                 "User-Agent": _USER_AGENT},
    )
    try:
        with _urlopen(req, timeout=30) as resp:   # urlopen raises HTTPError on non-2xx
            getattr(resp, "read", lambda: b"")()
    except urllib.error.HTTPError as exc:
        # A 4xx is an explicit rejection; a 5xx (e.g. a gateway timeout) may follow acceptance.
        if 400 <= exc.code < 500:
            raise EmailNotSent(f"Resend rejected the email: HTTP {exc.code}") from exc
        raise
    except urllib.error.URLError as exc:
        # urlopen wraps only DNS/connect/TLS/request-write errors in URLError (response-read
        # failures surface unwrapped), so the provider never received a complete request.
        raise EmailNotSent(f"could not reach Resend: {exc.reason}") from exc
    return True


def _send_smtp(subject, html_body, text_body, *, config: EmailConfig, _smtp) -> bool:
    """Send one multipart (text/plain + text/html) email via SMTP+STARTTLS. ``_smtp`` injectable for tests."""
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = f"{config.sender_name} <{config.from_addr}>"
    msg["To"] = config.to_addr
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    try:
        server = _smtp(config.smtp_host, config.smtp_port, timeout=30)
    except OSError as exc:   # DNS/connect/greeting (SMTPException is an OSError): nothing offered
        raise EmailNotSent(f"could not reach the SMTP server: {type(exc).__name__}: {exc}") from exc
    try:
        try:
            server.starttls()
            server.login(config.smtp_user, config.smtp_password)
        except OSError as exc:   # TLS/auth failed before the message was offered
            raise EmailNotSent(f"SMTP session setup failed: {type(exc).__name__}: {exc}") from exc
        try:
            server.sendmail(config.from_addr, [config.to_addr], msg.as_string())
        except (smtplib.SMTPSenderRefused, smtplib.SMTPRecipientsRefused,
                smtplib.SMTPDataError) as exc:   # explicit refusal; a dropped DATA reply is not
            raise EmailNotSent(f"SMTP server refused the email: {exc}") from exc
    finally:
        try:
            server.quit()
        except Exception:  # noqa: BLE001 — best-effort teardown; the send already happened
            pass
    return True


def send_newsletter_email(
    blocks: list[str], *, subject: str, config: EmailConfig, title: Optional[str] = None,
    preheader: Optional[str] = None,
    _smtp=smtplib.SMTP, _urlopen=urllib.request.urlopen,
) -> bool:
    """Send the daily newsletter (its markdown blocks) as the full-read email.

    ``title`` is the masthead when the subject is a headline rather than the newsletter's name;
    ``preheader`` overrides the inbox preview line (default: the first story headline).
    """
    if not blocks:
        return False
    html_body = md_to_html(blocks, title=title or subject, preheader=preheader)
    return send_email(subject, html_body, "\n\n".join(blocks),
                      config=config, _smtp=_smtp, _urlopen=_urlopen)
