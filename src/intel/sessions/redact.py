"""Basic-hygiene secret redaction for captured text.

Redaction is not a security boundary. It is a plain regex pass that keeps obvious secrets (API
keys, bearer tokens, JWTs, `.env`-style KEY=VALUE lines, PEM private keys, webhook URLs) out of
alert messages, the digest and the database. Anything that does not match a pattern below passes
through unchanged; there is no quarantine, entropy scoring or allowlist.

``redact()`` is pure and deterministic: same input -> same output, and idempotent (redacting an
already-redacted string is a no-op) because the ``[REDACTED:<category>]`` placeholder text never
itself matches any pattern below.
"""

from __future__ import annotations

import re
from collections.abc import Callable

#: Whole PEM private-key block (most specific / longest match — applied first).
_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)

#: Three dot-separated base64url segments, header always starts with the `eyJ` of `{"`.
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")

#: Provider-specific key prefixes, most specific first so the generic `sk-...` rule (which is
#: applied last among these) never gets a chance to partially swallow a more specific prefix.
_OPENROUTER_KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9]{32,}")
_ANTHROPIC_KEY_RE = re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")
_RESEND_KEY_RE = re.compile(r"re_[A-Za-z0-9_]{20,}")
_GENERIC_SK_KEY_RE = re.compile(r"sk-[A-Za-z0-9]{20,}")

#: `Authorization: Bearer <token>` header lines.
_BEARER_RE = re.compile(r"Authorization:\s*Bearer\s+\S+")

#: `.env`-style `NAME=value` whose NAME looks secret-shaped; keeps the name, hides the value.
#: Matches at line start, mid-line (quoted/pasted into prose), and `export NAME=...` shell form.
_ENV_SECRET_RE = re.compile(
    r"(?:^|(?<=[\s\"'`]))(?:export\s+)?([A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|WEBHOOK_URL))\s*=\s*(\S+)",
    re.MULTILINE,
)

#: Discord incoming-webhook URLs.
_DISCORD_WEBHOOK_RE = re.compile(r"https://discord(?:app)?\.com/api/webhooks/\S+")

#: Telegram bot tokens (`<bot id>:<secret>`), bare or inside a Bot API URL (`/bot<token>/`).
_TELEGRAM_TOKEN_RE = re.compile(r"\d{5,}:[A-Za-z0-9_-]{30,}")

#: (category, compiled_regex) pairs, most specific/longest first — see module docstring. Multiple
#: entries may share a category (the four `api_key` prefixes); ``redact()`` applies them in order
#: so an earlier, more specific match is consumed before a later, more generic pattern runs.
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", _PRIVATE_KEY_RE),
    ("jwt", _JWT_RE),
    ("api_key", _OPENROUTER_KEY_RE),
    ("api_key", _ANTHROPIC_KEY_RE),
    ("api_key", _RESEND_KEY_RE),
    ("api_key", _GENERIC_SK_KEY_RE),
    ("bearer", _BEARER_RE),
    ("env_secret", _ENV_SECRET_RE),
    ("webhook", _DISCORD_WEBHOOK_RE),
    ("telegram_token", _TELEGRAM_TOKEN_RE),
)


def _env_secret_repl(match: re.Match[str]) -> str:
    return f"{match.group(1)}=[REDACTED:env_secret]"


def _bearer_repl(_match: re.Match[str]) -> str:
    return "Authorization: [REDACTED:bearer]"


#: Per-category replacement override; categories absent here fall back to the generic
#: `[REDACTED:<category>]` whole-match replacement in ``redact()``.
_REPLACERS: dict[str, Callable[[re.Match[str]], str]] = {
    "env_secret": _env_secret_repl,
    "bearer": _bearer_repl,
}


def redact(text: str) -> str:
    """Replace obvious secrets in ``text`` with ``[REDACTED:<category>]`` placeholders.

    One placeholder per match (never a hidden count or the original value). Applies patterns in
    ``PATTERNS`` order — most specific first — so a token matched by a specific rule (e.g. an
    OpenRouter key) is consumed before any later, more generic rule sees it. Idempotent: calling
    ``redact`` again on already-redacted text is a no-op.
    """
    for category, pattern in PATTERNS:
        replace = _REPLACERS.get(category)
        if replace is not None:
            text = pattern.sub(replace, text)
        else:
            text = pattern.sub(f"[REDACTED:{category}]", text)
    return text
