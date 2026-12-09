"""Best-effort operator alerts to the Telegram Errors topic or Discord, shared by every runner.

Model-provider failures — out-of-credits, a rejected key or a rate limit on the scoring role
(scorer + condense) and ``llm_backend`` usage/auth errors on the analysis role (selection + source
briefs) — surface here so a silent scoring/brief outage can't hide, the same reflex as the
lane-health checks (``scripts/collect.py``) and the systemd ``OnFailure=`` handler
(``scripts/intel_alert.py``), which send through this same sink. Alert-only: we NEVER auto-pause
(operator's call). Keep this dependency-light so an alert can always fire.

The destination is the Errors forum topic or, without a forum group, the push chat
(``telegram_delivery.send_topic``). With a forum group but no Errors topic the alert is not sent
(no fallback to another topic or to Discord), so a misconfiguration fails visibly instead of
misdelivering. Only when Telegram is off does the alert go to the Discord alert webhook
(``delivery.alert_webhook``).
"""
from __future__ import annotations

import html
import re
import urllib.error
from typing import Callable, Optional

from . import delivery, telegram_delivery
from .sessions.redact import redact

TOPIC = "errors"
# Bound raw detail before HTML expansion so one failure stays within Telegram's message limit.
MAX_CHARS = 600
# Exception URLs can carry credentials even when already truncated by a producer. Operational
# notices need the failure, not a clickable request URL; omit URLs before redaction/truncation.
_URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)


def safe_text(message: str) -> str:
    """``message`` with obvious secrets (webhook/Bot API URLs, keys, query tokens) redacted, bounded."""
    text = redact(_URL.sub("[REDACTED:url]", message.strip()))
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS - 1].rstrip() + "…"


def render_html(message: str) -> str:
    """Escape redacted, bounded plain alert text; source details never become HTML or links."""
    return html.escape(safe_text(message), quote=False)


def _failure(exc: Exception) -> str:
    """A loggable failure reason that can't leak the Bot API URL (it embeds the token)."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    return type(exc).__name__


def alert_error(message: str, *, log: Callable[[str], object] = print) -> bool:
    """Send ``message`` to the Telegram Errors topic (or the push chat without a forum group), or
    to the Discord alert webhook when Telegram is off. Best-effort: never raises. Returns True if
    sent.

    No destination or a failed send is logged (class/status only) and returns False — an alert
    must never sink the run it's warning about. Callers that must surface delivery failure
    (``intel_alert.py``) check the return value.
    """
    target = "Errors topic"
    try:
        config = telegram_delivery.TelegramConfig.from_env()
        if config is not None:
            if telegram_delivery.send_topic(TOPIC, render_html(message), config=config):
                return True
            reason = "Telegram sent nothing"
        elif webhook := delivery.alert_webhook():
            target = "Discord alert"
            delivery.post_alert(webhook, "error", safe_text(message))
            return True
        else:
            reason = "no alert destination (Telegram off and DIGEST_WEBHOOK_URL unset)"
    except Exception as exc:  # noqa: BLE001 — an alert failing must not crash the run
        reason = f"{target} send failed: {_failure(exc)}"
    log(f"[alert] {reason}")
    return False


def provider_alert_message(pass_obj, *, provider: str) -> Optional[str]:
    """Return an alert message if a scoring/condense pass hit a provider OUTAGE, else None.

    ``pass_obj`` is a ProfileScorer/Condenser after its ``*_store`` run — it carries
    ``last_provider_error`` / ``last_failures`` / ``last_attempted``. Fires on a TERMINAL error (out of
    credits / bad key) or batch-wide failures (a hard rate-limit throttling the whole run); a single
    flaky item returns None. Pure decision logic so it's unit-testable without the runner.
    """
    err = getattr(pass_obj, "last_provider_error", None)
    failed = getattr(pass_obj, "last_failures", 0) or 0
    attempted = getattr(pass_obj, "last_attempted", 0) or 0
    if err is None and not failed:
        return None
    terminal = bool(err is not None and getattr(err, "terminal", False))
    batch_wide = attempted > 0 and failed >= max(3, attempted // 2)
    if not (terminal or batch_wide):
        return None
    detail = str(err) if err is not None else f"{failed}/{attempted} items failed"
    return (f"🚨 **{provider} provider failure**: {detail}. "
            f"Items may be un-scored/un-condensed this run — check `journalctl`. "
            f"(alert-only; nothing was paused)")


def brief_alert_message(res: dict) -> Optional[str]:
    """Return an alert message if the model brief pass couldn't complete, else None.

    ``res`` is ``inbox_analysis.analyse_store``'s return. Fires on a provider AUTH or credit
    failure (terminal — every ``llm_backend`` call is down until the operator fixes the key or
    login), a usage/rate-limit, or an outright wipe (every brief failed).
    """
    err = (res.get("last_error") or "").strip()
    if not err:
        return None
    all_failed = res.get("analysed", 0) == 0 and res.get("failed", 0) > 0
    # Tokens must be phrases a quota error actually contains — bare "rate"/"limit" would match
    # innocent words inside an embedded prompt ("funding-rate") and misfire as usage.
    lowered = err.lower()
    usage = any(t in lowered for t in ("usage", "rate limit", "rate-limit", "quota",
                                       "too many requests"))
    # A missing or expired key/login, or exhausted credit, is TERMINAL and silent: it fails every
    # model call with no self-heal, so it alerts even on a partial run and says what to do
    # (e.g. "HTTP 401: Encountered invalidated oauth token for user").
    auth = any(
        t in lowered
        for t in ("http 401", "http 402", "http 403", "invalidated oauth", "invalidated. please",
                  "authentication token", "unauthorized", "sign in again", "oauth token",
                  "no api key found", "out of credits")
    )
    if not (auth or usage or all_failed):
        return None
    if auth:
        return (f"🚨 **model backend auth outage (terminal)**: `{err[:200]}`. Every model "
                f"call (selection, briefs, triage, newsletter) is down until the API key or "
                f"credit is fixed, or the CLI behind `LLM_BACKEND` does a re-login; then re-run "
                f"`wireline-inbox-analyze`. (alert-only; nothing paused)")
    kind = "usage/rate-limit" if usage else "all briefs failed"
    return (f"🚨 **model backend {kind}**: `{err[:200]}`. Inbox analysis may be missing this "
            f"run — check `journalctl -u wireline-inbox-analyze`. (alert-only; nothing paused)")
