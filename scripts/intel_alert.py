#!/usr/bin/env python3
"""Post a systemd ``OnFailure=`` alert through the shared error-alert sink (``intel.alerts``).

Wired as `OnFailure=wireline-alert@%n.service` on the pipeline units so a crash or
non-zero exit (the failure mode the in-run lane health check can't see, because the run died) still
raises an error alert. Usage: ``intel_alert.py <failed-unit-name>``. Exit 1 when nothing was sent.

Self-loads `.env` with the stack's tolerant parser rather than systemd's `EnvironmentFile=`, so a
non-standard line in `.env` can never stop the alert from firing. Stdlib-only.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

STACK_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STACK_ROOT / "src"))
from intel.envfile import load_settings  # noqa: E402  (needs the wired path above)
from intel.alerts import alert_error, safe_text  # noqa: E402 — after sys.path setup


def _diagnostic_command(args: list[str]) -> str:
    return subprocess.run(
        args, capture_output=True, text=True, check=True, timeout=3,
    ).stdout


def _journal_details(messages: list[str]) -> list[str]:
    summary = ""
    failures = []
    for message in messages:
        try:
            payload = json.loads(message)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("errors"), list):
            failures.extend(error for error in payload["errors"] if isinstance(error, str) and error)
            continue
        for line in message.splitlines():
            if line.startswith("[triage] run "):
                counts = dict(re.findall(r"\b(items|automatic|automatic_failed)=(\d+)", line))
                if len(counts) == 3:
                    summary = (f"{counts['items']} processed; {counts['automatic']} filed; "
                               f"{counts['automatic_failed']} filing failed.")
                continue
            if re.search(r"\b(fail(?:ed|ure)?|error|exception|fatal)\b"
                         r"|\b\w*(?:Error|Exception):|permission denied|not found",
                         line, re.IGNORECASE):
                # Pretty-printed JSON errors may arrive as separate journal messages.
                try:
                    decoded = json.loads(line.strip().rstrip(","))
                    if isinstance(decoded, str):
                        line = decoded
                except ValueError:
                    pass
                failures.append(line)
    details = list(dict.fromkeys(" ".join(error.split()) for error in failures))[-2:]
    return ([summary] if summary else []) + details


def build_failure_message(unit: str) -> str:
    """Read only the failed invocation; diagnostic failures must not suppress the alert."""
    parts = [f"{unit} FAILED (systemd OnFailure)."]
    try:
        properties = dict(
            line.split("=", 1) for line in _diagnostic_command([
                "systemctl", "show", "--property=Result,ExecMainStatus,InvocationID", "--", unit,
            ]).splitlines() if "=" in line
        )
        status = "; ".join(
            f"{label}={properties[key]}" for key, label in
            (("Result", "result"), ("ExecMainStatus", "exit")) if properties.get(key)
        )
        if status:
            parts.append(status + ".")
        invocation = properties.get("InvocationID", "")
        if not re.fullmatch(r"[0-9a-fA-F]{32}", invocation):
            parts.append(f"Current invocation unavailable; check `systemctl status {unit}`.")
        else:
            journal = _diagnostic_command([
                "journalctl", f"_SYSTEMD_INVOCATION_ID={invocation}",
                "--output=json", "--all", "--no-pager", "--lines=50",
            ])
            messages = []
            for line in journal.splitlines():
                entry = json.loads(line)
                if (entry.get("SYSLOG_IDENTIFIER") != "systemd"
                        and isinstance(entry.get("MESSAGE"), str)):
                    messages.append(entry["MESSAGE"])
            details = _journal_details(messages)
            parts.extend(details or [
                f"No failure detail logged; check `journalctl _SYSTEMD_INVOCATION_ID={invocation} -n 50`."
            ])
    except Exception as exc:  # noqa: BLE001 — best-effort diagnostics, never block the generic alert
        parts.append(f"Diagnostics unavailable ({type(exc).__name__}); "
                     f"check `systemctl status {unit}`.")
    return safe_text("\n".join(parts))


def main() -> int:
    load_settings(STACK_ROOT)
    unit = sys.argv[1] if len(sys.argv) > 1 else "an wireline unit"
    msg = build_failure_message(unit)
    return 0 if alert_error(msg, log=lambda line: print(line, file=sys.stderr)) else 1


if __name__ == "__main__":
    sys.exit(main())
