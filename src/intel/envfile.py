"""The one settings loader for the whole stack.

Two files configure a checkout, both in ``KEY=value`` form:

* ``configs/settings.env`` (``SETTINGS_FILE``): non-secret settings. ``wireline.py setup`` writes it.
* ``.env`` (``SECRETS_FILE``): your keys and tokens. You write it; Wireline only reads it, and only
  here, when a pipeline entry point loads its settings.

Precedence, highest first: the process environment (an explicit ``FOO=1 python3 ...`` always wins,
an empty value included), then ``configs/settings.env``, then ``.env``. Within one file the last
line for a key wins. Whole-line ``#`` comments and blank lines are skipped.

Why parsing lives here once, with tests: a loader that takes the whole right-hand side verbatim
turns a trailing `# note` into part of the value. `LLM_MODEL=vendor/model-1  # cheaper` would then
name a model that does not exist, and every model call would fail. A comment must never be able to
change a value.

Rules for the value:
  * wrapped in a matching pair of single or double quotes -> taken verbatim, `#` included;
  * otherwise a whitespace-preceded `#` starts a trailing comment and is cut — and the whitespace
    may be the space right after the `=`, so `FOO=  # note` is an EMPTY value, not a `#` string;
  * a `#` with no whitespace before it is DATA (`COLOR=#ff0000`, `URL=https://x/#frag`).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Mapping, Optional

SETTINGS_FILE = "configs/settings.env"
SECRETS_FILE = ".env"

# A comment must be separated from the value; `#` glued to the value is data, not a comment.
_INLINE_COMMENT = re.compile(r"\s#")

_QUOTES = ("'", '"')


def parse_env_value(raw: str) -> str:
    """Resolve one right-hand side to its intended value (see the module docstring for rules)."""
    quoted = raw.strip()
    if len(quoted) >= 2 and quoted[0] == quoted[-1] and quoted[0] in _QUOTES:
        return quoted[1:-1]
    # Search the UNSTRIPPED text: the whitespace that marks a comment may be the space right after
    # the `=`. That is what separates `FOO=  # note` (empty, commented) from `COLOR=#ff0000` (data).
    match = _INLINE_COMMENT.search(raw)
    if match:
        raw = raw[: match.start()]
    return raw.strip()


def read_env_file(path: Path) -> dict[str, str]:
    """Key -> value for one ``KEY=value`` file (last line wins); ``{}`` when it is missing."""
    path = Path(path)
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = parse_env_value(val)
    return values


def _file_settings(root: Path) -> dict[str, str]:
    root = Path(root)
    return {**read_env_file(root / SECRETS_FILE), **read_env_file(root / SETTINGS_FILE)}


def resolve(root: Path, environ: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """The settings a pipeline process under ``root`` sees: ``.env``, overridden by
    ``configs/settings.env``, overridden by ``environ`` (default: the process environment)."""
    return {**_file_settings(root), **(os.environ if environ is None else environ)}


def load_settings(root: Path) -> None:
    """Fill ``os.environ`` from ``root``'s settings files; variables already set are kept."""
    for key, value in _file_settings(root).items():
        os.environ.setdefault(key, value)
