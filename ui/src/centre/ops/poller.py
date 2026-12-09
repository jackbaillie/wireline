"""Background snapshot poller — one daemon thread owned by serve.py (never by tests/CLI).

Each cycle collects the ops snapshot + intel vitals and writes them to the centre DB; request
handlers only ever read the latest row, so a slow `systemctl` can never slow a page. Crash-proof
by construction: a cycle that raises logs and waits for the next tick.
"""
from __future__ import annotations

import logging
import threading

from ..config import Config
from ..db import CentreDB
from ..vitals import collect_vitals
from .collect import collect_snapshot

log = logging.getLogger("centre.poller")


class OpsPoller:
    def __init__(self, config: Config, db: CentreDB) -> None:
        self._config = config
        self._db = db
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="ops-poller", daemon=True)

    def collect_once(self) -> None:
        """One synchronous cycle (also used by the Refresh button)."""
        snapshot = collect_snapshot(
            ops_units=self._config.ops_units,
            extra_units=self._config.extra_units,
            journal_lines=self._config.journal_lines,
        )
        snapshot["vitals"] = collect_vitals(self._config.intel_db)
        self._db.save_snapshot("ops", snapshot)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.collect_once()
            except Exception:  # noqa: BLE001 — the poller must outlive any single bad cycle
                log.exception("ops snapshot cycle failed")
            self._stop.wait(self._config.poll_interval)
