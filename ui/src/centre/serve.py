"""Production entrypoint: waitress bound to loopback (plus one optional address), poller started.

    uv run python -m centre.serve

Always listens on 127.0.0.1. ``CENTRE_BIND_EXTRA`` adds one more specific address, for example
the host's address on a private network. The UI has no authentication, so a wildcard address
(every interface) is refused.
"""
from __future__ import annotations

import ipaddress
import logging
import socket

from waitress import serve

from . import create_app
from .config import Config
from .db import CentreDB
from .ops.poller import OpsPoller

log = logging.getLogger("centre.serve")


def listen_addresses(config: Config) -> str:
    """Waitress ``listen`` value: loopback, then the optional extra bind address."""
    listen = [f"127.0.0.1:{config.port}"]
    if config.bind_extra:
        listen.append(f"{config.bind_extra}:{config.port}")
    return " ".join(listen)


def _is_wildcard(address: str) -> bool:
    """Whether listening on ``address`` would listen on every interface. Whitespace counts:
    waitress splits ``listen`` on it, so a second address could hide behind the first."""
    host = address.strip("[]")
    if host in ("", "*") or any(char.isspace() for char in address):
        return True
    try:
        resolved = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return False  # unresolvable: waitress reports it when it binds
    return any(ipaddress.ip_address(str(info[4][0]).split("%", 1)[0]).is_unspecified
               for info in resolved)


def exposure_error(config: Config) -> str:
    """Why this config must not be served, or "" when it may."""
    if config.bind_extra and _is_wildcard(config.bind_extra):
        return (f"CENTRE_BIND_EXTRA={config.bind_extra!r} must be one specific address: the UI has "
                "no authentication, so it never listens on every interface.")
    return ""


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    config = Config.from_env()
    error = exposure_error(config)
    if error:
        raise SystemExit(f"centre.serve: {error}")
    if config.bind_extra:
        log.warning("the UI has no authentication: anyone who can reach %s:%s can use it",
                    config.bind_extra, config.port)

    db = CentreDB(config.centre_db)
    poller = OpsPoller(config, db)
    app = create_app(config, db=db)
    app.config["OPS_REFRESH"] = poller.collect_once
    poller.start()

    listen = listen_addresses(config)
    log.info("serving on %s", listen)
    serve(app, listen=listen, threads=8)


if __name__ == "__main__":
    main()
