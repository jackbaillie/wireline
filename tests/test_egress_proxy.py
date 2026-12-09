"""egress_proxy: private targets refused and recorded, public ones tunnelled to the vetted address.

A local echo/HTTP server on 127.0.0.2 stands in for a public host: tests resolve made-up names to
it and allow only that address, so 127.0.0.1 and every private range stay refused.

    PYTHONPATH=src python3 -m unittest tests.test_egress_proxy
"""

import socket
import threading
import unittest

from intel.egress_proxy import EgressProxy, ProxyRecord

STAND_IN = "127.0.0.2"


def allow_stand_in(address) -> bool:
    return str(address) == STAND_IN


class _Upstream:
    """Accepts connections on STAND_IN; replies to each with an HTTP response echoing the head."""

    def __init__(self) -> None:
        self.sock = socket.create_server((STAND_IN, 0))
        self.port = self.sock.getsockname()[1]
        self.heads: list[bytes] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                self.heads.append(data)
                body = b"echo:" + data.split(b"\r\n", 1)[0]
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))

    def close(self) -> None:
        self.sock.close()


def _exchange(proxy: EgressProxy, request: bytes) -> bytes:
    host, port = proxy.url.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=5) as conn:
        conn.sendall(request)
        data = b""
        try:
            while chunk := conn.recv(4096):
                data += chunk
        except ConnectionResetError:  # refused with request bytes still unread
            pass
        return data


class EgressProxyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.upstream = _Upstream()
        self.addCleanup(self.upstream.close)
        self.lookups: list[str] = []

    def resolver(self, mapping: dict[str, list[str]]):
        def resolve(host: str, port: int) -> list[str]:
            self.lookups.append(host)
            return mapping[host]
        return resolve

    def test_connect_to_name_resolving_to_loopback_is_refused_and_recorded(self) -> None:
        with EgressProxy(resolver=self.resolver({"svc.attacker.test": ["127.0.0.1"]})) as proxy:
            reply = _exchange(proxy, b"CONNECT svc.attacker.test:9200 HTTP/1.1\r\n\r\n")
        self.assertTrue(reply.startswith(b"HTTP/1.1 403"))
        self.assertEqual(proxy.records, [ProxyRecord(
            "CONNECT", "svc.attacker.test", 9200, "svc.attacker.test:9200", False,
            "svc.attacker.test resolves to a non-public address (127.0.0.1)")])
        self.assertEqual(self.upstream.heads, [])

    def test_absolute_get_to_private_literal_is_refused(self) -> None:
        with EgressProxy() as proxy:  # the real resolver: an IP literal never touches DNS
            reply = _exchange(proxy, b"GET http://10.0.0.5/ HTTP/1.1\r\nHost: 10.0.0.5\r\n\r\n")
        self.assertTrue(reply.startswith(b"HTTP/1.1 403"))
        [record] = proxy.records
        self.assertEqual((record.method, record.host, record.port, record.allowed),
                         ("GET", "10.0.0.5", 80, False))

    def test_legacy_ipv4_literal_is_resolved_and_refused(self) -> None:
        with EgressProxy() as proxy:
            reply = _exchange(proxy, b"CONNECT 127.1:443 HTTP/1.1\r\n\r\n")
        self.assertTrue(reply.startswith(b"HTTP/1.1 403"))
        self.assertIn("127.0.0.1", proxy.records[0].reason)

    def test_mapped_ipv6_loopback_is_refused(self) -> None:
        with EgressProxy(resolver=self.resolver({
            "mapped.test": ["::ffff:127.0.0.1"], "::ffff:127.0.0.1": ["::ffff:127.0.0.1"]})) as proxy:
            reply = _exchange(proxy, b"CONNECT mapped.test:443 HTTP/1.1\r\n\r\n")
            literal = _exchange(proxy, b"CONNECT [::ffff:127.0.0.1]:443 HTTP/1.1\r\n\r\n")
        self.assertTrue(reply.startswith(b"HTTP/1.1 403"))
        self.assertTrue(literal.startswith(b"HTTP/1.1 403"))
        self.assertEqual([r.allowed for r in proxy.records], [False, False])

    def test_one_private_address_among_public_ones_refuses(self) -> None:
        resolver = self.resolver({"mixed.test": [STAND_IN, "10.0.0.5"]})
        with EgressProxy(resolver=resolver, allow=allow_stand_in) as proxy:
            reply = _exchange(proxy, b"CONNECT mixed.test:443 HTTP/1.1\r\n\r\n")
        self.assertTrue(reply.startswith(b"HTTP/1.1 403"))
        self.assertEqual(self.upstream.heads, [])

    def test_connect_tunnels_bytes_to_the_vetted_address(self) -> None:
        # "public.test" exists only in the fake resolver: a second, real lookup would fail.
        resolver = self.resolver({"public.test": [STAND_IN]})
        port = self.upstream.port
        with EgressProxy(resolver=resolver, allow=allow_stand_in) as proxy:
            host, proxy_port = proxy.url.removeprefix("http://").split(":")
            with socket.create_connection((host, int(proxy_port)), timeout=5) as conn:
                conn.sendall(b"CONNECT public.test:%d HTTP/1.1\r\n\r\n" % port)
                established = b""
                while b"\r\n\r\n" not in established:
                    established += conn.recv(4096)
                conn.sendall(b"PING /tunnel HTTP/1.1\r\n\r\n")
                tunnelled = b""
                while chunk := conn.recv(4096):
                    tunnelled += chunk
        self.assertTrue(established.startswith(b"HTTP/1.1 200"))
        self.assertTrue(tunnelled.endswith(b"echo:PING /tunnel HTTP/1.1"))
        self.assertEqual(self.lookups, ["public.test"])
        self.assertEqual(proxy.records, [ProxyRecord(
            "CONNECT", "public.test", port, f"public.test:{port}", True)])

    def test_absolute_get_is_forwarded_in_origin_form(self) -> None:
        resolver = self.resolver({"public.test": [STAND_IN]})
        port = self.upstream.port
        url = f"http://public.test:{port}/page?q=1"
        with EgressProxy(resolver=resolver, allow=allow_stand_in) as proxy:
            reply = _exchange(proxy, (
                f"GET {url} HTTP/1.1\r\nHost: public.test:{port}\r\n"
                "Proxy-Authorization: Basic eDp5\r\nProxy-Connection: keep-alive\r\n\r\n"
            ).encode())
        self.assertTrue(reply.endswith(b"echo:GET /page?q=1 HTTP/1.1"))
        [head] = self.upstream.heads
        self.assertNotIn(b"Proxy-", head)
        self.assertIn(b"Connection: close", head)
        self.assertEqual(self.lookups, ["public.test"])
        self.assertEqual(proxy.records, [ProxyRecord("GET", "public.test", port, url, True)])

    def test_non_http_and_malformed_requests_are_refused_and_recorded_in_order(self) -> None:
        resolver = self.resolver({"public.test": [STAND_IN], "local.test": ["127.0.0.1"]})
        port = self.upstream.port
        with EgressProxy(resolver=resolver, allow=allow_stand_in) as proxy:
            _exchange(proxy, b"GET ftp://public.test/x HTTP/1.1\r\n\r\n")
            _exchange(proxy, b"GET /relative HTTP/1.1\r\n\r\n")
            _exchange(proxy, b"CONNECT public.test HTTP/1.1\r\n\r\n")
            _exchange(proxy, b"garbage\r\n\r\n")
            _exchange(proxy, b"CONNECT local.test:443 HTTP/1.1\r\n\r\n")
            _exchange(proxy, f"GET http://public.test:{port}/ HTTP/1.1\r\n\r\n".encode())
        self.assertEqual(
            [(r.method, r.host, r.allowed) for r in proxy.records],
            [("GET", "", False), ("GET", "", False), ("CONNECT", "", False),
             ("", "", False), ("CONNECT", "local.test", False), ("GET", "public.test", True)],
        )
        self.assertTrue(all(r.reason for r in proxy.records if not r.allowed))
        self.assertEqual(len(self.upstream.heads), 1)

    def test_oversized_head_is_refused(self) -> None:
        with EgressProxy(resolver=self.resolver({})) as proxy:
            reply = _exchange(proxy, b"GET http://x.test/ HTTP/1.1\r\nX: " + b"a" * 70000 + b"\r\n\r\n")
        self.assertIn(reply[:12], (b"", b"HTTP/1.1 431"))
        self.assertEqual([r.reason for r in proxy.records], ["request head too large"])
        self.assertEqual(self.lookups, [])

    def test_exit_closes_listener_and_open_tunnels(self) -> None:
        resolver = self.resolver({"public.test": [STAND_IN]})
        proxy = EgressProxy(resolver=resolver, allow=allow_stand_in)
        with proxy:
            host, proxy_port = proxy.url.removeprefix("http://").split(":")
            conn = socket.create_connection((host, int(proxy_port)), timeout=5)
            self.addCleanup(conn.close)
            conn.sendall(b"CONNECT public.test:%d HTTP/1.1\r\n\r\n" % self.upstream.port)
            self.assertTrue(conn.recv(4096).startswith(b"HTTP/1.1 200"))
        self.assertEqual(conn.recv(4096), b"")
        with self.assertRaises(OSError):
            socket.create_connection((host, int(proxy_port)), timeout=1).close()

    def test_child_env_points_every_proxy_variable_at_the_proxy(self) -> None:
        with EgressProxy() as proxy:
            env = proxy.child_env()
        for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy",
                     "all_proxy", "PI_PROXY"):
            self.assertEqual(env[name], proxy.url)
        self.assertEqual(env["NO_PROXY"], "")
        self.assertEqual(env["no_proxy"], "")
        self.assertTrue(proxy.url.startswith("http://127.0.0.1:"))


if __name__ == "__main__":
    unittest.main()
