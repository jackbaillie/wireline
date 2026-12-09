"""Tests for the twitterapi.io X-list transport and its adapter selection/paging hook."""

import io
import json
import os
import urllib.error
import urllib.parse
import unittest
from email.message import Message
from unittest import mock

from intel import x_gateway
from intel.adapters import x as xmod
from intel.adapters.x import XBookmarksAdapter, XFollowingAdapter, XListAdapter, map_tweet
from intel.enrich import x_enrich
from intel.store import ItemStore


def setUpModule():
    # The gateway paces real calls (free-tier QPS); unit tests must never sleep.
    global _pace_patch
    _pace_patch = mock.patch.object(x_gateway, "_min_interval", return_value=0.0)
    _pace_patch.start()


def tearDownModule():
    _pace_patch.stop()


QUOTED_TWEET = {
    "type": "tweet",
    "id": "800",
    "url": "https://x.com/quoted/status/800",
    "text": "Quoted context",
    "createdAt": "Mon Dec 09 06:00:00 +0000 2024",
    "likeCount": 7,
    "retweetCount": 1,
    "replyCount": 2,
    "viewCount": 90,
    "author": {
        "type": "user",
        "id": "22",
        "userName": "quoted",
        "name": "Quoted Author",
        "followers": 200,
        "following": 30,
        "statusesCount": 400,
    },
}

DOCUMENTED_TWEET = {
    "type": "tweet",
    "id": "900",
    "url": "https://x.com/example/status/900",
    "text": "The complete list-timeline text https://t.co/link",
    "source": "Twitter Web App",
    "retweetCount": 4,
    "replyCount": 3,
    "likeCount": 25,
    "quoteCount": 2,
    "viewCount": 1000,
    "bookmarkCount": 5,
    "createdAt": "Tue Dec 10 07:00:30 +0000 2024",
    "lang": "en",
    "isReply": True,
    "inReplyToId": "700",
    "conversationId": "700",
    "author": {
        "type": "user",
        "id": "11",
        "userName": "example",
        "name": "Example Author",
        "followers": 1234,
        "following": 45,
        "statusesCount": 678,
        "favouritesCount": 89,
        "mediaCount": 12,
    },
    "entities": {
        "urls": [
            {
                "display_url": "example.org/read",
                "expanded_url": "https://example.org/read",
                "indices": [37, 60],
                "url": "https://t.co/link",
            }
        ]
    },
    "quoted_tweet": QUOTED_TWEET,
}


def _provider_page(*tweets, cursor=None):
    return {
        "tweets": list(tweets),
        "has_next_page": cursor is not None,
        "next_cursor": cursor or "",
    }


def _v2_page(*tweets, cursor=None):
    payload = {
        "data": [dict(tweet) for tweet in tweets],
        "includes": {"users": [], "tweets": [], "media": []},
        "meta": {},
    }
    if cursor:
        payload["meta"]["next_token"] = cursor
    return payload


class _Response:
    def __init__(self, payload, status=200):
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._body


class MappingTests(unittest.TestCase):
    def test_documented_fixture_maps_to_v2_and_intel_item(self):
        payload = x_gateway.map_list_payload(_provider_page(DOCUMENTED_TWEET, cursor="NEXT"))
        tweet = payload["data"][0]
        users = {user["id"]: user for user in payload["includes"]["users"]}

        self.assertEqual(tweet["id"], "900")
        self.assertEqual(tweet["text"], DOCUMENTED_TWEET["text"])
        self.assertEqual(tweet["created_at"], "2024-12-10T07:00:30+00:00")
        self.assertEqual(tweet["author_id"], "11")
        self.assertEqual(
            tweet["public_metrics"],
            {
                "like_count": 25,
                "retweet_count": 4,
                "reply_count": 3,
                "quote_count": 2,
                "impression_count": 1000,
                "bookmark_count": 5,
            },
        )
        self.assertEqual(
            tweet["entities"]["urls"],
            [{
                "url": "https://t.co/link",
                "expanded_url": "https://example.org/read",
                "display_url": "example.org/read",
                "start": 37,
                "end": 60,
            }],
        )
        self.assertEqual(
            tweet["referenced_tweets"],
            [{"type": "replied_to", "id": "700"}, {"type": "quoted", "id": "800"}],
        )
        self.assertEqual(payload["includes"]["tweets"][0]["text"], "Quoted context")
        self.assertEqual(users["11"]["username"], "example")
        self.assertEqual(
            users["11"]["public_metrics"],
            {
                "followers_count": 1234,
                "following_count": 45,
                "tweet_count": 678,
                "like_count": 89,
                "media_count": 12,
            },
        )
        self.assertEqual(payload["includes"]["media"], [])
        self.assertEqual(payload["meta"]["next_token"], "NEXT")

        item = map_tweet(
            tweet,
            users,
            source="x-list:42",
            source_kind="x_list",
            route=["x_list"],
        )
        self.assertIsNotNone(item)
        assert item is not None
        self.assertIsNotNone(item.published_at)
        assert item.published_at is not None
        self.assertEqual(item.native_id, "900")
        self.assertEqual(item.text, DOCUMENTED_TWEET["text"])
        self.assertEqual(item.author, "@example")
        self.assertEqual(item.url, "https://x.com/example/status/900")
        self.assertEqual(item.published_at.isoformat(), "2024-12-10T07:00:30+00:00")
        self.assertEqual(item.enrichment["metrics"]["impression_count"], 1000)
        self.assertEqual(item.provenance["author_followers"], 1234)
        self.assertEqual(x_enrich.extract_expanded_urls(tweet), ["https://example.org/read"])

    def test_gateway_payload_runs_through_existing_enrichment(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        payload = x_gateway.map_list_payload(_provider_page(DOCUMENTED_TWEET))
        with mock.patch.dict(
            os.environ,
            {"TWITTERAPI_IO_KEY": "key", "X_LIST_PROVIDER": "twitterapi"},
            clear=True,
        ), mock.patch.object(x_gateway, "fetch_list_page", return_value=payload):
            new, updated = XListAdapter(
                store, list_id="42", do_enrich=True, do_scrape=False
            ).collect()

        self.assertEqual((new, updated), (1, 0))
        item = store.list_items(source="x-list:42")[0]
        self.assertEqual(item.provenance["fetch_method"], "twitterapi")
        self.assertEqual(item.canonical_url, "https://example.org/read")
        self.assertEqual(item.enrichment["expanded_urls"], ["https://example.org/read"])
        self.assertEqual(item.enrichment["thread"]["quoted_id"], "800")
        self.assertEqual(item.enrichment["thread"]["referenced"][0]["text"], "Quoted context")

    def test_missing_source_fields_are_omitted(self):
        self.assertEqual(x_gateway.map_tweet_to_v2({"id": "1"}), {"id": "1"})


class FetchPageTests(unittest.TestCase):
    def test_cursor_surfaces_and_round_trips_to_next_request(self):
        responses = [
            _provider_page(DOCUMENTED_TWEET, cursor="CURSOR 1"),
            _provider_page(QUOTED_TWEET),
        ]
        calls = []

        def opener(request, timeout):
            calls.append((request, timeout))
            return _Response(responses.pop(0))

        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": "secret"}, clear=True):
            first = x_gateway.fetch_list_page("1000000000000000001", _urlopen=opener)
            second = x_gateway.fetch_list_page(
                "1000000000000000001",
                cursor=first["meta"]["next_token"],
                _urlopen=opener,
            )

        first_query = urllib.parse.parse_qs(urllib.parse.urlsplit(calls[0][0].full_url).query)
        second_query = urllib.parse.parse_qs(urllib.parse.urlsplit(calls[1][0].full_url).query)
        first_url = urllib.parse.urlsplit(calls[0][0].full_url)
        self.assertEqual(
            (first_url.scheme, first_url.netloc, first_url.path),
            ("https", "api.twitterapi.io", "/twitter/list/tweets_timeline"),
        )
        self.assertEqual(calls[0][0].get_method(), "GET")
        self.assertEqual(first_query, {"listId": ["1000000000000000001"]})
        self.assertEqual(
            second_query,
            {"listId": ["1000000000000000001"], "cursor": ["CURSOR 1"]},
        )
        self.assertNotIn("pageSize", second_query)
        self.assertNotIn("max_results", second_query)
        self.assertEqual(dict(calls[0][0].header_items())["X-api-key"], "secret")
        self.assertEqual(calls[0][1], 60)
        self.assertEqual(first["meta"]["next_token"], "CURSOR 1")
        self.assertNotIn("next_token", second["meta"])

    def test_http_error_raises_with_provider_and_body(self):
        error = urllib.error.HTTPError(
            "https://api.twitterapi.io",
            401,
            "Unauthorized",
            Message(),
            io.BytesIO(b'{"error":401,"message":"bad key"}'),
        )
        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": "bad"}, clear=True):
            with self.assertRaises(RuntimeError) as raised:
                x_gateway.fetch_list_page("42", _urlopen=mock.Mock(side_effect=error))
        self.assertIn("twitterapi.io", str(raised.exception))
        self.assertIn("401", str(raised.exception))
        self.assertIn("bad key", str(raised.exception))

    def test_documented_error_body_raises(self):
        response = _Response({"error": 400, "message": "invalid list"})
        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": "key"}, clear=True):
            with self.assertRaises(RuntimeError) as raised:
                x_gateway.fetch_list_page("42", _urlopen=lambda *a, **k: response)
        self.assertIn("invalid list", str(raised.exception))

    def test_contradictory_pagination_metadata_raises(self):
        # Only a contradictory shape errors: another page claimed but no cursor to follow.
        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": "key"}, clear=True):
            with self.assertRaises(RuntimeError):
                x_gateway.fetch_list_page(
                    "42",
                    _urlopen=lambda *a, **k: _Response(
                        {"tweets": [], "has_next_page": True, "next_cursor": ""}
                    ),
                )

    def test_terminal_page_without_pagination_metadata_is_valid(self):
        # Thin/terminal pages can omit has_next_page/next_cursor entirely.
        terminal = [
            {"tweets": []},
            {"tweets": [], "next_cursor": ""},
            {"tweets": [], "has_next_page": False},
            {"tweets": [], "has_next_page": False, "next_cursor": None},
        ]
        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": "key"}, clear=True):
            for payload in terminal:
                with self.subTest(payload=payload):
                    out = x_gateway.fetch_list_page(
                        "42", _urlopen=lambda *a, _payload=payload, **k: _Response(_payload)
                    )
                    self.assertEqual(out["data"], [])
                    self.assertNotIn("next_token", out["meta"])

    def test_429_retries_once_then_succeeds(self):
        error = urllib.error.HTTPError(
            "https://api.twitterapi.io", 429, "Too Many Requests", Message(),
            io.BytesIO(b'{"error":"Too Many Requests"}'),
        )
        ok = _Response({"tweets": [], "has_next_page": False, "next_cursor": ""})
        opener = mock.Mock(side_effect=[error, ok])
        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": "key"}, clear=True):
            out = x_gateway.fetch_list_page("42", _urlopen=opener)
        self.assertEqual(out["data"], [])
        self.assertEqual(opener.call_count, 2)


class ProviderSelectionTests(unittest.TestCase):
    def setUp(self):
        self.store = ItemStore(":memory:")
        self.addCleanup(self.store.close)

    def _provider(self, env):
        with mock.patch.dict(os.environ, env, clear=True):
            return XListAdapter(self.store, list_id="42", do_enrich=False).provider

    def test_provider_selection_matrix(self):
        self.assertEqual(self._provider({}), "xurl")
        self.assertEqual(self._provider({"TWITTERAPI_IO_KEY": "key"}), "twitterapi")
        self.assertEqual(
            self._provider({"TWITTERAPI_IO_KEY": "key", "X_LIST_PROVIDER": "xurl"}),
            "xurl",
        )
        self.assertEqual(self._provider({"X_LIST_PROVIDER": "twitterapi"}), "twitterapi")

    def test_bookmarks_and_following_never_select_gateway(self):
        with mock.patch.dict(
            os.environ,
            {"TWITTERAPI_IO_KEY": "key", "X_LIST_PROVIDER": "twitterapi"},
            clear=True,
        ), mock.patch.object(xmod, "run_xurl") as runner:
            bookmarks = XBookmarksAdapter(self.store, user_id="1", do_enrich=False)
            following = XFollowingAdapter(self.store, user_id="1", do_enrich=False)
        self.assertIs(bookmarks._run, runner)
        self.assertIs(following._run, runner)

    def test_gateway_failure_never_falls_back_to_xurl(self):
        with mock.patch.dict(
            os.environ,
            {"TWITTERAPI_IO_KEY": "key", "X_LIST_PROVIDER": "twitterapi"},
            clear=True,
        ), mock.patch.object(x_gateway, "fetch_list_page", side_effect=RuntimeError("down")), \
             mock.patch.object(xmod, "run_xurl") as xurl:
            with self.assertRaises(RuntimeError) as raised:
                list(XListAdapter(self.store, list_id="42", do_enrich=False).fetch())
        self.assertIn("provider=twitterapi", str(raised.exception))
        xurl.assert_not_called()

    def test_explicit_gateway_without_key_raises_instead_of_falling_back(self):
        with mock.patch.dict(
            os.environ, {"X_LIST_PROVIDER": "twitterapi"}, clear=True
        ), mock.patch.object(xmod, "run_xurl") as xurl, \
             mock.patch.object(x_gateway.urllib.request, "urlopen") as urlopen:
            with self.assertRaises(RuntimeError) as raised:
                list(XListAdapter(self.store, list_id="42", do_enrich=False).fetch())
        self.assertIn("TWITTERAPI_IO_KEY", str(raised.exception))
        xurl.assert_not_called()
        urlopen.assert_not_called()


class AdaptivePagingTests(unittest.TestCase):
    def test_gateway_stops_on_first_page_overlapping_store(self):
        store = ItemStore(":memory:")
        self.addCleanup(store.close)
        old = {"id": "100", "text": "already stored"}
        fresh = {"id": "101", "text": "new"}

        with mock.patch.dict(os.environ, {"X_LIST_PROVIDER": "xurl", "X_LIST_PAGE": "1"}, clear=True), \
             mock.patch.object(xmod, "run_xurl", return_value=_v2_page(old)):
            XListAdapter(
                store, list_id="42", max_results=5, daily_cap=0, do_enrich=False
            ).collect()

        pages = [
            _v2_page(fresh, cursor="C1+opaque=="),
            _v2_page(old, cursor="C2"),
            _v2_page(),
        ]
        with mock.patch.dict(
            os.environ,
            {
                "TWITTERAPI_IO_KEY": "key",
                "X_LIST_PROVIDER": "twitterapi",
                "X_LIST_PAGE": "1",
            },
            clear=True,
        ), mock.patch.object(x_gateway, "fetch_list_page", side_effect=pages) as fetch:
            new, updated = XListAdapter(
                store, list_id="42", max_results=5, daily_cap=0, do_enrich=False
            ).collect()

        self.assertEqual((new, updated), (1, 1))
        self.assertEqual(fetch.call_count, 2)
        self.assertEqual(fetch.call_args_list[0], mock.call("42", cursor=None, timeout=60))
        self.assertEqual(
            fetch.call_args_list[1],
            mock.call("42", cursor="C1+opaque==", timeout=60),
        )


class FetchThreadContextTests(unittest.TestCase):
    def _run(self, responses, **kwargs):
        calls = []

        def opener(request, timeout):
            calls.append(request.full_url)
            return _Response(responses.pop(0))

        with mock.patch.dict(os.environ, {"TWITTERAPI_IO_KEY": "secret"}, clear=True):
            tweets = x_gateway.fetch_thread_context("900", _urlopen=opener, **kwargs)
        return tweets, calls

    def test_pages_until_false_has_next_page_and_maps_v2(self):
        tweets, calls = self._run([
            {**_provider_page(DOCUMENTED_TWEET, cursor="C1"), "status": "success"},
            {**_provider_page(QUOTED_TWEET), "status": "success"},
        ])
        self.assertEqual([t["id"] for t in tweets], ["900", "800"])
        self.assertEqual(tweets[0]["author_id"], "11")
        self.assertEqual(tweets[0]["referenced_tweets"][0], {"type": "replied_to", "id": "700"})
        self.assertEqual(len(calls), 2)
        self.assertIn("tweetId=900", calls[0])
        self.assertIn("cursor=C1", calls[1])

    def test_stops_on_empty_page_despite_true_has_next_page(self):
        _, calls = self._run([
            _provider_page(DOCUMENTED_TWEET, cursor="C1"),
            _provider_page(cursor="C2"),
            _provider_page(QUOTED_TWEET),
        ])
        self.assertEqual(len(calls), 2)

    def test_max_pages_caps_requests(self):
        _, calls = self._run([_provider_page(DOCUMENTED_TWEET, cursor="C1")], max_pages=1)
        self.assertEqual(len(calls), 1)

    def test_api_error_raises(self):
        with self.assertRaises(RuntimeError):
            self._run([{"status": "error", "msg": "bad tweet id"}])


if __name__ == "__main__":
    unittest.main()
