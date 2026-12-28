from __future__ import annotations

import httpx
import pytest

from src.scraper import ZendeskScraper, extract_slug


def test_extract_slug_normalizes_urls() -> None:
    assert (
        extract_slug(
            "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube/?ref=1#top",
            360051014713,
        )
        == "360051014713-how-to-use-youtube"
    )
    assert extract_slug("", 42) == "42"


def test_scraper_pagination_filtering_dedup_and_taxonomy() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "categories.json" in url:
            return httpx.Response(200, json={"categories": [{"id": 10, "name": "Apps"}], "next_page": None})
        if "sections.json" in url:
            return httpx.Response(
                200, json={"sections": [{"id": 20, "name": "Video", "category_id": 10}], "next_page": None}
            )
        if "page=2" in url:
            return httpx.Response(
                200,
                json={
                    "articles": [
                        {"id": 1, "title": "A1 dup", "html_url": "https://x/articles/1-a1", "body": "<p>x</p>", "draft": False, "section_id": 20},
                        {"id": 3, "title": "A3", "html_url": "https://x/articles/3-a3", "body": "<p>valid 3</p>", "draft": False, "section_id": 20},
                    ],
                    "next_page": None,
                },
            )
        return httpx.Response(
            200,
            json={
                "articles": [
                    {"id": 1, "title": "A1", "html_url": "https://x/articles/1-a1", "body": "<p>valid 1</p>", "draft": False, "section_id": 20},
                    {"id": 2, "title": "Draft", "html_url": "https://x/articles/2-draft", "body": "<p>draft</p>", "draft": True, "section_id": 20},
                    {"id": 9, "title": "Empty", "html_url": "https://x/articles/9-empty", "body": "   ", "draft": False, "section_id": 20},
                ],
                "next_page": "https://mock.local/articles.json?page=2",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with ZendeskScraper("https://mock.local", client=client) as scraper:
        articles = scraper.fetch_articles()

    assert [a.id for a in articles] == [1, 3]
    assert articles[0].category == "Apps"
    assert articles[0].section == "Video"


def test_scraper_retries_429_and_503_and_fails_fast_on_404(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.scraper.time.sleep", lambda _: None)
    attempts = {"429": 0, "503": 0, "404": 0, "always429": 0, "page2": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "404-endpoint" in url:
            attempts["404"] += 1
            return httpx.Response(404, json={"error": "not found"})
        if "always-429" in url:
            attempts["always429"] += 1
            return httpx.Response(429, headers={"Retry-After": "0"})
        if "categories.json" in url:
            attempts["429"] += 1
            if attempts["429"] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(200, json={"categories": [], "next_page": None})
        if "sections.json" in url:
            attempts["503"] += 1
            if attempts["503"] == 1:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(200, json={"sections": [], "next_page": None})
        if "page=2" in url:
            attempts["page2"] += 1
            return httpx.Response(200, json={"articles": [], "next_page": None})
        return httpx.Response(
            200,
            json={
                "articles": [
                    {"id": 1, "title": "A1", "html_url": "https://x/articles/1-a1", "body": "<p>1</p>", "draft": False},
                    {"id": 2, "title": "A2", "html_url": "https://x/articles/2-a2", "body": "<p>2</p>", "draft": False},
                ],
                "next_page": "https://mock.local/articles.json?page=2",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with ZendeskScraper("https://mock.local", client=client, max_retries=2) as scraper:
        limited = scraper.fetch_articles(limit=1)
        assert [a.id for a in limited] == [1]
        assert attempts["429"] == 2
        assert attempts["503"] == 2
        assert attempts["page2"] == 0

        with pytest.raises(httpx.HTTPStatusError):
            scraper._get_json("https://mock.local/404-endpoint")
        assert attempts["404"] == 1

        with pytest.raises(RuntimeError) as exc_info:
            scraper._get_json("https://mock.local/always-429")
        assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)
        assert attempts["always429"] == 3


def test_retry_after_bounds_and_pagination_guards() -> None:
    from src.scraper import _parse_retry_after

    assert _parse_retry_after("inf", 2.0) == 2.0
    assert _parse_retry_after("999999", 2.0) == 60.0
    assert _parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", 2.0) == 0.0

    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"articles": [], "next_page": "https://evil.example/articles.json"},
        )

    client = httpx.Client(transport=httpx.MockTransport(bad_handler))
    with ZendeskScraper("https://mock.local", client=client) as scraper:
        with pytest.raises(ValueError, match="cross-origin"):
            list(scraper._iter_paginated("https://mock.local/articles.json", "articles"))

    with pytest.raises(ValueError, match="Invalid Zendesk base_url"):
        ZendeskScraper("ftp://mock.local")

    def cycle_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"articles": [], "next_page": str(request.url)},
        )

    cycle_client = httpx.Client(transport=httpx.MockTransport(cycle_handler))
    with ZendeskScraper("https://mock.local", client=cycle_client) as scraper:
        with pytest.raises(RuntimeError, match="pagination cycle"):
            list(scraper._iter_paginated("https://mock.local/articles.json", "articles"))

    def bad_items_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"articles": "not-a-list", "next_page": None})

    bad_items_client = httpx.Client(transport=httpx.MockTransport(bad_items_handler))
    with ZendeskScraper("https://mock.local", client=bad_items_client) as scraper:
        with pytest.raises(ValueError, match="Expected list"):
            list(scraper._iter_paginated("https://mock.local/articles.json", "articles"))

    def bad_next_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"articles": [], "next_page": 123})

    bad_next_client = httpx.Client(transport=httpx.MockTransport(bad_next_handler))
    with ZendeskScraper("https://mock.local", client=bad_next_client) as scraper:
        with pytest.raises(ValueError, match="next_page"):
            list(scraper._iter_paginated("https://mock.local/articles.json", "articles"))

