"""Tests for the Crawl4AI web extraction provider.

Covers:
- Crawl4AIWebSearchProvider.is_available() — reflects package importability
- Capability flags — extract-only (no search)
- extract() happy path with a fake AsyncWebCrawler that returns a
  markdown/HTML payload
- Graceful degradation when the ``crawl4ai`` package is not installed
- Per-URL error handling — timeout, arun exception, crawler-startup failure
- Website-policy gate — pre-request and post-redirect
- Response-shape tolerance across current + legacy Crawl4AI field names
  (``markdown`` string, MarkdownGenerationResult-shaped dict, ``fit_markdown``)
- Format kwarg selects HTML when requested

Run with:  python -m pytest tests/tools/test_web_providers_crawl4ai.py -v
"""
from __future__ import annotations

import asyncio
import builtins
import sys
import types

import pytest


# ---------------------------------------------------------------------------
# Fake crawl4ai module builder
# ---------------------------------------------------------------------------


class _FakeCrawlResult:
    """Namespace-shaped object mimicking Crawl4AI's older ``CrawlResult``."""

    def __init__(self, **fields):
        for k, v in fields.items():
            setattr(self, k, v)


def _install_fake_crawl4ai(
    monkeypatch,
    *,
    per_url=None,
    arun_raises=None,
    arun_sleep=None,
    aenter_raises=None,
):
    """Install a fake ``crawl4ai`` module in sys.modules.

    ``per_url``: mapping of url → dict-shaped payload OR _FakeCrawlResult
                 OR pydantic-like object (any object exposing model_dump).
    ``arun_raises``: exception to raise from ``arun`` regardless of URL.
    ``arun_sleep``: seconds to await inside ``arun`` before responding.
    ``aenter_raises``: exception to raise from ``__aenter__`` (crawler
                       startup failure).
    """
    fake = types.ModuleType("crawl4ai")

    class _FakeAsyncWebCrawler:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            if aenter_raises is not None:
                raise aenter_raises
            return self

        async def __aexit__(self, *_a):
            return False

        async def arun(self, url, **_kwargs):
            if arun_sleep is not None:
                await asyncio.sleep(arun_sleep)
            if arun_raises is not None:
                raise arun_raises
            if per_url is None:
                return _FakeCrawlResult(
                    success=True,
                    url=url,
                    markdown=f"# Title for {url}\n\nBody content",
                    cleaned_html=f"<h1>Title for {url}</h1><p>Body content</p>",
                    metadata={"title": f"Title for {url}", "sourceURL": url},
                )
            payload = per_url.get(url)
            if payload is None:
                return _FakeCrawlResult(success=False, error_message="no fixture for url")
            if isinstance(payload, dict):
                return _FakeCrawlResult(**payload)
            return payload

    fake.AsyncWebCrawler = _FakeAsyncWebCrawler
    monkeypatch.setitem(sys.modules, "crawl4ai", fake)
    # Force re-import of provider so its module-level state is fresh.
    monkeypatch.delitem(sys.modules, "plugins.web.crawl4ai.provider", raising=False)
    return fake


def _block_crawl4ai_import(monkeypatch):
    """Force ``import crawl4ai`` to raise ImportError even if installed."""
    monkeypatch.delitem(sys.modules, "crawl4ai", raising=False)
    monkeypatch.delitem(sys.modules, "plugins.web.crawl4ai.provider", raising=False)
    orig_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "crawl4ai" or name.startswith("crawl4ai."):
            raise ImportError("blocked for test")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)


def _allow_all_websites(monkeypatch):
    """Monkeypatch website_policy check to return None (allowed)."""
    import plugins.web.crawl4ai.provider as _prov

    monkeypatch.setattr(_prov, "check_website_access", lambda _u: None)


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# is_available and capability flags
# ---------------------------------------------------------------------------


class TestCrawl4AIProviderAvailability:
    def test_available_when_package_importable(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        assert Crawl4AIWebSearchProvider().is_available() is True

    def test_not_available_when_package_missing(self, monkeypatch):
        _block_crawl4ai_import(monkeypatch)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        assert Crawl4AIWebSearchProvider().is_available() is False

    def test_capability_flags(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        p = Crawl4AIWebSearchProvider()
        assert p.supports_search() is False
        assert p.supports_extract() is True

    def test_provider_identity(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        p = Crawl4AIWebSearchProvider()
        assert p.name == "crawl4ai"
        assert p.display_name == "Crawl4AI"

    def test_implements_web_search_provider(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        from agent.web_search_provider import WebSearchProvider
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        assert issubclass(Crawl4AIWebSearchProvider, WebSearchProvider)

    def test_search_raises_not_implemented(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        # supports_search is False; the ABC default raises NotImplementedError
        with pytest.raises(NotImplementedError):
            Crawl4AIWebSearchProvider().search("anything")


# ---------------------------------------------------------------------------
# extract() — happy path + response-shape tolerance
# ---------------------------------------------------------------------------


class TestCrawl4AIExtractHappyPath:
    def test_returns_normalised_content_for_one_url(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        provider = Crawl4AIWebSearchProvider()
        results = _run(provider.extract(["https://example.com/a"]))

        assert len(results) == 1
        r = results[0]
        assert r["url"] == "https://example.com/a"
        assert r["title"] == "Title for https://example.com/a"
        assert "Body content" in r["content"]
        assert r["content"] == r["raw_content"]
        assert r["metadata"]["title"] == "Title for https://example.com/a"
        assert "error" not in r

    def test_returns_one_result_per_url(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        urls = ["https://a.example.com", "https://b.example.com", "https://c.example.com"]
        results = _run(Crawl4AIWebSearchProvider().extract(urls))

        assert [r["url"] for r in results] == urls

    def test_format_html_prefers_html_content(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch, per_url={
            "https://e.com": {
                "success": True,
                "url": "https://e.com",
                "markdown": "# md",
                "cleaned_html": "<h1>html body</h1>",
                "metadata": {"title": "T", "sourceURL": "https://e.com"},
            },
        })
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        results = _run(
            Crawl4AIWebSearchProvider().extract(["https://e.com"], format="html")
        )
        assert results[0]["content"] == "<h1>html body</h1>"

    def test_format_markdown_prefers_markdown_content(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch, per_url={
            "https://e.com": {
                "success": True,
                "url": "https://e.com",
                "markdown": "# md",
                "cleaned_html": "<h1>html body</h1>",
                "metadata": {"title": "T"},
            },
        })
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        results = _run(
            Crawl4AIWebSearchProvider().extract(["https://e.com"], format="markdown")
        )
        assert results[0]["content"] == "# md"

    def test_markdown_generation_result_dict_shape(self, monkeypatch):
        """Newer Crawl4AI returns a MarkdownGenerationResult object rather
        than a plain string. The provider must dig into ``raw_markdown``."""
        _install_fake_crawl4ai(monkeypatch, per_url={
            "https://e.com": {
                "success": True,
                "url": "https://e.com",
                "markdown": {"raw_markdown": "# from dict", "fit_markdown": ""},
                "cleaned_html": "",
                "metadata": {"title": "T"},
            },
        })
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        results = _run(Crawl4AIWebSearchProvider().extract(["https://e.com"]))
        assert results[0]["content"] == "# from dict"

    def test_legacy_fit_markdown_field(self, monkeypatch):
        """Very old Crawl4AI released the markdown as ``fit_markdown``."""
        _install_fake_crawl4ai(monkeypatch, per_url={
            "https://e.com": {
                "success": True,
                "url": "https://e.com",
                "fit_markdown": "# from legacy field",
                "cleaned_html": "",
                "metadata": {"title": "T"},
            },
        })
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        results = _run(Crawl4AIWebSearchProvider().extract(["https://e.com"]))
        assert results[0]["content"] == "# from legacy field"


# ---------------------------------------------------------------------------
# extract() — graceful degradation and per-URL errors
# ---------------------------------------------------------------------------


class TestCrawl4AIExtractDegradesGracefully:
    def test_missing_package_returns_per_url_errors(self, monkeypatch):
        """RED→GREEN: with crawl4ai absent, extract returns error items
        rather than raising ImportError up to the tool dispatcher."""
        _block_crawl4ai_import(monkeypatch)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        results = _run(Crawl4AIWebSearchProvider().extract(
            ["https://a.example.com", "https://b.example.com"]
        ))

        assert len(results) == 2
        for r in results:
            assert r.get("content", "") == ""
            assert "crawl4ai" in r["error"].lower()
            # No exception propagated — caller sees a normal per-URL error item.
            assert "install" in r["error"].lower() or "not installed" in r["error"].lower()

    def test_arun_timeout_is_reported_per_url(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch, arun_sleep=5)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        import plugins.web.crawl4ai.provider as _prov
        monkeypatch.setattr(_prov, "_PER_URL_TIMEOUT_SECS", 0.2, raising=True)
        _allow_all_websites(monkeypatch)

        results = _run(_prov.Crawl4AIWebSearchProvider().extract(["https://slow.example.com"]))

        assert len(results) == 1
        assert "timed out" in results[0]["error"].lower()

    def test_arun_exception_is_reported_per_url(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch, arun_raises=RuntimeError("boom"))
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        results = _run(Crawl4AIWebSearchProvider().extract(["https://err.example.com"]))
        assert len(results) == 1
        assert results[0]["error"] == "boom"

    def test_crawler_startup_failure_surfaces_error_for_every_url(self, monkeypatch):
        """When ``AsyncWebCrawler().__aenter__`` fails (e.g. browser missing)
        every URL should get an error item, not a raised exception."""
        _install_fake_crawl4ai(monkeypatch, aenter_raises=RuntimeError("browser not installed"))
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        urls = ["https://a.example.com", "https://b.example.com"]
        results = _run(Crawl4AIWebSearchProvider().extract(urls))

        assert {r["url"] for r in results} == set(urls)
        for r in results:
            assert "browser not installed" in r["error"]

    def test_crawl_reports_success_false_becomes_error_item(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch, per_url={
            "https://e.com": {
                "success": False,
                "url": "https://e.com",
                "error_message": "captcha wall",
            },
        })
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider
        _allow_all_websites(monkeypatch)

        results = _run(Crawl4AIWebSearchProvider().extract(["https://e.com"]))
        assert results[0]["error"] == "captcha wall"


# ---------------------------------------------------------------------------
# Website-policy gate — pre-request and post-redirect
# ---------------------------------------------------------------------------


class TestCrawl4AIWebsitePolicyGate:
    def test_pre_request_block_short_circuits(self, monkeypatch):
        """A URL blocked by policy must NEVER hit the crawler."""
        called = {"arun": 0}

        class _Sentinel(Exception):
            pass

        _install_fake_crawl4ai(monkeypatch, arun_raises=_Sentinel("must not be called"))
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        import plugins.web.crawl4ai.provider as _prov

        def blocking(url):
            if "blocked.example.com" in url:
                return {
                    "host": "blocked.example.com",
                    "rule": "test-rule",
                    "source": "test",
                    "message": "blocked by policy",
                }
            return None

        monkeypatch.setattr(_prov, "check_website_access", blocking)

        results = _run(_prov.Crawl4AIWebSearchProvider().extract(["https://blocked.example.com"]))
        assert len(results) == 1
        assert results[0]["error"] == "blocked by policy"
        assert results[0]["blocked_by_policy"]["host"] == "blocked.example.com"
        assert called["arun"] == 0  # sentinel never raised → arun never entered

    def test_post_redirect_block_returns_error(self, monkeypatch):
        """When the response's final URL differs and lands on a blocked host,
        the extractor must re-check and drop the content."""
        _install_fake_crawl4ai(monkeypatch, per_url={
            "https://safe.example.com": {
                "success": True,
                "url": "https://redirected.blocked.example.com",
                "markdown": "leaked?",
                "cleaned_html": "<p>leaked?</p>",
                "metadata": {
                    "title": "redirected",
                    "sourceURL": "https://redirected.blocked.example.com",
                },
            },
        })
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: False, raising=False)
        import plugins.web.crawl4ai.provider as _prov

        def blocking(url):
            if "blocked.example.com" in url:
                return {
                    "host": "redirected.blocked.example.com",
                    "rule": "test-rule",
                    "source": "test",
                    "message": "redirect blocked",
                }
            return None

        monkeypatch.setattr(_prov, "check_website_access", blocking)

        results = _run(
            _prov.Crawl4AIWebSearchProvider().extract(["https://safe.example.com"])
        )
        assert results[0]["error"] == "redirect blocked"
        assert results[0]["content"] == ""


# ---------------------------------------------------------------------------
# Interrupt handling
# ---------------------------------------------------------------------------


class TestCrawl4AIInterrupt:
    def test_extract_short_circuits_when_interrupted_up_front(self, monkeypatch):
        _install_fake_crawl4ai(monkeypatch)
        monkeypatch.setattr("tools.interrupt.is_interrupted", lambda: True, raising=False)
        from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider

        results = _run(Crawl4AIWebSearchProvider().extract(["https://x.example.com"]))
        assert results == [{"url": "https://x.example.com", "error": "Interrupted", "title": ""}]
