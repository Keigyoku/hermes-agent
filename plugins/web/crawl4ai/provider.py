"""Crawl4AI web extraction — plugin form.

Subclasses :class:`agent.web_search_provider.WebSearchProvider`. Registers
as an extract-only provider (no native search); pair with a search-capable
backend when both capabilities are needed.

The ``crawl4ai`` package is an optional dependency. ``is_available()``
reflects whether the package is importable at runtime; the plugin still
registers either way so ``hermes tools`` can surface an install hint.

Async note: Crawl4AI is async-first. ``extract()`` is declared
``async def`` and drives ``AsyncWebCrawler.arun`` per URL, guarded by
``asyncio.wait_for(timeout=60)`` per URL so a hung page cannot block the
shared agent loop. A single crawler instance is reused across the batch
so the underlying browser is started once per call (amortised).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List

from agent.web_search_provider import WebSearchProvider
from tools.website_policy import check_website_access

logger = logging.getLogger(__name__)

_PER_URL_TIMEOUT_SECS = 60


def _crawl4ai_importable() -> bool:
    """Return True when ``crawl4ai`` can be imported. No network I/O."""
    try:
        import crawl4ai  # noqa: F401
    except ImportError:
        return False
    except Exception as exc:  # noqa: BLE001 — partial installs surface odd errors
        logger.debug("crawl4ai import raised non-ImportError: %s", exc)
        return False
    return True


def _get_async_crawler_cls() -> type:
    """Import and return ``crawl4ai.AsyncWebCrawler``.

    Raises ``ImportError`` when the package is missing so callers can map
    it to a user-visible install hint.
    """
    from crawl4ai import AsyncWebCrawler  # type: ignore

    return AsyncWebCrawler


def _to_plain(value: Any) -> Any:
    """Convert Crawl4AI result objects to plain data where possible.

    Crawl4AI's ``CrawlResult`` is a pydantic model in current releases; older
    releases return a namespace-shaped object. Fall back to ``__dict__`` when
    ``model_dump`` isn't available so we don't break across versions.
    """
    if isinstance(value, (dict, list, str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "__dict__"):
        try:
            return {k: v for k, v in value.__dict__.items() if not k.startswith("_")}
        except Exception:  # noqa: BLE001
            pass
    return value


def _extract_markdown(payload: Dict[str, Any]) -> str:
    """Pull a markdown string from the normalised CrawlResult payload.

    Crawl4AI has churned the markdown field a few times:
      - ``markdown`` (recent releases; string OR MarkdownGenerationResult)
      - ``markdown_v2`` (a transitional release)
      - ``fit_markdown`` (older release)
    Try in order and coerce to a string.
    """
    for key in ("markdown", "markdown_v2", "fit_markdown"):
        raw = payload.get(key)
        if raw is None:
            continue
        if isinstance(raw, str):
            return raw
        plain = _to_plain(raw)
        if isinstance(plain, str):
            return plain
        if isinstance(plain, dict):
            for sub in ("raw_markdown", "fit_markdown", "markdown_with_citations", "markdown"):
                sub_val = plain.get(sub)
                if isinstance(sub_val, str) and sub_val:
                    return sub_val
    return ""


def _extract_html(payload: Dict[str, Any]) -> str:
    """Pull an HTML string from the normalised CrawlResult payload."""
    for key in ("cleaned_html", "fit_html", "html"):
        raw = payload.get(key)
        if isinstance(raw, str) and raw:
            return raw
    return ""


def _extract_metadata(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return a metadata dict, coercing model objects to plain dicts."""
    meta = payload.get("metadata")
    plain = _to_plain(meta)
    if isinstance(plain, dict):
        return plain
    return {}


class Crawl4AIWebSearchProvider(WebSearchProvider):
    """Async-first web extraction backed by Crawl4AI.

    Search is not supported — callers should route search to a different
    backend via ``web.search_backend`` in ``config.yaml``.
    """

    @property
    def name(self) -> str:
        return "crawl4ai"

    @property
    def display_name(self) -> str:
        return "Crawl4AI"

    def is_available(self) -> bool:
        """Return True when the ``crawl4ai`` package is importable.

        Cheap: Python caches the import after first call. Must NOT perform
        network I/O — runs at tool-registration time and on every
        ``hermes tools`` paint.
        """
        return _crawl4ai_importable()

    def supports_search(self) -> bool:
        return False

    def supports_extract(self) -> bool:
        return True

    async def extract(self, urls: List[str], **kwargs: Any) -> List[Dict[str, Any]]:
        """Extract content from one or more URLs via Crawl4AI.

        Each URL is scraped inside a single reused ``AsyncWebCrawler`` and
        guarded by :func:`asyncio.wait_for` with a 60s per-URL cap.
        Website-access policy is enforced before AND after the request
        (post-redirect SSRF re-check), matching the Firecrawl contract.

        Accepted kwargs (others ignored for forward compat):
          - ``format``: ``"markdown"`` or ``"html"``; default is markdown
            when available, else HTML.

        Returns the legacy per-URL list-of-results shape. Per-URL failures
        (missing package, timeout, SSRF block, crawl error, policy block)
        become items with an ``error`` field rather than raising.
        """
        from tools.interrupt import is_interrupted as _is_interrupted

        if _is_interrupted():
            return [{"url": u, "error": "Interrupted", "title": ""} for u in urls]

        if not _crawl4ai_importable():
            hint = (
                "crawl4ai package is not installed — "
                "run `pip install -U crawl4ai && crawl4ai-setup`"
            )
            return [{"url": u, "title": "", "content": "", "error": hint} for u in urls]

        format = kwargs.get("format")

        try:
            AsyncWebCrawler = _get_async_crawler_cls()
        except ImportError as exc:
            hint = f"crawl4ai import failed: {exc}"
            return [{"url": u, "title": "", "content": "", "error": hint} for u in urls]

        results: List[Dict[str, Any]] = []

        try:
            async with AsyncWebCrawler() as crawler:
                for url in urls:
                    if _is_interrupted():
                        results.append({"url": url, "error": "Interrupted", "title": ""})
                        continue

                    blocked = check_website_access(url)
                    if blocked:
                        logger.info(
                            "Blocked crawl4ai extract for %s by rule %s",
                            blocked["host"], blocked["rule"],
                        )
                        results.append({
                            "url": url,
                            "title": "",
                            "content": "",
                            "error": blocked["message"],
                            "blocked_by_policy": {
                                "host": blocked["host"],
                                "rule": blocked["rule"],
                                "source": blocked["source"],
                            },
                        })
                        continue

                    try:
                        logger.info("Crawl4AI scraping: %s", url)
                        crawl_result = await asyncio.wait_for(
                            crawler.arun(url=url),
                            timeout=_PER_URL_TIMEOUT_SECS,
                        )
                    except asyncio.TimeoutError:
                        logger.warning("Crawl4AI scrape timed out for %s", url)
                        results.append({
                            "url": url,
                            "title": "",
                            "content": "",
                            "error": (
                                f"Scrape timed out after {_PER_URL_TIMEOUT_SECS}s — "
                                "page may be too large or unresponsive. "
                                "Try browser_navigate instead."
                            ),
                        })
                        continue
                    except Exception as exc:  # noqa: BLE001 — crawl4ai raises varied
                        logger.debug("Crawl4AI scrape failed for %s: %s", url, exc)
                        results.append({
                            "url": url,
                            "title": "",
                            "content": "",
                            "raw_content": "",
                            "error": str(exc),
                        })
                        continue

                    payload = _to_plain(crawl_result)
                    if not isinstance(payload, dict):
                        payload = {}

                    ok = payload.get("success", True)
                    if ok is False:
                        err_msg = payload.get("error_message") or "Crawl4AI reported failure"
                        results.append({
                            "url": url,
                            "title": "",
                            "content": "",
                            "raw_content": "",
                            "error": str(err_msg),
                        })
                        continue

                    metadata = _extract_metadata(payload)
                    content_markdown = _extract_markdown(payload)
                    content_html = _extract_html(payload)

                    final_url = (
                        payload.get("url")
                        or metadata.get("sourceURL")
                        or metadata.get("url")
                        or url
                    )
                    title = metadata.get("title", "") or ""

                    final_blocked = check_website_access(final_url)
                    if final_blocked:
                        logger.info(
                            "Blocked redirected crawl4ai extract for %s by rule %s",
                            final_blocked["host"], final_blocked["rule"],
                        )
                        results.append({
                            "url": final_url,
                            "title": title,
                            "content": "",
                            "raw_content": "",
                            "error": final_blocked["message"],
                            "blocked_by_policy": {
                                "host": final_blocked["host"],
                                "rule": final_blocked["rule"],
                                "source": final_blocked["source"],
                            },
                        })
                        continue

                    if format == "html":
                        chosen = content_html or content_markdown or ""
                    elif format == "markdown":
                        chosen = content_markdown or ""
                    else:
                        chosen = content_markdown or content_html or ""

                    results.append({
                        "url": final_url,
                        "title": title,
                        "content": chosen,
                        "raw_content": chosen,
                        "metadata": metadata,
                    })
        except Exception as exc:  # noqa: BLE001 — surface crawler-startup failures per URL
            logger.warning("Crawl4AI crawler failed to start: %s", exc)
            already = {r.get("url") for r in results}
            for u in urls:
                if u in already:
                    continue
                results.append({
                    "url": u,
                    "title": "",
                    "content": "",
                    "raw_content": "",
                    "error": f"Crawl4AI initialisation failed: {exc}",
                })

        return results

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "Crawl4AI",
            "badge": "free · no key · extract only",
            "tag": (
                "Async web extraction to LLM-friendly Markdown — no API key "
                "(pair with a search-capable backend for web_search)."
            ),
            "env_vars": [],
            # ``hermes tools`` may hook post-setup to invoke `crawl4ai-setup`
            # after selection; kept generic so we don't require an entry in
            # tools/lazy_deps if that hook is not wired.
            "post_setup": "crawl4ai",
        }
