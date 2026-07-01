"""Crawl4AI web extraction plugin — bundled, auto-loaded.

Crawl4AI is an async-first, LLM-friendly page-extraction engine. This
plugin exposes it as a ``WebSearchProvider`` with ``supports_extract``
only — Crawl4AI does not provide a native search API, so pair it with a
search-capable backend (ddgs, brave-free, exa, tavily, …) via
``web.search_backend`` when both capabilities are needed.

The ``crawl4ai`` package is an optional dependency: :meth:`is_available`
reflects whether it is importable, and the plugin still registers either
way so ``hermes tools`` can prompt the user to install it.
"""

from __future__ import annotations

from plugins.web.crawl4ai.provider import Crawl4AIWebSearchProvider


def register(ctx) -> None:
    """Register the Crawl4AI provider with the plugin context."""
    ctx.register_web_search_provider(Crawl4AIWebSearchProvider())
