"""Tests for the markitdown extension to ``tools.read_extract``.

Covers:
- ``is_extractable_document`` — returns True for ``.pdf`` / ``.pptx`` /
  ``.doc`` ONLY when the ``markitdown`` package is importable
  (RED→GREEN graceful-degradation contract).
- ``extract_document_text`` — routes markitdown extensions to a lazily-
  imported ``MarkItDown().convert(path)`` call.
- Response-attribute tolerance across markitdown releases:
  ``text_content`` (recent), ``markdown`` (transitional), ``text``
  (older), stringify-fallback (very old).
- Failure paths — package missing, converter raises, empty result.
- Existing stdlib routing (.ipynb / .docx / .xlsx) is unaffected by the
  markitdown tier.

The provider's ``import markitdown`` is deliberately lazy (inside
:func:`_markitdown_available` and :func:`_extract_via_markitdown`), so a
``monkeypatch.setitem(sys.modules, "markitdown", fake)`` is enough to
substitute the module for the duration of a test — no ``importlib.reload``
required, which is important because reloading would rebind
``ExtractionError`` to a new class object and break other test files that
hold onto the pre-reload reference.

Run with:  python -m pytest tests/tools/test_read_extract_markitdown.py -v
"""
from __future__ import annotations

import builtins
import sys
import types
import zipfile

import pytest

import tools.read_extract as read_extract


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _install_fake_markitdown(monkeypatch, *, converter_factory):
    """Install a minimal fake ``markitdown`` module in ``sys.modules``."""
    fake = types.ModuleType("markitdown")

    class _FakeMarkItDown:
        def __init__(self, *args, **kwargs):
            self._delegate = converter_factory()

        def convert(self, path):
            return self._delegate.convert(path)

    fake.MarkItDown = _FakeMarkItDown
    monkeypatch.setitem(sys.modules, "markitdown", fake)
    return fake


def _block_markitdown_import(monkeypatch):
    """Force ``import markitdown`` to raise ImportError even if installed."""
    monkeypatch.delitem(sys.modules, "markitdown", raising=False)
    orig_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "markitdown" or name.startswith("markitdown."):
            raise ImportError("blocked for test")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)


class _StubResult:
    """A duck-typed markitdown result — instance attributes populated per test."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class _StringifiedResult:
    def __init__(self, s):
        self._s = s

    def __str__(self):
        return self._s


def _make_converter(returns):
    class _Delegate:
        def convert(self, path):
            return returns

    def _factory():
        return _Delegate()

    return _factory


def _touch(path):
    """Create an empty file at ``path`` so ``Path.exists()`` returns True."""
    with open(path, "wb") as fh:
        fh.write(b"")


# ---------------------------------------------------------------------------
# is_extractable_document — graceful degradation
# ---------------------------------------------------------------------------


class TestIsExtractableDocumentMarkitdown:
    def test_pdf_pptx_doc_not_extractable_without_markitdown(self, monkeypatch):
        """RED path — package absent → all three markitdown formats
        report as non-extractable so ``read_file`` falls through cleanly
        to the binary-extension guard."""
        _block_markitdown_import(monkeypatch)
        assert read_extract.is_extractable_document("a.pdf") is False
        assert read_extract.is_extractable_document("a.pptx") is False
        assert read_extract.is_extractable_document("a.doc") is False

    def test_pdf_pptx_doc_extractable_when_markitdown_installed(self, monkeypatch):
        """GREEN path — package present → advertised as extractable."""
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(_StubResult(text_content="ok")),
        )
        assert read_extract.is_extractable_document("a.pdf") is True
        assert read_extract.is_extractable_document("a.pptx") is True
        assert read_extract.is_extractable_document("a.doc") is True

    def test_stdlib_extensions_unaffected_by_markitdown_absence(self, monkeypatch):
        """Existing stdlib set must remain True regardless of markitdown state."""
        _block_markitdown_import(monkeypatch)
        assert read_extract.is_extractable_document("a.ipynb") is True
        assert read_extract.is_extractable_document("a.docx") is True
        assert read_extract.is_extractable_document("a.xlsx") is True

    def test_case_insensitive_extension_matching(self, monkeypatch):
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(_StubResult(text_content="ok")),
        )
        assert read_extract.is_extractable_document("REPORT.PDF") is True
        assert read_extract.is_extractable_document("/x/DECK.PPTX") is True


# ---------------------------------------------------------------------------
# extract_document_text — routing to markitdown
# ---------------------------------------------------------------------------


class TestExtractDocumentTextMarkitdown:
    def test_pdf_routes_through_markitdown_text_content(self, monkeypatch, tmp_path):
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(
                _StubResult(text_content="# from pdf\n\nBody text.")
            ),
        )
        p = tmp_path / "report.pdf"
        _touch(str(p))
        text = read_extract.extract_document_text(str(p))
        assert "# from pdf" in text
        assert "Body text." in text
        assert text.endswith("\n")

    def test_pptx_routes_through_markitdown(self, monkeypatch, tmp_path):
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(
                _StubResult(text_content="Slide 1\n\nSlide 2")
            ),
        )
        p = tmp_path / "deck.pptx"
        _touch(str(p))
        assert "Slide 1" in read_extract.extract_document_text(str(p))

    def test_doc_routes_through_markitdown(self, monkeypatch, tmp_path):
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(
                _StubResult(text_content="Legacy word content.")
            ),
        )
        p = tmp_path / "old.doc"
        _touch(str(p))
        assert "Legacy word content." in read_extract.extract_document_text(str(p))

    def test_fallback_to_markdown_attribute(self, monkeypatch, tmp_path):
        """Some markitdown releases return ``markdown`` rather than ``text_content``."""
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(
                _StubResult(markdown="# via markdown attr")
            ),
        )
        p = tmp_path / "r.pdf"
        _touch(str(p))
        assert "# via markdown attr" in read_extract.extract_document_text(str(p))

    def test_fallback_to_text_attribute(self, monkeypatch, tmp_path):
        """Older markitdown returned a plain ``text`` attribute."""
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(
                _StubResult(text="plain text release")
            ),
        )
        p = tmp_path / "r.pdf"
        _touch(str(p))
        assert "plain text release" in read_extract.extract_document_text(str(p))

    def test_fallback_to_stringification(self, monkeypatch, tmp_path):
        """Very-old markitdown releases required ``str(result)`` to get text."""
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(
                _StringifiedResult("from stringify")
            ),
        )
        p = tmp_path / "r.pdf"
        _touch(str(p))
        assert "from stringify" in read_extract.extract_document_text(str(p))


# ---------------------------------------------------------------------------
# extract_document_text — failure paths
# ---------------------------------------------------------------------------


class TestExtractDocumentTextMarkitdownFailures:
    def test_missing_package_raises_extraction_error_on_direct_call(
        self, monkeypatch, tmp_path
    ):
        """RED path — even without ``is_extractable_document`` gating,
        a direct call to ``extract_document_text`` on a markitdown format
        must fail cleanly (ExtractionError) so the ``read_file`` fall-
        through path stays intact."""
        _block_markitdown_import(monkeypatch)
        p = tmp_path / "r.pdf"
        _touch(str(p))
        with pytest.raises(read_extract.ExtractionError) as exc_info:
            read_extract.extract_document_text(str(p))
        msg = str(exc_info.value).lower()
        assert "markitdown" in msg

    def test_converter_exception_wrapped_as_extraction_error(
        self, monkeypatch, tmp_path
    ):
        class _Boom:
            def convert(self, path):
                raise RuntimeError("bad PDF stream")

        _install_fake_markitdown(
            monkeypatch,
            converter_factory=lambda: _Boom(),
        )
        p = tmp_path / "r.pdf"
        _touch(str(p))
        with pytest.raises(read_extract.ExtractionError) as exc_info:
            read_extract.extract_document_text(str(p))
        assert "bad PDF stream" in str(exc_info.value)

    def test_empty_result_raises_extraction_error(self, monkeypatch, tmp_path):
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(_StubResult(text_content="   \n\n")),
        )
        p = tmp_path / "r.pdf"
        _touch(str(p))
        with pytest.raises(read_extract.ExtractionError):
            read_extract.extract_document_text(str(p))

    def test_missing_file_raises_extraction_error(self, monkeypatch, tmp_path):
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(_StubResult(text_content="unused")),
        )
        with pytest.raises(read_extract.ExtractionError):
            read_extract.extract_document_text(str(tmp_path / "does_not_exist.pdf"))

    def test_unknown_extension_still_raises(self, monkeypatch, tmp_path):
        """Non-extractable extensions must still raise ExtractionError,
        even when markitdown is installed."""
        _install_fake_markitdown(
            monkeypatch,
            converter_factory=_make_converter(_StubResult(text_content="x")),
        )
        with pytest.raises(read_extract.ExtractionError):
            read_extract.extract_document_text("/x/thing.xyz")


# ---------------------------------------------------------------------------
# Stdlib parsers unchanged — regression guard
# ---------------------------------------------------------------------------


_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


class TestStdlibParsersUnchangedUnderMarkitdown:
    def test_docx_still_routes_to_stdlib_parser(self, monkeypatch, tmp_path):
        """Even with markitdown installed, .docx must still use the stdlib
        parser (backward compat with existing docx callers). We prove it by
        making the fake MarkItDown throw — if the router mistakenly sends
        .docx through it, the test blows up."""

        class _MarkitdownMustNotBeCalled:
            def convert(self, path):
                raise AssertionError(f".docx must NOT be routed to markitdown: {path}")

        _install_fake_markitdown(
            monkeypatch,
            converter_factory=lambda: _MarkitdownMustNotBeCalled(),
        )
        p = tmp_path / "d.docx"
        with zipfile.ZipFile(str(p), "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            z.writestr(
                "word/document.xml",
                f'<?xml version="1.0"?><w:document xmlns:w="{_NS_W}">'
                f'<w:body><w:p><w:r><w:t>Stdlib body</w:t></w:r></w:p></w:body>'
                f'</w:document>',
            )
        text = read_extract.extract_document_text(str(p))
        assert "Stdlib body" in text

    def test_ipynb_still_routes_to_stdlib_parser(self, monkeypatch, tmp_path):
        class _MarkitdownMustNotBeCalled:
            def convert(self, path):
                raise AssertionError(f".ipynb must NOT be routed to markitdown: {path}")

        _install_fake_markitdown(
            monkeypatch,
            converter_factory=lambda: _MarkitdownMustNotBeCalled(),
        )
        import json as _json
        p = tmp_path / "nb.ipynb"
        nb = {"cells": [{"cell_type": "code", "source": "stdlib nb"}],
              "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
        with open(p, "w", encoding="utf-8") as fh:
            _json.dump(nb, fh)
        assert "stdlib nb" in read_extract.extract_document_text(str(p))
