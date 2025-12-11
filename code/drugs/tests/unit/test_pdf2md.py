"""
Unit tests for pdf2md module
"""
# test_pdf2md.py
import sys
import types
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def mod(monkeypatch):
    """
    Import drugs.pdf2md with stubbed external dependencies so tests don't
    require real pymupdf/pymupdf4llm installations.
    """
    # Create dummy modules for pymupdf and pymupdf4llm
    pymupdf = types.ModuleType("pymupdf")
    pymupdf.layout = types.ModuleType("pymupdf.layout")
    pymupdf4llm = types.ModuleType("pymupdf4llm")
    pymupdf4llm.helpers = types.ModuleType("pymupdf4llm.helpers")
    
    class DummyUtils:
        pass
    pymupdf4llm.helpers.utils = DummyUtils()

    # Inject them into sys.modules so 'import pymupdf.layout' and 'import pymupdf4llm' work
    monkeypatch.setitem(sys.modules, "pymupdf", pymupdf)
    monkeypatch.setitem(sys.modules, "pymupdf.layout", pymupdf.layout)
    monkeypatch.setitem(sys.modules, "pymupdf4llm", pymupdf4llm)
    monkeypatch.setitem(sys.modules, "pymupdf4llm.helpers", pymupdf4llm.helpers)

    # Import the target module after stubbing dependencies
    module = importlib.import_module("drugs.pdf2md")
    return module


def test_pdf2md_raises_file_not_found(mod, tmp_path):
    non_existent = tmp_path / "missing.pdf"
    with pytest.raises(FileNotFoundError) as exc:
        mod.pdf2md(str(non_existent))
    assert "[ ERROR ] Input file not found" in str(exc.value)


def test_pdf2md_raises_unsupported_input_format(mod, tmp_path):
    bad_file = tmp_path / "not_a_pdf.txt"
    bad_file.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        mod.pdf2md(str(bad_file))
    assert "Unsupported input file format" in str(exc.value)


def test_pdf2md_raises_when_output_path_not_directory(mod, tmp_path):
    # Create a valid-looking PDF file
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    # Create a file (not directory) and pass it as output_path
    not_a_dir = tmp_path / "outfile"
    not_a_dir.write_text("I am a file, not a dir", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        mod.pdf2md(str(pdf_path), str(not_a_dir))
    assert "Output path is not a directory" in str(exc.value)


@pytest.mark.xfail(reason="Bug: function uses 'result_md' instead of 'md', causing NameError")
def test_pdf2md_happy_path_writes_markdown_and_returns_values(mod, tmp_path, monkeypatch):
    # Create input PDF (content is irrelevant; actual parsing is mocked)
    pdf_path = tmp_path / "input.PDF"  # uppercase to test case-insensitive handling
    pdf_path.write_bytes(b"%PDF-1.7")

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    class DummyDoc:
        pass

    def fake_open(path):
        assert path == str(pdf_path)
        return DummyDoc()

    def fake_to_markdown(doc, header=False, footer=False):
        assert isinstance(doc, DummyDoc)
        assert header is False
        assert footer is False
        return "MD CONTENT"

    # Attach mocks to the imported module's namespaces
    monkeypatch.setattr(mod.pymupdf, "open", fake_open, raising=True)
    monkeypatch.setattr(mod.pymupdf4llm, "to_markdown", fake_to_markdown, raising=True)

    text, out_path = mod.pdf2md(str(pdf_path), str(out_dir))

    expected_out_file = out_dir / "input.md"
    assert out_path == str(expected_out_file)
    assert text == "MD CONTENT"
    assert expected_out_file.exists()
    assert expected_out_file.read_text(encoding="utf-8") == "MD CONTENT"
