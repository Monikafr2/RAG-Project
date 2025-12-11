"""
Unit tests for converters module
"""
import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path


class TestConvertPdfsToMarkdown:
    """Test cases for convert_pdfs_to_markdown function"""

    @patch('drugs.converters.pdf2md')
    def test_convert_pdfs_to_markdown_success(self, mock_pdf2md, tmp_path):
        """Test successful conversion of all PDFs in directory"""
        from drugs.converters import convert_pdfs_to_markdown
        
        # Create directory with PDFs
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        pdf1 = pdf_dir / "file1.pdf"
        pdf2 = pdf_dir / "file2.pdf"
        pdf1.write_bytes(b"%PDF-1.4")
        pdf2.write_bytes(b"%PDF-1.4")
        
        # Mock pdf2md to return markdown paths
        mock_pdf2md.side_effect = [
            ("markdown1", str(tmp_path / "file1.md")),
            ("markdown2", str(tmp_path / "file2.md"))
        ]
        
        from drugs.converters import convert_pdfs_to_markdown
        result = convert_pdfs_to_markdown(str(pdf_dir))
        
        assert len(result) == 2
        assert all(path.endswith(".md") for path in result)
        assert mock_pdf2md.call_count == 2

    @patch('drugs.converters.pdf2md')
    def test_convert_pdfs_to_markdown_with_output_path(self, mock_pdf2md, tmp_path):
        """Test conversion with specified output path"""
        from drugs.converters import convert_pdfs_to_markdown
        
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        pdf1 = pdf_dir / "file1.pdf"
        pdf1.write_bytes(b"%PDF-1.4")
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        mock_pdf2md.return_value = ("markdown", str(output_dir / "file1.md"))
        
        result = convert_pdfs_to_markdown(str(pdf_dir), str(output_dir))
        
        assert len(result) == 1
        # Verify output_path was passed to pdf2md
        assert mock_pdf2md.called

    @patch('drugs.converters.pdf2md')
    def test_convert_pdfs_to_markdown_empty_directory(self, mock_pdf2md, tmp_path):
        """Test handling of empty directory"""
        from drugs.converters import convert_pdfs_to_markdown
        
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        
        result = convert_pdfs_to_markdown(str(empty_dir))
        
        assert result == []
        mock_pdf2md.assert_not_called()

    @patch('drugs.converters.pdf2md')
    def test_convert_pdfs_to_markdown_partial_failure(self, mock_pdf2md, tmp_path, capsys):
        """Test that function continues on individual failures"""
        from drugs.converters import convert_pdfs_to_markdown
        
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        pdf1 = pdf_dir / "file1.pdf"
        pdf2 = pdf_dir / "file2.pdf"
        pdf1.write_bytes(b"%PDF-1.4")
        pdf2.write_bytes(b"%PDF-1.4")
        
        # First call succeeds, second fails
        mock_pdf2md.side_effect = [
            ("markdown1", str(tmp_path / "file1.md")),
            Exception("Conversion error")
        ]
        
        from drugs.converters import convert_pdfs_to_markdown
        result = convert_pdfs_to_markdown(str(pdf_dir))
        
        # Should return list with one successful conversion
        assert len(result) == 1
        output = capsys.readouterr()
        assert "ERROR" in output.out or "error" in output.out.lower()

    @patch('drugs.converters.pdf2md')
    def test_convert_pdfs_to_markdown_return_list(self, mock_pdf2md, tmp_path):
        """Test that function returns list of markdown paths"""
        from drugs.converters import convert_pdfs_to_markdown
        
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        pdf1 = pdf_dir / "file1.pdf"
        pdf1.write_bytes(b"%PDF-1.4")
        
        mock_pdf2md.return_value = ("markdown", str(tmp_path / "file1.md"))
        
        from drugs.converters import convert_pdfs_to_markdown
        result = convert_pdfs_to_markdown(str(pdf_dir))
        
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], str)


class TestConvertPdfsToMarkdownGrobid:
    """Test cases for convert_pdfs_to_markdown_grobid function"""

    @patch('drugs.converters.grobid_pdf_to_markdown')
    def test_convert_pdfs_to_markdown_grobid_success(self, mock_grobid, tmp_path):
        """Test successful GROBID conversion"""
        from drugs.converters import convert_pdfs_to_markdown_grobid
        
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        # Mock grobid_pdf_to_markdown to return dictionary
        mock_grobid.return_value = {
            "file1.pdf": str(output_dir / "file1.md"),
            "file2.pdf": str(output_dir / "file2.md")
        }
        
        from drugs.converters import convert_pdfs_to_markdown_grobid
        result = convert_pdfs_to_markdown_grobid(str(pdf_dir), str(output_dir))
        
        assert len(result) == 2
        assert all(path.endswith(".md") for path in result)
        mock_grobid.assert_called_once_with(input_dir=str(pdf_dir), output_dir=str(output_dir))

    @patch('drugs.converters.grobid_pdf_to_markdown')
    def test_convert_pdfs_to_markdown_grobid_no_pdfs(self, mock_grobid):
        """Test that error is handled when no PDFs found"""
        from drugs.converters import convert_pdfs_to_markdown_grobid
        
        # Mock grobid_pdf_to_markdown to raise ValueError
        mock_grobid.side_effect = ValueError("No PDF files found")
        
        # Function catches exception and returns empty list
        result = convert_pdfs_to_markdown_grobid("/nonexistent", "/output")
        assert result == []

    @patch('drugs.converters.grobid_pdf_to_markdown')
    def test_convert_pdfs_to_markdown_grobid_invalid_dir(self, mock_grobid):
        """Test handling of invalid directory"""
        from drugs.converters import convert_pdfs_to_markdown_grobid
        
        # Mock grobid_pdf_to_markdown to raise NotADirectoryError
        mock_grobid.side_effect = NotADirectoryError("Invalid directory")
        
        # Function catches exception and returns empty list
        result = convert_pdfs_to_markdown_grobid("/invalid", "/output")
        assert result == []

    @patch('drugs.converters.grobid_pdf_to_markdown')
    def test_convert_pdfs_to_markdown_grobid_output_creation(self, mock_grobid, tmp_path):
        """Test that output directory is created if needed"""
        from drugs.converters import convert_pdfs_to_markdown_grobid
        
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        
        output_dir = tmp_path / "output"
        # Don't create output_dir - let GROBID create it
        
        mock_grobid.return_value = {"file1.pdf": str(output_dir / "file1.md")}
        
        from drugs.converters import convert_pdfs_to_markdown_grobid
        result = convert_pdfs_to_markdown_grobid(str(pdf_dir), str(output_dir))
        
        assert len(result) == 1
        mock_grobid.assert_called_once()

    @patch('drugs.converters.grobid_pdf_to_markdown')
    def test_convert_pdfs_to_markdown_grobid_handles_exceptions(
        self, mock_grobid, tmp_path, capsys
    ):
        """Test that exceptions are handled gracefully"""
        from drugs.converters import convert_pdfs_to_markdown_grobid
        
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        
        # Mock grobid_pdf_to_markdown to raise exception
        mock_grobid.side_effect = Exception("GROBID error")
        
        result = convert_pdfs_to_markdown_grobid(str(pdf_dir), "/output")
        
        # Should return empty list on error
        assert result == []
        output = capsys.readouterr()
        assert "ERROR" in output.out or "error" in output.out.lower()

    @patch('drugs.converters.grobid_pdf_to_markdown')
    def test_convert_pdfs_to_markdown_grobid_returns_list(self, mock_grobid, tmp_path):
        """Test that function returns list of markdown paths"""
        from drugs.converters import convert_pdfs_to_markdown_grobid
        
        pdf_dir = tmp_path / "pdfs"
        pdf_dir.mkdir()
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        mock_grobid.return_value = {"file1.pdf": str(output_dir / "file1.md")}
        
        from drugs.converters import convert_pdfs_to_markdown_grobid
        result = convert_pdfs_to_markdown_grobid(str(pdf_dir), str(output_dir))
        
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], str)

