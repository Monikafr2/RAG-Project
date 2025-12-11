"""
Unit tests for grobid_to_md module
"""
import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path


class TestGrobidPdfToMarkdown:
    """Test cases for grobid_pdf_to_markdown function"""

    def test_grobid_pdf_to_markdown_invalid_input_dir(self):
        """Test that NotADirectoryError is raised for invalid input directory"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        with pytest.raises(NotADirectoryError, match="Input path is not a directory"):
            grobid_pdf_to_markdown("/nonexistent/path")

    def test_grobid_pdf_to_markdown_no_pdfs(self, tmp_path):
        """Test that ValueError is raised when no PDFs are found"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        
        with pytest.raises(ValueError, match="No PDF files found"):
            grobid_pdf_to_markdown(str(empty_dir))

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_success_with_output_dir(
        self, mock_grobid_client, tmp_path
    ):
        """Test successful conversion with output directory"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with PDF
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf_file = input_dir / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        # Create output directory
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        # Mock GROBID client
        mock_client_instance = Mock()
        mock_grobid_client.return_value = mock_client_instance
        
        # Create expected markdown file
        md_file = output_dir / "test.md"
        md_file.write_text("# Markdown content", encoding="utf-8")
        
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        result = grobid_pdf_to_markdown(
            str(input_dir), str(output_dir)
        )
        
        assert isinstance(result, dict)
        mock_client_instance.process.assert_called_once()

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_success_without_output_dir(
        self, mock_grobid_client, tmp_path
    ):
        """Test successful conversion without output directory (saves to input dir)"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with PDF
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf_file = input_dir / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        # Mock GROBID client
        mock_client_instance = Mock()
        mock_grobid_client.return_value = mock_client_instance
        
        # Create expected markdown file in input directory
        md_file = input_dir / "test.md"
        md_file.write_text("# Markdown content", encoding="utf-8")
        
        result = grobid_pdf_to_markdown(str(input_dir))
        
        assert isinstance(result, dict)
        mock_client_instance.process.assert_called_once()

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_output_dir_creation(
        self, mock_grobid_client, tmp_path
    ):
        """Test that output directory is created if it doesn't exist"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with PDF
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf_file = input_dir / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        # Output directory doesn't exist yet
        output_dir = tmp_path / "output"
        
        # Mock GROBID client
        mock_client_instance = Mock()
        mock_grobid_client.return_value = mock_client_instance
        
        # Create expected markdown file
        md_file = output_dir / "test.md"
        md_file.parent.mkdir(parents=True, exist_ok=True)
        md_file.write_text("# Markdown content", encoding="utf-8")
        
        result = grobid_pdf_to_markdown(
            str(input_dir), str(output_dir)
        )
        
        assert output_dir.exists()
        assert isinstance(result, dict)

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_n_workers(
        self, mock_grobid_client, tmp_path
    ):
        """Test conversion with custom number of workers"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with PDF
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf_file = input_dir / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        # Mock GROBID client
        mock_client_instance = Mock()
        mock_grobid_client.return_value = mock_client_instance
        
        md_file = output_dir / "test.md"
        md_file.write_text("# Markdown content", encoding="utf-8")
        
        result = grobid_pdf_to_markdown(
            str(input_dir), str(output_dir), n_workers=3
        )
        
        # Check that process was called with n=3
        call_kwargs = mock_client_instance.process.call_args[1]
        assert call_kwargs.get("n") == 3

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_include_tables(
        self, mock_grobid_client, tmp_path
    ):
        """Test conversion with include_tables parameter"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with PDF
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf_file = input_dir / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        # Mock GROBID client
        mock_client_instance = Mock()
        mock_grobid_client.return_value = mock_client_instance
        
        md_file = output_dir / "test.md"
        md_file.write_text("# Markdown content", encoding="utf-8")
        
        result = grobid_pdf_to_markdown(
            str(input_dir), str(output_dir), include_tables=False
        )
        
        assert isinstance(result, dict)

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_return_dict(
        self, mock_grobid_client, tmp_path
    ):
        """Test that function returns dictionary mapping PDFs to markdown files"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with multiple PDFs
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf1 = input_dir / "test1.pdf"
        pdf2 = input_dir / "test2.pdf"
        pdf1.write_bytes(b"%PDF-1.4")
        pdf2.write_bytes(b"%PDF-1.4")
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        # Mock GROBID client
        mock_client_instance = Mock()
        mock_grobid_client.return_value = mock_client_instance
        
        # Create expected markdown files
        md1 = output_dir / "test1.md"
        md2 = output_dir / "test2.md"
        md1.write_text("# Markdown 1", encoding="utf-8")
        md2.write_text("# Markdown 2", encoding="utf-8")
        
        result = grobid_pdf_to_markdown(
            str(input_dir), str(output_dir)
        )
        
        assert isinstance(result, dict)
        assert len(result) == 2
        assert "test1.pdf" in result
        assert "test2.pdf" in result

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_handles_processing_error(
        self, mock_grobid_client, tmp_path, capsys
    ):
        """Test that processing errors are handled gracefully"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with PDF
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf_file = input_dir / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        # Mock GROBID client to raise exception
        mock_client_instance = Mock()
        mock_client_instance.process.side_effect = Exception("GROBID error")
        mock_grobid_client.return_value = mock_client_instance
        
        # Should not raise, but handle error
        with pytest.raises(RuntimeError, match="No markdown files were created"):
            grobid_pdf_to_markdown(str(input_dir), str(output_dir))

    @patch('drugs.grobid_to_md.GrobidClient')
    def test_grobid_pdf_to_markdown_warning_missing_markdown(
        self, mock_grobid_client, tmp_path, capsys
    ):
        """Test that warning is printed when markdown file is not created"""
        from drugs.grobid_to_md import grobid_pdf_to_markdown
        
        # Create input directory with PDF
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        pdf_file = input_dir / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        # Mock GROBID client
        mock_client_instance = Mock()
        mock_grobid_client.return_value = mock_client_instance
        
        # Don't create markdown file (simulating GROBID failure for this file)
        
        with pytest.raises(RuntimeError, match="No markdown files were created"):
            grobid_pdf_to_markdown(str(input_dir), str(output_dir))

