"""
Unit tests for pdf2md module
"""
import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from drugs.pdf2md import pdf_to_markdown_with_tables


class TestPDFToMarkdown:
    """Test cases for pdf_to_markdown_with_tables function"""

    def test_pdf_to_markdown_file_not_found(self, temp_dir):
        """Test that FileNotFoundError is raised for non-existent file"""
        non_existent_path = os.path.join(temp_dir, "non_existent.pdf")
        
        with pytest.raises(FileNotFoundError, match="Input file not found"):
            pdf_to_markdown_with_tables(non_existent_path)

    def test_pdf_to_markdown_invalid_file_format(self, temp_dir):
        """Test that ValueError is raised for non-PDF files"""
        # Create a non-PDF file
        text_file = os.path.join(temp_dir, "test.txt")
        with open(text_file, "w") as f:
            f.write("This is not a PDF")
        
        with pytest.raises(ValueError, match="Unsupported input file format"):
            pdf_to_markdown_with_tables(text_file)
        
        # Test with .doc extension
        doc_file = os.path.join(temp_dir, "test.doc")
        with open(doc_file, "w") as f:
            f.write("Word document")
        
        with pytest.raises(ValueError, match="Unsupported input file format"):
            pdf_to_markdown_with_tables(doc_file)

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    def test_pdf_to_markdown_invalid_output_path(self, mock_isfile, temp_dir, sample_pdf_path):
        """Test that ValueError is raised if output_path is not a directory"""
        # Note: sample_pdf_path is mocked, so we can test even without a real PDF
        
        # Create a file instead of directory
        file_path = os.path.join(temp_dir, "output_file")
        with open(file_path, "w") as f:
            f.write("not a directory")
        
        with pytest.raises(ValueError, match="Output path is not a directory"):
            pdf_to_markdown_with_tables(sample_pdf_path, output_path=file_path)

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_with_tables_success(self, mock_tqdm, mock_camelot, mock_fitz, 
                                                   mock_isfile, sample_pdf_path, temp_output_dir):
        """Test successful PDF to markdown conversion"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        # Mock PDF document
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = [
            (0, 100, 100, 150, "Test text block", 0, 0, 0, 0)
        ]
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        
        # Mock Camelot tables
        mock_table = MagicMock()
        mock_table.parsing_report = {"page": 1}
        mock_table._bbox = (0, 0, 100, 50)
        mock_table.df.to_markdown.return_value = "|col1|col2|\n|---|---|"
        mock_camelot.return_value = [mock_table]
        
        # Mock tqdm
        mock_tqdm.return_value = [mock_page]
        
        result_md, output_path = pdf_to_markdown_with_tables(
            sample_pdf_path,
            output_path=temp_output_dir
        )
        
        assert isinstance(result_md, str)
        assert output_path is not None
        assert os.path.exists(output_path)
        assert output_path.endswith(".md")

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_separate_pages(self, mock_tqdm, mock_camelot, mock_fitz, 
                                            mock_isfile, sample_pdf_path, temp_output_dir):
        """Test page separator when separate_pages=True"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        # Mock multiple pages
        mock_doc = MagicMock()
        mock_page1 = MagicMock()
        mock_page1.get_text.return_value = [
            (0, 100, 100, 150, "Page 1 text", 0, 0, 0, 0)
        ]
        mock_page2 = MagicMock()
        mock_page2.get_text.return_value = [
            (0, 100, 100, 150, "Page 2 text", 0, 0, 0, 0)
        ]
        mock_doc.__iter__.return_value = [mock_page1, mock_page2]
        mock_fitz.return_value = mock_doc
        
        mock_camelot.return_value = []
        mock_tqdm.return_value = [mock_page1, mock_page2]
        
        result_md, _ = pdf_to_markdown_with_tables(
            sample_pdf_path,
            output_path=temp_output_dir,
            separate_pages=True
        )
        
        assert "---" in result_md

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_table_extraction(self, mock_tqdm, mock_camelot, mock_fitz, 
                                              mock_isfile, sample_pdf_path):
        """Test that tables are extracted and converted to markdown"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = [
            (0, 100, 100, 150, "Text before table", 0, 0, 0, 0)
        ]
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        
        # Mock table close to text (distance < 50)
        mock_table = MagicMock()
        mock_table.parsing_report = {"page": 1}
        mock_table._bbox = (0, 95, 100, 145)  # Close to text block at y0=100
        mock_table.df.to_markdown.return_value = "|Header1|Header2|\n|---|---|\n|Data1|Data2|"
        mock_camelot.return_value = [mock_table]
        
        mock_tqdm.return_value = [mock_page]
        
        result_md, _ = pdf_to_markdown_with_tables(sample_pdf_path)
        
        assert "|Header1|Header2|" in result_md

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_orphan_tables(self, mock_tqdm, mock_camelot, mock_fitz, 
                                           mock_isfile, sample_pdf_path):
        """Test handling of orphan tables (not associated with text blocks)"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = []
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        
        # Mock orphan table (far from any text)
        mock_table = MagicMock()
        mock_table.parsing_report = {"page": 1}
        mock_table._bbox = (0, 0, 100, 50)
        mock_table.df.to_markdown.return_value = "|Orphan|Table|"
        mock_camelot.return_value = [mock_table]
        
        mock_tqdm.return_value = [mock_page]
        
        result_md, _ = pdf_to_markdown_with_tables(sample_pdf_path)
        
        assert "|Orphan|Table|" in result_md

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_empty_pages(self, mock_tqdm, mock_camelot, mock_fitz, 
                                         mock_isfile, sample_pdf_path):
        """Test handling of empty pages"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = []  # Empty page
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        
        mock_camelot.return_value = []
        mock_tqdm.return_value = [mock_page]
        
        result_md, _ = pdf_to_markdown_with_tables(sample_pdf_path)
        
        # Should handle empty pages gracefully
        assert isinstance(result_md, str)

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_no_output_path(self, mock_tqdm, mock_camelot, mock_fitz, 
                                            mock_isfile, sample_pdf_path):
        """Test conversion without output path"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = [
            (0, 100, 100, 150, "Test text", 0, 0, 0, 0)
        ]
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        
        mock_camelot.return_value = []
        mock_tqdm.return_value = [mock_page]
        
        result_md, output_path = pdf_to_markdown_with_tables(sample_pdf_path)
        
        assert isinstance(result_md, str)
        assert output_path is None

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_table_with_image_bbox(self, mock_tqdm, mock_camelot, mock_fitz, 
                                                    mock_isfile, sample_pdf_path):
        """Test table extraction using _image_bbox when _bbox is not available"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = [
            (0, 100, 100, 150, "Text", 0, 0, 0, 0)
        ]
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        
        # Mock table with _image_bbox but no _bbox
        mock_table = MagicMock()
        mock_table.parsing_report = {"page": 1}
        del mock_table._bbox  # Remove _bbox attribute
        mock_table._image_bbox = (0, 95, 100, 145)
        mock_table.df.to_markdown.return_value = "|Image|Bbox|"
        mock_camelot.return_value = [mock_table]
        
        mock_tqdm.return_value = [mock_page]
        
        result_md, _ = pdf_to_markdown_with_tables(sample_pdf_path)
        
        assert isinstance(result_md, str)

    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_table_no_bbox(self, mock_tqdm, mock_camelot, mock_fitz, 
                                           mock_isfile, sample_pdf_path):
        """Test table extraction when table has no bbox attributes"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = [
            (0, 100, 100, 150, "Text", 0, 0, 0, 0)
        ]
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        
        # Mock table without bbox
        mock_table = MagicMock()
        mock_table.parsing_report = {"page": 1}
        if hasattr(mock_table, '_bbox'):
            delattr(mock_table, '_bbox')
        if hasattr(mock_table, '_image_bbox'):
            delattr(mock_table, '_image_bbox')
        mock_table.df.to_markdown.return_value = "|No|Bbox|"
        mock_camelot.return_value = [mock_table]
        
        mock_tqdm.return_value = [mock_page]
        
        result_md, _ = pdf_to_markdown_with_tables(sample_pdf_path)
        
        # Should handle gracefully with default bbox (0, 0, 0, 0)
        assert isinstance(result_md, str)

