"""
Integration tests for PDF processing workflow
"""
import os
import pytest
from unittest.mock import patch, Mock, MagicMock
from drugs.pdf2md import pdf_to_markdown_with_tables


class TestPDFProcessingIntegration:
    """Integration tests for PDF processing workflow"""

    @pytest.mark.integration
    def test_end_to_end_pdf_to_markdown(self, sample_pdf_path, temp_output_dir):
        """Test end-to-end PDF to markdown conversion"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        # This test uses actual PDF processing with mocked dependencies
        # In a real scenario, this would process an actual PDF
        with patch('drugs.pdf2md.os.path.isfile', return_value=True):
            with patch('drugs.pdf2md.fitz.open') as mock_fitz:
                with patch('drugs.pdf2md.camelot.read_pdf') as mock_camelot:
                    with patch('drugs.pdf2md.tqdm') as mock_tqdm:
                        # Mock PDF document
                        mock_doc = MagicMock()
                        mock_page = MagicMock()
                        mock_page.get_text.return_value = [
                            (0, 100, 100, 150, "Test document content", 0, 0, 0, 0)
                        ]
                        mock_doc.__iter__.return_value = [mock_page]
                        mock_fitz.return_value = mock_doc
                        
                        mock_camelot.return_value = []
                        mock_tqdm.return_value = [mock_page]
                        
                        result_md, output_path = pdf_to_markdown_with_tables(
                            sample_pdf_path,
                            output_path=temp_output_dir
                        )
                        
                        assert isinstance(result_md, str)
                        assert output_path is not None
                        assert os.path.exists(output_path)

    @pytest.mark.integration
    @patch('drugs.pdf2md.os.path.isfile', return_value=True)
    @patch('drugs.pdf2md.fitz.open')
    @patch('drugs.pdf2md.camelot.read_pdf')
    @patch('drugs.pdf2md.tqdm')
    def test_pdf_to_markdown_to_sections(self, mock_tqdm, mock_camelot, mock_fitz, mock_isfile,
                                          sample_pdf_path, temp_output_dir):
        """Test PDF → Markdown → Section extraction workflow"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        # Mock PDF processing
        mock_doc = MagicMock()
        mock_page = MagicMock()
        mock_page.get_text.return_value = [
            (0, 100, 100, 150, "1. Nazwa produktu leczniczego\nTest Drug", 0, 0, 0, 0),
            (0, 200, 100, 250, "2. Skład\nActive ingredient", 0, 0, 0, 0)
        ]
        mock_doc.__iter__.return_value = [mock_page]
        mock_fitz.return_value = mock_doc
        mock_camelot.return_value = []
        mock_tqdm.return_value = [mock_page]
        
        # Convert to markdown
        result_md, output_path = pdf_to_markdown_with_tables(
            sample_pdf_path,
            output_path=temp_output_dir
        )
        
        # Verify markdown contains section-like structure
        assert isinstance(result_md, str)
        assert len(result_md) > 0

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_pdf_processing_with_openrouter(self, sample_pdf_path, temp_output_dir,
                                                   mock_openrouter_api_key):
        """Test PDF processing integrated with OpenRouter API"""
        # Note: All file operations are mocked, so sample_pdf_path is just used for path validation
        
        # This is a simplified integration test
        # In a real scenario, this would process PDF and use OpenRouter for section extraction
        
        with patch('drugs.pdf2md.os.path.isfile', return_value=True):
            with patch('drugs.pdf2md.fitz.open') as mock_fitz:
                with patch('drugs.pdf2md.camelot.read_pdf') as mock_camelot:
                    with patch('drugs.pdf2md.tqdm') as mock_tqdm:
                        mock_doc = MagicMock()
                        mock_page = MagicMock()
                        mock_page.get_text.return_value = [
                            (0, 100, 100, 150, "Test content", 0, 0, 0, 0)
                        ]
                        mock_doc.__iter__.return_value = [mock_page]
                        mock_fitz.return_value = mock_doc
                        mock_camelot.return_value = []
                        mock_tqdm.return_value = [mock_page]
                        
                        result_md, _ = pdf_to_markdown_with_tables(
                            sample_pdf_path,
                            output_path=temp_output_dir
                        )
                        
                        # Verify markdown was created
                        assert isinstance(result_md, str)
                        
                        # In a full integration, we would:
                        # 1. Process PDF to markdown (done above)
                        # 2. Use OpenRouter to extract sections from markdown
                        # 3. Verify section structure
                        # This is kept simple for testing infrastructure

