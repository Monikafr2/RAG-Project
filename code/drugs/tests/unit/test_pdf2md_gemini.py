"""
Unit tests for pdf2md_gemini module
"""
import os
import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import base64


class TestEncodePdfToDataUrl:
    """Test cases for encode_pdf_to_data_url function"""

    def test_encode_pdf_to_data_url_success(self, tmp_path):
        """Test successful PDF encoding to data URL"""
        from drugs.pdf2md_gemini import encode_pdf_to_data_url
        
        # Create a test PDF file
        pdf_path = tmp_path / "test.pdf"
        pdf_content = b"%PDF-1.4\nTest PDF content"
        pdf_path.write_bytes(pdf_content)
        
        data_url = encode_pdf_to_data_url(pdf_path)
        
        assert data_url.startswith("data:application/pdf;base64,")
        encoded_content = base64.b64decode(data_url.split(",")[1])
        assert encoded_content == pdf_content

    def test_encode_pdf_to_data_url_file_not_found(self):
        """Test that FileNotFoundError is raised for non-existent file"""
        from drugs.pdf2md_gemini import encode_pdf_to_data_url
        
        non_existent = Path("/nonexistent/file.pdf")
        
        with pytest.raises(FileNotFoundError):
            encode_pdf_to_data_url(non_existent)


class TestBuildPayload:
    """Test cases for build_payload function"""

    def test_build_payload_success(self):
        """Test successful payload building"""
        from drugs.pdf2md_gemini import build_payload
        
        data_url = "data:application/pdf;base64,test"
        prompt = "Convert to markdown"
        model = "google/gemini-3-pro-preview"
        pdf_engine = "native"
        
        payload = build_payload(data_url, prompt, model, pdf_engine)
        
        assert payload["model"] == model
        assert len(payload["messages"]) == 1
        assert payload["messages"][0]["role"] == "user"
        assert len(payload["messages"][0]["content"]) == 2
        assert payload["plugins"][0]["id"] == "file-parser"
        assert payload["plugins"][0]["pdf"]["engine"] == pdf_engine

    def test_build_payload_custom_engine(self):
        """Test payload building with custom PDF engine"""
        from drugs.pdf2md_gemini import build_payload
        
        payload = build_payload(
            "data:application/pdf;base64,test",
            "Prompt",
            "google/gemini-3-pro-preview",
            "custom-engine"
        )
        
        assert payload["plugins"][0]["pdf"]["engine"] == "custom-engine"


class TestCallOpenRouter:
    """Test cases for call_openrouter function"""

    @patch('drugs.pdf2md_gemini.requests.post')
    def test_call_openrouter_success(self, mock_post):
        """Test successful OpenRouter API call"""
        from drugs.pdf2md_gemini import call_openrouter as call_openrouter_func
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Markdown content"}}]
        }
        mock_post.return_value = mock_response
        
        result = call_openrouter_func("test-key", {"model": "test"})
        
        assert result == "Markdown content"
        mock_post.assert_called_once()

    @patch('drugs.pdf2md_gemini.requests.post')
    def test_call_openrouter_api_error(self, mock_post):
        """Test handling of API errors"""
        from drugs.pdf2md_gemini import call_openrouter
        
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_post.return_value = mock_response
        
        with pytest.raises(RuntimeError, match="OpenRouter API error"):
            call_openrouter("test-key", {"model": "test"})

    @patch('drugs.pdf2md_gemini.requests.post')
    def test_call_openrouter_unexpected_response(self, mock_post):
        """Test handling of unexpected API response format"""
        from drugs.pdf2md_gemini import call_openrouter
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"invalid": "response"}
        mock_post.return_value = mock_response
        
        with pytest.raises(RuntimeError, match="Unexpected API response"):
            call_openrouter("test-key", {"model": "test"})

    @patch('drugs.pdf2md_gemini.requests.post')
    def test_call_openrouter_list_content(self, mock_post):
        """Test handling of list content in response"""
        from drugs.pdf2md_gemini import call_openrouter as call_openrouter_func
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{
                "message": {
                    "content": [
                        {"type": "text", "text": "Part 1"},
                        {"type": "text", "text": "Part 2"}
                    ]
                }
            }]
        }
        mock_post.return_value = mock_response
        
        result = call_openrouter_func("test-key", {"model": "test"})
        
        assert "Part 1" in result
        assert "Part 2" in result


class TestGatherPdfFiles:
    """Test cases for gather_pdf_files function"""

    def test_gather_pdf_files_single_file(self, tmp_path):
        """Test gathering single PDF file"""
        from drugs.pdf2md_gemini import gather_pdf_files
        
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        
        result = gather_pdf_files(pdf_file)
        
        assert len(result) == 1
        assert result[0] == pdf_file

    def test_gather_pdf_files_invalid_extension(self, tmp_path):
        """Test that ValueError is raised for non-PDF file"""
        from drugs.pdf2md_gemini import gather_pdf_files
        
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Not a PDF")
        
        with pytest.raises(ValueError, match="does not have .pdf extension"):
            gather_pdf_files(txt_file)

    def test_gather_pdf_files_directory(self, tmp_path):
        """Test gathering PDFs from directory"""
        from drugs.pdf2md_gemini import gather_pdf_files
        
        # Create subdirectory with PDFs
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        pdf1 = subdir / "file1.pdf"
        pdf2 = subdir / "file2.pdf"
        pdf1.write_bytes(b"%PDF-1.4")
        pdf2.write_bytes(b"%PDF-1.4")
        
        result = gather_pdf_files(tmp_path)
        
        assert len(result) >= 2
        assert all(p.suffix.lower() == ".pdf" for p in result)

    def test_gather_pdf_files_empty_directory(self, tmp_path):
        """Test that ValueError is raised for empty directory"""
        from drugs.pdf2md_gemini import gather_pdf_files
        
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        
        with pytest.raises(ValueError, match="No PDF files found"):
            gather_pdf_files(empty_dir)

    def test_gather_pdf_files_nonexistent_path(self):
        """Test that ValueError is raised for non-existent path"""
        from drugs.pdf2md_gemini import gather_pdf_files
        
        nonexistent = Path("/nonexistent/path")
        
        with pytest.raises(ValueError, match="does not exist"):
            gather_pdf_files(nonexistent)


class TestConvertPdfToMarkdown:
    """Test cases for convert_pdf_to_markdown function"""

    @patch('drugs.pdf2md_gemini.call_openrouter')
    @patch('drugs.pdf2md_gemini.build_payload')
    @patch('drugs.pdf2md_gemini.encode_pdf_to_data_url')
    def test_convert_pdf_to_markdown_success(
        self, mock_encode, mock_build, mock_call, tmp_path
    ):
        """Test successful PDF to markdown conversion"""
        from drugs.pdf2md_gemini import convert_pdf_to_markdown as convert_func
        
        pdf_path = tmp_path / "test.pdf"
        output_path = tmp_path / "test.md"
        pdf_path.write_bytes(b"%PDF-1.4")
        
        mock_encode.return_value = "data:application/pdf;base64,test"
        mock_build.return_value = {"model": "test"}
        mock_call.return_value = "# Markdown Content"
        
        convert_func(
            pdf_path, output_path, "api-key", "Prompt", "model", "engine", False
        )
        
        assert output_path.exists()
        assert output_path.read_text(encoding="utf-8") == "# Markdown Content"
        mock_encode.assert_called_once_with(pdf_path)
        mock_call.assert_called_once()

    @patch('drugs.pdf2md_gemini.encode_pdf_to_data_url')
    def test_convert_pdf_to_markdown_skip_existing(
        self, mock_encode, tmp_path
    ):
        """Test that existing files are skipped when overwrite=False"""
        from drugs.pdf2md_gemini import convert_pdf_to_markdown as convert_func
        
        pdf_path = tmp_path / "test.pdf"
        output_path = tmp_path / "test.md"
        pdf_path.write_bytes(b"%PDF-1.4")
        output_path.write_text("Existing content", encoding="utf-8")
        
        convert_func(
            pdf_path, output_path, "api-key", "Prompt", "model", "engine", False
        )
        
        # Should not be called since file exists
        mock_encode.assert_not_called()
        assert output_path.read_text(encoding="utf-8") == "Existing content"

    @patch('drugs.pdf2md_gemini.call_openrouter')
    @patch('drugs.pdf2md_gemini.build_payload')
    @patch('drugs.pdf2md_gemini.encode_pdf_to_data_url')
    def test_convert_pdf_to_markdown_overwrite(
        self, mock_encode, mock_build, mock_call, tmp_path
    ):
        """Test that existing files are overwritten when overwrite=True"""
        from drugs.pdf2md_gemini import convert_pdf_to_markdown as convert_func
        
        pdf_path = tmp_path / "test.pdf"
        output_path = tmp_path / "test.md"
        pdf_path.write_bytes(b"%PDF-1.4")
        output_path.write_text("Old content", encoding="utf-8")
        
        mock_encode.return_value = "data:application/pdf;base64,test"
        mock_build.return_value = {"model": "test"}
        mock_call.return_value = "New content"
        
        convert_func(
            pdf_path, output_path, "api-key", "Prompt", "model", "engine", True
        )
        
        assert output_path.read_text(encoding="utf-8") == "New content"


class TestRunCli:
    """Test cases for run_cli function"""

    @patch('drugs.pdf2md_gemini.convert_pdf_to_markdown')
    @patch('drugs.pdf2md_gemini.gather_pdf_files')
    def test_run_cli_success(self, mock_gather, mock_convert, tmp_path, monkeypatch):
        """Test successful CLI execution"""
        from drugs.pdf2md_gemini import run_cli as run_cli_func
        
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        mock_gather.return_value = [pdf_file]
        
        args = Mock()
        args.input = str(tmp_path)
        args.output_dir = str(output_dir)
        args.prompt = "Convert to markdown"
        args.model = "google/gemini-3-pro-preview"
        args.engine = "native"
        args.overwrite = False
        
        run_cli_func(args)
        
        mock_gather.assert_called_once()
        mock_convert.assert_called_once()

    def test_run_cli_missing_api_key(self, monkeypatch):
        """Test that EnvironmentError is raised when API key is missing"""
        from drugs.pdf2md_gemini import run_cli as run_cli_func
        
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        
        args = Mock()
        args.input = "/test"
        args.output_dir = "/output"
        
        with pytest.raises(EnvironmentError, match="OPENROUTER_API_KEY"):
            run_cli_func(args)

    @patch('drugs.pdf2md_gemini.convert_pdf_to_markdown')
    @patch('drugs.pdf2md_gemini.gather_pdf_files')
    def test_run_cli_handles_errors(
        self, mock_gather, mock_convert, tmp_path, monkeypatch, capsys
    ):
        """Test that errors are handled gracefully"""
        from drugs.pdf2md_gemini import run_cli as run_cli_func
        
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4")
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        
        mock_gather.return_value = [pdf_file]
        mock_convert.side_effect = Exception("Conversion error")
        
        args = Mock()
        args.input = str(tmp_path)
        args.output_dir = str(output_dir)
        args.prompt = "Convert"
        args.model = "test"
        args.engine = "native"
        args.overwrite = False
        
        # Should not raise, but handle error gracefully
        run_cli_func(args)
        
        output = capsys.readouterr()
        assert "ERROR" in output.out or "error" in output.out.lower()


class TestParseArgs:
    """Test cases for parse_args function"""

    def test_parse_args_defaults(self):
        """Test argument parsing with defaults"""
        from drugs.pdf2md_gemini import parse_args
        
        args = parse_args(["input.pdf"])
        
        assert args.input == "input.pdf"
        assert args.output_dir == "./markdown"
        assert args.model == "google/gemini-3-pro-preview"
        assert args.engine == "native"
        assert args.overwrite is False

    def test_parse_args_custom_values(self):
        """Test argument parsing with custom values"""
        from drugs.pdf2md_gemini import parse_args
        
        args = parse_args([
            "input.pdf",
            "-o", "/custom/output",
            "--model", "custom-model",
            "--prompt", "Custom prompt",
            "--engine", "custom-engine",
            "--overwrite"
        ])
        
        assert args.output_dir == "/custom/output"
        assert args.model == "custom-model"
        assert args.prompt == "Custom prompt"
        assert args.engine == "custom-engine"
        assert args.overwrite is True

