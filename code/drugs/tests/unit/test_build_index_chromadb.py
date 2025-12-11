"""
Unit tests for build_index_chromadb module
"""
import json
import pytest
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from pathlib import Path


class TestSanitizeMetadata:
    """Test cases for sanitize_metadata function"""

    def test_sanitize_metadata_none_values(self):
        """Test that None values are replaced with empty strings"""
        from drugs import build_index_chromadb
        
        metadata = {
            "field1": None,
            "field2": "value",
            "field3": None
        }
        
        result = build_index_chromadb.sanitize_metadata(metadata)
        
        assert result["field1"] == ""
        assert result["field2"] == "value"
        assert result["field3"] == ""

    def test_sanitize_metadata_list_values(self):
        """Test that lists are converted to JSON strings"""
        from drugs import build_index_chromadb
        
        metadata = {
            "list_field": ["item1", "item2", "item3"],
            "string_field": "value"
        }
        
        result = build_index_chromadb.sanitize_metadata(metadata)
        
        assert isinstance(result["list_field"], str)
        assert json.loads(result["list_field"]) == ["item1", "item2", "item3"]
        assert result["string_field"] == "value"

    def test_sanitize_metadata_dict_values(self):
        """Test that dicts are converted to JSON strings"""
        from drugs import build_index_chromadb
        
        metadata = {
            "dict_field": {"key1": "value1", "key2": "value2"},
            "string_field": "value"
        }
        
        result = build_index_chromadb.sanitize_metadata(metadata)
        
        assert isinstance(result["dict_field"], str)
        assert json.loads(result["dict_field"]) == {"key1": "value1", "key2": "value2"}

    def test_sanitize_metadata_string_values(self):
        """Test that string values are preserved"""
        from drugs import build_index_chromadb
        
        metadata = {
            "field1": "value1",
            "field2": "value2"
        }
        
        result = build_index_chromadb.sanitize_metadata(metadata)
        
        assert result["field1"] == "value1"
        assert result["field2"] == "value2"

    def test_sanitize_metadata_mixed(self):
        """Test handling of mixed value types"""
        from drugs import build_index_chromadb
        
        metadata = {
            "none_field": None,
            "string_field": "value",
            "list_field": [1, 2, 3],
            "dict_field": {"key": "value"},
            "int_field": 42
        }
        
        result = build_index_chromadb.sanitize_metadata(metadata)
        
        assert result["none_field"] == ""
        assert result["string_field"] == "value"
        assert isinstance(result["list_field"], str)
        assert isinstance(result["dict_field"], str)
        assert result["int_field"] == 42


class TestIndexLargeScientificArticle:
    """Test cases for index_large_scientific_article function"""

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.chromadbrouter.ChromaOpenRouterEmbedder')
    @patch('drugs.build_index_chromadb.openrouter.OpenRouter')
    @patch('drugs.build_index_chromadb.prompts.PromptTemplate')
    @patch('drugs.build_index_chromadb.md_file_splitter')
    async def test_index_large_scientific_article_success(
        self, mock_splitter, mock_template_class, mock_openrouter_class,
        mock_embedder_class, tmp_path, mock_openrouter_api_key
    ):
        """Test successful indexing of scientific article"""
        from drugs import build_index_chromadb
        
        # Create test markdown file
        md_file = tmp_path / "article.md"
        md_file.write_text("# Article Title\n\nContent here.", encoding="utf-8")
        
        # Mock md_file_splitter
        mock_splitter.split_raw_markdown.return_value = ["Chunk 1", "Chunk 2"]
        
        # Mock PromptTemplate
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test prompt",
            model_name="test-model",
            model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        # Mock OpenRouter
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": json.dumps([
                {
                    "article_title": "Test Article",
                    "section": "Introduction",
                    "content": "Test content",
                    "chunk_id": "chunk-1"
                }
            ])
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        # Mock ChromaOpenRouterEmbedder
        mock_embedder = Mock()
        mock_embedder.add_documents = AsyncMock()
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        result = await build_index_chromadb.index_large_scientific_article(
            str(md_file)
        )
        
        assert "chunks" in result
        assert "indexed_count" in result
        assert "article_title" in result
        assert result["indexed_count"] > 0

    @pytest.mark.asyncio
    async def test_index_large_scientific_article_file_not_found(self):
        """Test handling of missing file"""
        from drugs import build_index_chromadb
        
        with pytest.raises(FileNotFoundError):
            await build_index_chromadb.index_large_scientific_article(
                "/nonexistent/file.md"
            )

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.chromadbrouter.ChromaOpenRouterEmbedder')
    @patch('drugs.build_index_chromadb.openrouter.OpenRouter')
    @patch('drugs.build_index_chromadb.prompts.PromptTemplate')
    @patch('drugs.build_index_chromadb.md_file_splitter')
    async def test_index_large_scientific_article_pre_split(
        self, mock_splitter, mock_template_class, mock_openrouter_class,
        mock_embedder_class, tmp_path, mock_openrouter_api_key
    ):
        """Test pre-splitting functionality"""
        from drugs import build_index_chromadb
        
        md_file = tmp_path / "article.md"
        md_file.write_text("x" * 50000, encoding="utf-8")  # Large file
        
        # Mock splitter to return multiple chunks
        mock_splitter.split_raw_markdown.return_value = ["Chunk 1", "Chunk 2", "Chunk 3"]
        
        # Mock other components
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": json.dumps([{"article_title": "Test", "section": "Intro", "content": "Content", "chunk_id": "1"}])
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_embedder = Mock()
        mock_embedder.add_documents = AsyncMock()
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        result = await build_index_chromadb.index_large_scientific_article(
            str(md_file), max_pre_chunk_size=10000
        )
        
        # Verify splitter was called with custom max_size
        mock_splitter.split_raw_markdown.assert_called()
        call_args = mock_splitter.split_raw_markdown.call_args
        assert call_args[1]["max_size"] == 10000

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.chromadbrouter.ChromaOpenRouterEmbedder')
    @patch('drugs.build_index_chromadb.openrouter.OpenRouter')
    @patch('drugs.build_index_chromadb.prompts.PromptTemplate')
    @patch('drugs.build_index_chromadb.md_file_splitter')
    async def test_index_large_scientific_article_custom_max_size(
        self, mock_splitter, mock_template_class, mock_openrouter_class,
        mock_embedder_class, tmp_path, mock_openrouter_api_key
    ):
        """Test custom chunk size"""
        from drugs import build_index_chromadb
        
        md_file = tmp_path / "article.md"
        md_file.write_text("Content", encoding="utf-8")
        
        mock_splitter.split_raw_markdown.return_value = ["Chunk"]
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": json.dumps([{"article_title": "Test", "section": "Intro", "content": "Content", "chunk_id": "1"}])
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_embedder = Mock()
        mock_embedder.add_documents = AsyncMock()
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        await build_index_chromadb.index_large_scientific_article(
            str(md_file), max_pre_chunk_size=5000
        )
        
        # Verify custom max_size was used
        call_args = mock_splitter.split_raw_markdown.call_args
        assert call_args[1]["max_size"] == 5000

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.chromadbrouter.ChromaOpenRouterEmbedder')
    @patch('drugs.build_index_chromadb.openrouter.OpenRouter')
    @patch('drugs.build_index_chromadb.prompts.PromptTemplate')
    @patch('drugs.build_index_chromadb.md_file_splitter')
    async def test_index_large_scientific_article_collection_name(
        self, mock_splitter, mock_template_class, mock_openrouter_class,
        mock_embedder_class, tmp_path, mock_openrouter_api_key
    ):
        """Test custom collection name"""
        from drugs import build_index_chromadb
        
        md_file = tmp_path / "article.md"
        md_file.write_text("Content", encoding="utf-8")
        
        mock_splitter.split_raw_markdown.return_value = ["Chunk"]
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": json.dumps([{"article_title": "Test", "section": "Intro", "content": "Content", "chunk_id": "1"}])
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_embedder = Mock()
        mock_embedder.add_documents = AsyncMock()
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        await build_index_chromadb.index_large_scientific_article(
            str(md_file), collection_name="custom_collection"
        )
        
        # Verify embedder was created with custom collection name
        mock_embedder_class.assert_called_once()
        call_kwargs = mock_embedder_class.call_args[1]
        assert call_kwargs["collection_name"] == "custom_collection"

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.chromadbrouter.ChromaOpenRouterEmbedder')
    @patch('drugs.build_index_chromadb.openrouter.OpenRouter')
    @patch('drugs.build_index_chromadb.prompts.PromptTemplate')
    @patch('drugs.build_index_chromadb.md_file_splitter')
    async def test_index_large_scientific_article_metadata_sanitization(
        self, mock_splitter, mock_template_class, mock_openrouter_class,
        mock_embedder_class, tmp_path, mock_openrouter_api_key
    ):
        """Test metadata sanitization"""
        from drugs import build_index_chromadb
        
        md_file = tmp_path / "article.md"
        md_file.write_text("Content", encoding="utf-8")
        
        mock_splitter.split_raw_markdown.return_value = ["Chunk"]
        
        mock_template = Mock()
        mock_template.fill.return_value = Mock(
            prompt="Test", model_name="test", model_params={}
        )
        mock_template_class.template_from_file.return_value = mock_template
        
        mock_openrouter = Mock()
        mock_openrouter.send = AsyncMock(return_value={
            "text": json.dumps([{
                "article_title": "Test",
                "section": "Intro",
                "content": "Content",
                "chunk_id": "1",
                "diseases": ["disease1", "disease2"]  # List that needs sanitization
            }])
        })
        mock_openrouter_class.return_value = mock_openrouter
        
        mock_embedder = Mock()
        mock_embedder.add_documents = AsyncMock()
        mock_embedder.get_cost_summary.return_value = {"total": 0.001}
        mock_embedder_class.return_value = mock_embedder
        
        await build_index_chromadb.index_large_scientific_article(str(md_file))
        
        # Verify add_documents was called
        mock_embedder.add_documents.assert_called_once()
        call_kwargs = mock_embedder.add_documents.call_args[1]
        metadatas = call_kwargs["metadatas"]
        
        # Verify metadata was sanitized (lists converted to strings)
        assert isinstance(metadatas[0].get("diseases"), str)


class TestIndexMultipleLargeArticles:
    """Test cases for index_multiple_large_articles function"""

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.index_large_scientific_article')
    async def test_index_multiple_large_articles_success(
        self, mock_index_article, tmp_path
    ):
        """Test successful indexing of multiple articles"""
        from drugs import build_index_chromadb
        
        # Create directory with markdown files
        md_dir = tmp_path / "articles"
        md_dir.mkdir()
        md1 = md_dir / "article1.md"
        md2 = md_dir / "article2.md"
        md1.write_text("# Article 1", encoding="utf-8")
        md2.write_text("# Article 2", encoding="utf-8")
        
        # Mock index_large_scientific_article
        mock_index_article.side_effect = [
            {
                "chunks": [],
                "indexed_count": 10,
                "article_title": "Article 1",
                "sections": ["Intro"]
            },
            {
                "chunks": [],
                "indexed_count": 15,
                "article_title": "Article 2",
                "sections": ["Intro", "Methods"]
            }
        ]
        
        results = await build_index_chromadb.index_multiple_large_articles(
            str(md_dir)
        )
        
        assert len(results) == 2
        assert all(r["status"] == "success" for r in results)
        assert sum(r["chunks"] for r in results) == 25

    @pytest.mark.asyncio
    async def test_index_multiple_large_articles_empty_directory(self, tmp_path):
        """Test handling of empty directory"""
        from drugs import build_index_chromadb
        
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        
        # Empty directory should return empty results, not raise error
        results = await build_index_chromadb.index_multiple_large_articles(str(empty_dir))
        assert len(results) == 0

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.index_large_scientific_article')
    async def test_index_multiple_large_articles_partial_failure(
        self, mock_index_article, tmp_path
    ):
        """Test that function continues on individual errors"""
        from drugs import build_index_chromadb
        
        md_dir = tmp_path / "articles"
        md_dir.mkdir()
        md1 = md_dir / "article1.md"
        md2 = md_dir / "article2.md"
        md1.write_text("# Article 1", encoding="utf-8")
        md2.write_text("# Article 2", encoding="utf-8")
        
        # First succeeds, second fails
        mock_index_article.side_effect = [
            {
                "chunks": [],
                "indexed_count": 10,
                "article_title": "Article 1",
                "sections": ["Intro"]
            },
            Exception("Processing error")
        ]
        
        results = await build_index_chromadb.index_multiple_large_articles(
            str(md_dir)
        )
        
        assert len(results) == 2
        assert results[0]["status"] == "success"
        assert results[1]["status"] == "error"

    @pytest.mark.asyncio
    @patch('drugs.build_index_chromadb.index_large_scientific_article')
    async def test_index_multiple_large_articles_progress_tracking(
        self, mock_index_article, tmp_path, capsys
    ):
        """Test progress tracking"""
        from drugs import build_index_chromadb
        
        md_dir = tmp_path / "articles"
        md_dir.mkdir()
        md1 = md_dir / "article1.md"
        md2 = md_dir / "article2.md"
        md1.write_text("# Article 1", encoding="utf-8")
        md2.write_text("# Article 2", encoding="utf-8")
        
        mock_index_article.side_effect = [
            {
                "chunks": [],
                "indexed_count": 10,
                "article_title": "Article 1",
                "sections": ["Intro"]
            },
            {
                "chunks": [],
                "indexed_count": 15,
                "article_title": "Article 2",
                "sections": ["Intro"]
            }
        ]
        
        results = await build_index_chromadb.index_multiple_large_articles(
            str(md_dir)
        )
        
        output = capsys.readouterr()
        # Check that progress information is printed
        assert "Processing" in output.out or "Found" in output.out

