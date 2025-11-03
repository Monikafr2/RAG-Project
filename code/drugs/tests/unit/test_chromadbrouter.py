"""
Unit tests for chromadbrouter module
"""
import os
import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from drugs.chromadbrouter import ChromaOpenRouterEmbedder


class TestChromaOpenRouterEmbedder:
    """Test cases for ChromaOpenRouterEmbedder class"""

    @pytest.mark.asyncio
    async def test_init_with_persist_directory(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test initialization with persistent storage"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter:
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.name = "test_collection"
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(
                    collection_name="test_collection",
                    persist_directory=temp_chroma_dir
                )
                
                assert embedder.collection is not None
                assert embedder.cost_summary["embeddings"] == 0.0
                assert embedder.cost_summary["queries"] == 0.0

    @pytest.mark.asyncio
    async def test_init_without_persist(self, mock_openrouter_api_key):
        """Test initialization without persistent storage"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter:
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.name = "test_collection"
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(
                    collection_name="test_collection",
                    persist_directory=None
                )
                
                assert embedder.collection is not None

    @pytest.mark.asyncio
    async def test_update_cost(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test cost update"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                embedder._update_cost(0.001, "embeddings")
                assert embedder.cost_summary["embeddings"] == 0.001
                assert embedder.cost_summary["total"] == 0.001
                
                embedder._update_cost(0.002, "queries")
                assert embedder.cost_summary["queries"] == 0.002
                assert embedder.cost_summary["total"] == 0.003

    @pytest.mark.asyncio
    async def test_update_cost_invalid_bucket(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test that ValueError is raised for invalid cost bucket"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                with pytest.raises(ValueError, match="Unknown cost bucket"):
                    embedder._update_cost(0.001, "invalid_bucket")

    @pytest.mark.asyncio
    async def test_update_cost_zero_or_negative(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test that zero or negative costs are ignored"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                initial_total = embedder.cost_summary["total"]
                
                embedder._update_cost(0.0, "embeddings")
                assert embedder.cost_summary["total"] == initial_total
                
                embedder._update_cost(-0.001, "embeddings")
                assert embedder.cost_summary["total"] == initial_total

    @pytest.mark.asyncio
    async def test_get_cost_summary(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test cost summary retrieval"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                embedder._update_cost(0.001, "embeddings")
                embedder._update_cost(0.002, "queries")
                
                summary = embedder.get_cost_summary()
                
                assert summary["embeddings"] == 0.001
                assert summary["queries"] == 0.002
                assert summary["total"] == 0.003
                assert isinstance(summary, dict)

    @pytest.mark.asyncio
    async def test_embed_text_success(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test successful text embedding"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                result = await embedder.embed_text("Test text")
                
                assert result["embedding"] is not None
                assert len(result["embedding"]) == 1536
                assert result["cost"] == 0.001
                assert embedder.cost_summary["embeddings"] == 0.001

    @pytest.mark.asyncio
    async def test_embed_text_failure(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test handling of embedding failures"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            mock_client.embed = AsyncMock(return_value={
                "embedding": None,
                "usage": {},
                "cost": 0.0
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                with pytest.raises(ValueError, match="Failed to generate embedding"):
                    await embedder.embed_text("Test text")

    @pytest.mark.asyncio
    async def test_add_documents_success(self, temp_chroma_dir, mock_openrouter_api_key, sample_documents):
        """Test successful document addition"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.add = Mock()
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client, not the class
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                ids = [f"doc_{i}" for i in range(len(sample_documents))]
                await embedder.add_documents(sample_documents, ids)
                
                # Verify that add was called
                assert mock_collection.add.called
                # Get call arguments - Mock.call_args is a tuple (args, kwargs)
                call_args = mock_collection.add.call_args
                if call_args:
                    args, kwargs = call_args if len(call_args) == 2 else (call_args[0], {})
                    # Verify documents and ids were passed (either as kwargs or args)
                    if kwargs:
                        assert "documents" in kwargs or "ids" in kwargs or "embeddings" in kwargs
                    # If passed as positional args, check first few
                    if args:
                        assert len(args) > 0  # At least documents should be passed

    @pytest.mark.asyncio
    async def test_add_documents_with_metadata(self, temp_chroma_dir, mock_openrouter_api_key, sample_documents):
        """Test document addition with metadata"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.add = Mock()
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                ids = [f"doc_{i}" for i in range(len(sample_documents))]
                metadatas = [{"source": f"test_{i}"} for i in range(len(sample_documents))]
                
                await embedder.add_documents(sample_documents, ids, metadatas=metadatas)
                
                # Verify metadatas were passed
                assert mock_collection.add.called
                call_args = mock_collection.add.call_args
                if call_args and len(call_args) == 2:
                    args, kwargs = call_args
                    if kwargs:
                        # Metadatas should be in kwargs
                        assert "metadatas" in kwargs
                        assert kwargs.get("metadatas") == metadatas

    @pytest.mark.asyncio
    async def test_add_documents_length_mismatch_docs_metadata(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test error when docs and metadatas lengths don't match"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                docs = ["doc1", "doc2"]
                ids = ["id1", "id2"]
                metadatas = [{"meta": 1}]  # Only one metadata
                
                with pytest.raises(ValueError, match="Lengths of docs and metadatas must match"):
                    await embedder.add_documents(docs, ids, metadatas=metadatas)

    @pytest.mark.asyncio
    async def test_add_documents_length_mismatch_docs_ids(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test error when docs and ids lengths don't match"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                docs = ["doc1", "doc2"]
                ids = ["id1"]  # Only one id
                
                with pytest.raises(ValueError, match="Lengths of docs and ids must match"):
                    await embedder.add_documents(docs, ids)

    @pytest.mark.asyncio
    async def test_query_with_text(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test query with query text"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                query_result = {
                    "ids": [["id1", "id2"]],
                    "documents": [["doc1", "doc2"]],
                    "metadatas": [[{"meta": 1}, {"meta": 2}]],
                    "distances": [[0.1, 0.2]]
                }
                mock_collection.query = Mock(return_value=query_result)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                result = await embedder.query("Test query")
                
                assert result["ids"] == ["id1", "id2"]
                assert result["documents"] == ["doc1", "doc2"]
                assert result["query_embedding"] is not None
                assert "cost" in result

    @pytest.mark.asyncio
    async def test_query_without_text(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test query without query text"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                query_result = {
                    "ids": [["id1"]],
                    "documents": [["doc1"]],
                    "metadatas": [[{"meta": 1}]],
                    "distances": [[0.1]]
                }
                mock_collection.query = Mock(return_value=query_result)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                result = await embedder.query(query_text=None, n_results=1)
                
                assert result["ids"] == ["id1"]
                assert result["query_embedding"] is None

    @pytest.mark.asyncio
    async def test_query_distance_threshold(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test query with distance threshold filtering"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                query_result = {
                    "ids": [["id1", "id2", "id3"]],
                    "documents": [["doc1", "doc2", "doc3"]],
                    "metadatas": [[{"meta": 1}, {"meta": 2}, {"meta": 3}]],
                    "distances": [[0.05, 0.15, 0.25]]  # Only first two below threshold 0.2
                }
                mock_collection.query = Mock(return_value=query_result)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                result = await embedder.query(
                    "Test query",
                    distance_threshold=0.2
                )
                
                assert len(result["ids"]) == 2
                assert result["ids"] == ["id1", "id2"]
                assert len(result["pruned_ids"]) == 1

    @pytest.mark.asyncio
    async def test_query_prune_irrelevant(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test query with pruning irrelevant documents"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                query_result = {
                    "ids": [["id1", "id2"]],
                    "documents": [["doc1", "doc2"]],
                    "metadatas": [[{"meta": 1}, {"meta": 2}]],
                    "distances": [[0.1, 0.3]]
                }
                mock_collection.query = Mock(return_value=query_result)
                mock_collection.delete = Mock()
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                result = await embedder.query(
                    "Test query",
                    distance_threshold=0.2,
                    prune_irrelevant=True
                )
                
                # id2 should be pruned
                assert len(result["ids"]) == 1
                assert result["pruned_count"] == 1
                mock_collection.delete.assert_called_once()

    @pytest.mark.asyncio
    async def test_estimate_result_count(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test result count estimation"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.count = Mock(return_value=5)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                count = embedder.estimate_result_count(where={"source": "test"})
                
                # Verify the count method was called and returned the expected value
                assert mock_collection.count.called
                # The count method should return 5
                assert count == 5

    @pytest.mark.asyncio
    async def test_show_metadata_fields(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test showing metadata fields"""
        with patch('drugs.chromadbrouter.OpenRouter'):
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                get_result = {
                    "metadatas": [
                        {"field1": "value1", "field2": "value2"},
                        {"field1": "value3", "field3": "value4"}
                    ]
                }
                mock_collection.get = Mock(return_value=get_result)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                with patch('builtins.print') as mock_print:
                    embedder.show_metadata_fields()
                    mock_print.assert_called()

