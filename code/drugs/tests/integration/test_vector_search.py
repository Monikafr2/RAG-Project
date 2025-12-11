"""
Integration tests for vector search workflow
"""
import pytest
from unittest.mock import patch, AsyncMock, Mock


@pytest.mark.integration
class TestVectorSearchIntegration:
    """Integration tests for vector search"""

    @pytest.mark.asyncio
    async def test_document_ingestion_workflow(self, temp_chroma_dir, mock_openrouter_api_key,
                                               sample_documents):
        """Test document ingestion workflow"""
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
                
                from drugs.chromadbrouter import ChromaOpenRouterEmbedder
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                ids = [f"doc_{i}" for i in range(len(sample_documents))]
                await embedder.add_documents(sample_documents, ids)
                
                # Verify documents were added
                assert mock_collection.add.called
                call_args = mock_collection.add.call_args
                # Handle both (args, kwargs) and kwargs-only formats
                if call_args and len(call_args) == 2:
                    kwargs = call_args[1] if call_args[1] else {}
                else:
                    kwargs = getattr(call_args, 'kwargs', {})
                
                # Check if documents were passed
                passed_docs = kwargs.get("documents") or (call_args[0][0] if call_args[0] else [])
                passed_ids = kwargs.get("ids") or (call_args[0][1] if len(call_args[0]) > 1 else [])
                passed_embeddings = kwargs.get("embeddings") or (call_args[0][2] if len(call_args[0]) > 2 else [])
                
                assert len(passed_docs) == len(sample_documents)
                assert len(passed_ids) == len(ids)
                assert len(passed_embeddings) == len(sample_documents)
                
                # Verify cost tracking
                assert embedder.cost_summary["embeddings"] > 0.0

    @pytest.mark.asyncio
    async def test_query_workflow(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test query workflow"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            
            # Mock query embedding
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                
                # Mock query results
                query_result = {
                    "ids": [["doc_0", "doc_1"]],
                    "documents": [["Test document", "Another document"]],
                    "metadatas": [[{"source": "test_0"}, {"source": "test_1"}]],
                    "distances": [[0.1, 0.2]]
                }
                mock_collection.query = Mock(return_value=query_result)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                from drugs.chromadbrouter import ChromaOpenRouterEmbedder
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                result = await embedder.query("test query", n_results=2)
                
                # Verify query results
                assert result["ids"] == ["doc_0", "doc_1"]
                assert result["documents"] == ["Test document", "Another document"]
                assert result["query_embedding"] is not None
                assert len(result["distances"]) == 2
                assert "cost" in result
                
                # Verify cost tracking
                assert embedder.cost_summary["queries"] > 0.0

    @pytest.mark.asyncio
    async def test_end_to_end_rag_workflow(self, temp_chroma_dir, mock_openrouter_api_key,
                                          sample_documents):
        """Test end-to-end RAG pipeline"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            
            # Mock embeddings for documents and query
            mock_client.embed = AsyncMock(return_value={
                "embedding": [0.1] * 1536,
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "cost": 0.001
            })
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                
                # Setup for document addition
                mock_collection.add = Mock()
                mock_collection.name = "test_collection"
                
                # Setup for query
                query_result = {
                    "ids": [["doc_0"]],
                    "documents": [["Relevant document content"]],
                    "metadatas": [[{"source": "test"}]],
                    "distances": [[0.1]]
                }
                mock_collection.query = Mock(return_value=query_result)
                
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                from drugs.chromadbrouter import ChromaOpenRouterEmbedder
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                # Step 1: Add documents
                ids = [f"doc_{i}" for i in range(len(sample_documents))]
                await embedder.add_documents(sample_documents, ids)
                
                # Step 2: Query
                query_result = await embedder.query("test question", n_results=1)
                
                # Verify complete workflow
                assert mock_collection.add.called
                assert mock_collection.query.called
                assert query_result["ids"] == ["doc_0"]
                assert query_result["documents"] == ["Relevant document content"]
                
                # Verify cost tracking for both embeddings and queries
                assert embedder.cost_summary["embeddings"] > 0.0
                assert embedder.cost_summary["queries"] > 0.0
                assert embedder.cost_summary["total"] > 0.0

