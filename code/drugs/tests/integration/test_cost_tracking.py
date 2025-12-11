"""
Integration tests for cost tracking across modules
"""
import pytest
from unittest.mock import patch, AsyncMock, Mock


@pytest.mark.integration
class TestCostTrackingIntegration:
    """Integration tests for cost tracking"""

    @pytest.mark.asyncio
    async def test_cost_tracking_across_modules(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test cost tracking from OpenRouter through ChromaOpenRouterEmbedder"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            
            # Track calls to embed
            embed_calls = []
            
            async def mock_embed(text, model, **kwargs):
                result = {
                    "embedding": [0.1] * 1536,
                    "usage": {"prompt_tokens": 10, "total_tokens": 10},
                    "cost": 0.002
                }
                embed_calls.append(result)
                return result
            
            mock_client.embed = mock_embed
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.add = Mock()
                query_result = {
                    "ids": [["doc_0"]],
                    "documents": [["Test"]],
                    "metadatas": [[{}]],
                    "distances": [[0.1]]
                }
                mock_collection.query = Mock(return_value=query_result)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                from drugs.chromadbrouter import ChromaOpenRouterEmbedder
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                # Add documents (embeddings cost)
                docs = ["doc1", "doc2", "doc3"]
                ids = ["id1", "id2", "id3"]
                await embedder.add_documents(docs, ids)
                
                # Query (query cost)
                await embedder.query("test query")
                
                # Verify cost tracking
                cost_summary = embedder.get_cost_summary()
                
                assert cost_summary["embeddings"] > 0.0
                assert cost_summary["queries"] > 0.0
                assert cost_summary["total"] == cost_summary["embeddings"] + cost_summary["queries"]

    @pytest.mark.asyncio
    async def test_cost_separation(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test that embedding and query costs are separated correctly"""
        with patch('drugs.chromadbrouter.OpenRouter') as mock_openrouter_class:
            mock_client = Mock()
            
            async def mock_embed(text, model, **kwargs):
                # Different costs for embeddings vs queries (just for testing)
                cost = 0.001 if "embedding" in str(model) else 0.0005
                return {
                    "embedding": [0.1] * 1536,
                    "usage": {"prompt_tokens": 5, "total_tokens": 5},
                    "cost": cost
                }
            
            mock_client.embed = mock_embed
            mock_openrouter_class.return_value = mock_client
            
            with patch('drugs.chromadbrouter.chromadb.PersistentClient') as mock_chroma:
                mock_chroma_client = Mock()
                mock_collection = Mock()
                mock_collection.add = Mock()
                query_result = {
                    "ids": [["doc_0"]],
                    "documents": [["Test"]],
                    "metadatas": [[{}]],
                    "distances": [[0.1]]
                }
                mock_collection.query = Mock(return_value=query_result)
                mock_collection.name = "test_collection"
                # Set up get_or_create_collection on the client instance
                mock_chroma_client.get_or_create_collection = Mock(return_value=mock_collection)
                mock_chroma.return_value = mock_chroma_client
                
                from drugs.chromadbrouter import ChromaOpenRouterEmbedder
                
                embedder = ChromaOpenRouterEmbedder(persist_directory=temp_chroma_dir)
                
                # Add documents - should go to embeddings bucket
                await embedder.add_documents(["doc1"], ["id1"])
                
                embeddings_cost = embedder.cost_summary["embeddings"]
                
                # Query - should go to queries bucket
                await embedder.query("test")
                
                queries_cost = embedder.cost_summary["queries"]
                
                # Verify buckets are separate
                assert embeddings_cost > 0.0
                assert queries_cost > 0.0
                assert embedder.cost_summary["total"] == embeddings_cost + queries_cost

    @pytest.mark.asyncio
    async def test_cost_reset_and_accumulation(self, temp_chroma_dir, mock_openrouter_api_key):
        """Test that costs accumulate correctly"""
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
                
                # First batch
                await embedder.add_documents(["doc1"], ["id1"])
                cost1 = embedder.cost_summary["embeddings"]
                
                # Second batch - should accumulate
                await embedder.add_documents(["doc2"], ["id2"])
                cost2 = embedder.cost_summary["embeddings"]
                
                # Verify costs accumulate
                assert cost2 > cost1
                assert cost2 == cost1 + 0.001  # Assuming each call costs 0.001

