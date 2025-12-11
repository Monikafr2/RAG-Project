"""
Unit tests for openrouter module
"""
import os
import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock, MagicMock
from drugs.openrouter import (
    OpenRouterConfig,
    OpenRouter,
    Usage,
    usagedict,
    get_price_info
)
from tests.helpers.mock_helpers import create_async_context_manager, create_aiohttp_session_mock


class TestOpenRouterConfig:
    """Test cases for OpenRouterConfig class"""

    def test_config_init_with_valid_key(self, monkeypatch):
        """Test initialization with valid API key"""
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test12345678901234567890")
        
        config = OpenRouterConfig()
        
        assert config.url == "https://openrouter.ai/api/v1"
        assert config.apikey == "sk-or-test12345678901234567890"

    def test_config_init_missing_key(self, monkeypatch):
        """Test that ValueError is raised when API key is missing"""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY is not set"):
            OpenRouterConfig()

    def test_config_init_invalid_key_format_short(self, monkeypatch):
        """Test that ValueError is raised for keys shorter than 20 characters"""
        monkeypatch.setenv("OPENROUTER_API_KEY", "short-key")
        
        with pytest.raises(ValueError, match="Invalid API KEY format"):
            OpenRouterConfig()

    def test_config_init_invalid_key_format_none(self, monkeypatch):
        """Test that ValueError is raised for None key"""
        monkeypatch.setenv("OPENROUTER_API_KEY", "")
        
        with pytest.raises(ValueError):
            OpenRouterConfig()

    def test_validate_keyformat_valid(self):
        """Test valid key format validation"""
        valid_key = "sk-or-test123456789012345678901234567890"
        assert OpenRouterConfig._validate_keyformat(valid_key) is True

    def test_validate_keyformat_short(self):
        """Test that short keys are rejected"""
        short_key = "short"
        assert OpenRouterConfig._validate_keyformat(short_key) is False

    def test_validate_keyformat_warning(self, capsys):
        """Test that warning is printed for non-standard format"""
        non_standard_key = "x" * 30  # Long enough but doesn't start with sk-or-
        result = OpenRouterConfig._validate_keyformat(non_standard_key)
        
        assert result is True
        assert "WARNING" in capsys.readouterr().out


class TestUsage:
    """Test cases for Usage class"""

    def test_usage_init(self, sample_models_info):
        """Test Usage initialization"""
        usage = Usage(sample_models_info)
        
        assert usage.pricing_info is not None
        assert "google/gemini-2.5-flash" in usage.pricing_info

    def test_usage_reset(self, sample_models_info):
        """Test usage reset"""
        usage = Usage(sample_models_info)
        usage.update_cost(10, 20, "google/gemini-2.5-flash")
        
        assert usage.usage["google/gemini-2.5-flash"]["prompt_tokens"] == 10
        
        usage.reset()
        
        assert usage.usage["google/gemini-2.5-flash"]["prompt_tokens"] == 0

    def test_calculate_cost_free_model(self, sample_models_info):
        """Test cost calculation for free models"""
        free_model_info = {
            "is_free": True,
            "prompt_price": 0.0,
            "completion_price": 0.0
        }
        
        cost = Usage.calculate_cost(100, 200, free_model_info)
        assert cost == 0.0

    def test_calculate_cost_paid_model(self):
        """Test cost calculation for paid models"""
        pricing_info = {
            "is_free": False,
            "prompt_price": 0.001,
            "completion_price": 0.002
        }
        
        cost = Usage.calculate_cost(100, 50, pricing_info)
        expected = (100 * 0.001) + (50 * 0.002)
        assert cost == expected

    def test_count_tokens_valid_model(self):
        """Test token counting with valid model"""
        text = "This is a test text"
        token_count = Usage.count_tokens(text, "gpt-3.5-turbo")
        
        assert isinstance(token_count, int)
        assert token_count > 0

    def test_count_tokens_invalid_model_fallback(self):
        """Test fallback to default tokenizer for invalid model"""
        text = "This is a test text"
        token_count = Usage.count_tokens(text, "invalid-model-name-xyz")
        
        assert isinstance(token_count, int)
        assert token_count > 0

    def test_count_tokens_no_model(self):
        """Test token counting with no model specified"""
        text = "This is a test text"
        token_count = Usage.count_tokens(text, None)
        
        assert isinstance(token_count, int)
        assert token_count > 0

    def test_count_tokens_with_slash_format(self):
        """Test token counting with model in format 'provider/model'"""
        text = "Test text"
        # Should extract model name after slash
        token_count = Usage.count_tokens(text, "anthropic/claude-3")
        
        assert isinstance(token_count, int)

    def test_usage_cost_calculation(self, sample_models_info):
        """Test usage cost aggregation"""
        usage = Usage(sample_models_info)
        usage.update_cost(100, 50, "google/gemini-2.5-flash")
        usage.update_cost(200, 100, "openai/text-embedding-3-large")
        
        total_cost = usage.usage_cost()
        
        assert total_cost >= 0.0

    def test_update_cost(self, sample_models_info):
        """Test usage cost update"""
        usage = Usage(sample_models_info)
        
        usage.update_cost(10, 20, "google/gemini-2.5-flash")
        
        assert usage.usage["google/gemini-2.5-flash"]["prompt_tokens"] == 10
        assert usage.usage["google/gemini-2.5-flash"]["completion_tokens"] == 20
        
        # Update again
        usage.update_cost(5, 10, "google/gemini-2.5-flash")
        
        assert usage.usage["google/gemini-2.5-flash"]["prompt_tokens"] == 15
        assert usage.usage["google/gemini-2.5-flash"]["completion_tokens"] == 30


class TestOpenRouter:
    """Test cases for OpenRouter class"""

    @patch('drugs.openrouter.requests.get')
    def test_openrouter_init_success(self, mock_get, mock_openrouter_api_key, sample_models_info):
        """Test successful OpenRouter initialization"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": sample_models_info}
        mock_get.return_value = mock_response
        
        client = OpenRouter()
        
        assert client.cfg is not None
        assert client.info is not None
        assert client.usage is not None

    def test_openrouter_init_missing_key(self, monkeypatch):
        """Test error on missing API key"""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        
        with pytest.raises(ValueError):
            OpenRouter()

    @patch('drugs.openrouter.requests.get')
    def test_models_info_success(self, mock_get, mock_openrouter_api_key, sample_models_info):
        """Test successful models info retrieval"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": sample_models_info}
        mock_get.return_value = mock_response
        
        client = OpenRouter()
        info = client._models_info()
        
        assert info == sample_models_info

    @patch('drugs.openrouter.requests.get')
    def test_models_info_api_error(self, mock_get, mock_openrouter_api_key):
        """Test handling of API errors"""
        # First call succeeds (for __init__)
        success_response = Mock()
        success_response.status_code = 200
        success_response.json.return_value = {"data": []}
        
        # Second call fails (for explicit test)
        error_response = Mock()
        error_response.status_code = 500
        
        mock_get.side_effect = [success_response, error_response]
        
        client = OpenRouter()
        
        # Now test _models_info with error
        with pytest.raises(Exception, match="Error fetching models info"):
            client._models_info()

    @patch('drugs.openrouter.requests.get')
    def test_get_model_info_found(self, mock_get, mock_openrouter_api_key, sample_models_info):
        """Test retrieving existing model info"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": sample_models_info}
        mock_get.return_value = mock_response
        
        client = OpenRouter()
        model_info = client.get_model_info("google/gemini-2.5-flash")
        
        assert model_info is not None
        assert model_info["id"] == "google/gemini-2.5-flash"

    @patch('drugs.openrouter.requests.get')
    def test_get_model_info_not_found(self, mock_get, mock_openrouter_api_key, sample_models_info):
        """Test retrieving non-existent model info"""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": sample_models_info}
        mock_get.return_value = mock_response
        
        client = OpenRouter()
        model_info = client.get_model_info("non-existent-model")
        
        assert model_info is None


class TestOpenRouterAsync:
    """Test cases for async OpenRouter methods"""

    @pytest.mark.asyncio
    async def test_send_success(self, mock_openrouter_api_key, sample_models_info):
        """Test successful prompt sending"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            # Create async context manager for post response
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value={
                "choices": [{"message": {"content": "Test response"}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30
                }
            })
            mock_resp.text = AsyncMock(return_value="")
            
            # Make mock_resp an async context manager
            mock_post_context = AsyncMock()
            mock_post_context.__aenter__ = AsyncMock(return_value=mock_resp)
            mock_post_context.__aexit__ = AsyncMock(return_value=None)
            
            # Mock session as async context manager
            mock_session_instance = AsyncMock()
            mock_session_instance.post = Mock(return_value=mock_post_context)
            
            # Make ClientSession itself an async context manager
            mock_session_context = AsyncMock()
            mock_session_context.__aenter__ = AsyncMock(return_value=mock_session_instance)
            mock_session_context.__aexit__ = AsyncMock(return_value=None)
            
            with patch('drugs.openrouter.aiohttp.ClientSession', return_value=mock_session_context):
                
                client = OpenRouter()
                result = await client.send("Test prompt", "google/gemini-2.5-flash")
                
                assert result["text"] == "Test response"
                assert result["usage"]["prompt_tokens"] == 10
                assert result["usage"]["completion_tokens"] == 20
                assert "cost" in result

    @pytest.mark.asyncio
    async def test_send_with_system_prompt(self, mock_openrouter_api_key, sample_models_info):
        """Test sending with system prompt"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            # Create mock response
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value={
                "choices": [{"message": {"content": "Response"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15}
            })
            mock_resp.text = AsyncMock(return_value="")
            
            mock_session = create_aiohttp_session_mock(mock_resp)
            
            with patch('drugs.openrouter.aiohttp.ClientSession', return_value=mock_session):
                
                client = OpenRouter()
                result = await client.send(
                    prompt="User prompt",
                    model="google/gemini-2.5-flash",
                    system="System prompt"
                )
                
                assert result["text"] == "Response"

    @pytest.mark.asyncio
    async def test_send_without_prompt_or_system(self, mock_openrouter_api_key, sample_models_info):
        """Test that ValueError is raised when neither prompt nor system is provided"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            client = OpenRouter()
            
            with pytest.raises(ValueError, match="Either `prompt` or `system` must be provided"):
                await client.send(prompt=None, model="google/gemini-2.5-flash", system=None)

    @pytest.mark.asyncio
    async def test_send_retry_on_transient_error(self, mock_openrouter_api_key, sample_models_info):
        """Test retry logic on transient errors"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            call_count = 0
            
            def create_response(status, json_data=None, text_data=""):
                mock_resp = AsyncMock()
                mock_resp.status = status
                mock_resp.json = AsyncMock(return_value=json_data or {})
                mock_resp.text = AsyncMock(return_value=text_data)
                return mock_resp
            
            responses = []
            for i in range(5):
                if i < 2:
                    responses.append(create_response(429, text_data="Rate limited"))
                else:
                    responses.append(create_response(200, {
                        "choices": [{"message": {"content": "Success"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
                    }))
            
            mock_session = create_aiohttp_session_mock(responses)
            
            with patch('drugs.openrouter.aiohttp.ClientSession', return_value=mock_session):
                with patch('asyncio.sleep', new_callable=AsyncMock):
                    client = OpenRouter()
                    result = await client.send("Test", "google/gemini-2.5-flash", max_retries=5)
                    
                    assert result["text"] == "Success"
                    # Verify retries happened
                    session_post_calls = len(mock_session.__aenter__.return_value.post.call_args_list)
                    assert session_post_calls >= 3

    @pytest.mark.asyncio
    async def test_send_non_retryable_error(self, mock_openrouter_api_key, sample_models_info):
        """Test that non-retryable errors raise immediately"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            # Create mock error response
            mock_resp = AsyncMock()
            mock_resp.status = 400  # Bad request - not retryable
            mock_resp.text = AsyncMock(return_value="Bad request")
            
            mock_session = create_aiohttp_session_mock(mock_resp)
            
            with patch('drugs.openrouter.aiohttp.ClientSession', return_value=mock_session):
                
                client = OpenRouter()
                
                with pytest.raises(RuntimeError, match="Non-retryable API error"):
                    await client.send("Test", "google/gemini-2.5-flash", max_retries=3)

    @pytest.mark.asyncio
    async def test_send_cost_tracking(self, mock_openrouter_api_key, sample_models_info):
        """Test that costs are tracked correctly"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            # Create mock response
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value={
                "choices": [{"message": {"content": "Response"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}
            })
            mock_resp.text = AsyncMock(return_value="")
            
            mock_session = create_aiohttp_session_mock(mock_resp)
            
            with patch('drugs.openrouter.aiohttp.ClientSession', return_value=mock_session):
                
                client = OpenRouter()
                result = await client.send("Test", "google/gemini-2.5-flash")
                
                # Check that usage was updated
                assert client.usage.usage["google/gemini-2.5-flash"]["prompt_tokens"] == 100
                assert client.usage.usage["google/gemini-2.5-flash"]["completion_tokens"] == 50
                assert "cost" in result

    @pytest.mark.asyncio
    async def test_embed_success(self, mock_openrouter_api_key, sample_models_info):
        """Test successful embedding generation"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            # Create mock embed response
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value={
                "data": [{"embedding": [0.1] * 1536}],
                "usage": {"prompt_tokens": 5, "total_tokens": 5}
            })
            mock_resp.text = AsyncMock(return_value="")
            
            mock_session = create_aiohttp_session_mock(mock_resp)
            
            with patch('drugs.openrouter.aiohttp.ClientSession', return_value=mock_session):
                
                client = OpenRouter()
                result = await client.embed("Test text")
                
                assert result["embedding"] is not None
                assert len(result["embedding"]) == 1536
                assert result["usage"]["prompt_tokens"] == 5
                assert "cost" in result

    @pytest.mark.asyncio
    async def test_embed_invalid_response(self, mock_openrouter_api_key, sample_models_info):
        """Test handling of invalid embedding response"""
        with patch('drugs.openrouter.requests.get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"data": sample_models_info}
            mock_get.return_value = mock_response
            
            # Create mock invalid response
            mock_resp = AsyncMock()
            mock_resp.status = 200
            mock_resp.json = AsyncMock(return_value={
                "data": []  # Empty data
            })
            mock_resp.text = AsyncMock(return_value="")
            
            mock_session = create_aiohttp_session_mock(mock_resp)
            
            with patch('drugs.openrouter.aiohttp.ClientSession', return_value=mock_session):
                
                client = OpenRouter()
                
                # Should raise an error for invalid response
                with pytest.raises(RuntimeError, match="Invalid embedding response"):
                    await client.embed("Test text", max_retries=1)


class TestUtilityFunctions:
    """Test utility functions"""

    def test_usagedict(self):
        """Test usagedict function"""
        result = usagedict()
        
        assert result == {"prompt_tokens": 0, "completion_tokens": 0}

    def test_get_price_info(self, sample_models_info):
        """Test get_price_info function"""
        price_info = get_price_info(sample_models_info)
        
        assert "google/gemini-2.5-flash" in price_info
        assert price_info["google/gemini-2.5-flash"]["prompt_price"] == 0.000075
        assert price_info["free-model"]["is_free"] is True

