"""
Shared fixtures and configuration for tests
"""
import os
import tempfile
import shutil
import pytest
from unittest.mock import Mock, patch, AsyncMock
import sys
from pathlib import Path

# Add src to path for imports
# Tests are in code/drugs/tests/, package is in code/drugs/src/drugs/
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
if not src_path.exists():
    # Try alternative path structure
    src_path = project_root.parent / "src"
sys.path.insert(0, str(src_path))

# Ensure drugs package can be imported
import drugs  # noqa: F401


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests"""
    temp = tempfile.mkdtemp()
    yield temp
    shutil.rmtree(temp, ignore_errors=True)


@pytest.fixture
def temp_output_dir(temp_dir):
    """Create a temporary output directory"""
    output_dir = os.path.join(temp_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


@pytest.fixture
def sample_pdf_path():
    """Path to a sample PDF file for testing
    
    Returns a real PDF path if available, otherwise returns a dummy path.
    For mocked tests, the dummy path is sufficient since all file operations are mocked.
    """
    project_root = Path(__file__).parent.parent
    pdf_path = project_root / "sample_data" / "xarelto-epar-product-information_pl.pdf"
    if pdf_path.exists():
        return str(pdf_path)
    # Fallback to any available PDF
    sample_dir = project_root / "sample_data"
    pdfs = list(sample_dir.glob("*.pdf"))
    if pdfs:
        return str(pdfs[0])
    # For mocked tests, return a dummy path since all operations are mocked anyway
    # This prevents tests from being skipped unnecessarily
    return str(project_root / "sample_data" / "dummy.pdf")


@pytest.fixture
def mock_openrouter_api_key(monkeypatch):
    """Mock OpenRouter API key"""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test123456789012345678901234567890")
    yield "sk-or-test123456789012345678901234567890"


@pytest.fixture
def sample_models_info():
    """Sample models info response from OpenRouter API"""
    return [
        {
            "id": "google/gemini-2.5-flash",
            "pricing": {
                "prompt": 0.000075,
                "completion": 0.0003,
                "is_free": False
            }
        },
        {
            "id": "openai/text-embedding-3-large",
            "pricing": {
                "prompt": 0.00013,
                "completion": 0.0,
                "is_free": False
            }
        },
        {
            "id": "free-model",
            "pricing": {
                "prompt": 0.0,
                "completion": 0.0,
                "is_free": True
            }
        }
    ]


@pytest.fixture
def mock_openrouter_response(mocker, sample_models_info):
    """Mock OpenRouter API response for models info"""
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"data": sample_models_info}
    
    with patch('drugs.openrouter.requests.get', return_value=mock_response):
        yield mock_response


@pytest.fixture
async def mock_async_openrouter_send(mocker):
    """Mock async OpenRouter send response"""
    mock_response_data = {
        "choices": [{"message": {"content": "Test response"}}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30
        }
    }
    
    async def mock_post(url, headers, json, timeout):
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value=mock_response_data)
        mock_resp.text = AsyncMock(return_value="")
        return mock_resp
    
    with patch('drugs.openrouter.aiohttp.ClientSession') as mock_session:
        mock_session.return_value.__aenter__.return_value.post = mock_post
        yield mock_response_data


@pytest.fixture
async def mock_async_openrouter_embed(mocker):
    """Mock async OpenRouter embed response"""
    mock_response_data = {
        "data": [{
            "embedding": [0.1] * 1536  # Sample embedding vector
        }],
        "usage": {
            "prompt_tokens": 5,
            "total_tokens": 5
        }
    }
    
    async def mock_post(url, headers, json, timeout):
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value=mock_response_data)
        mock_resp.text = AsyncMock(return_value="")
        return mock_resp
    
    with patch('drugs.openrouter.aiohttp.ClientSession') as mock_session:
        mock_session.return_value.__aenter__.return_value.post = mock_post
        yield mock_response_data


@pytest.fixture
def temp_chroma_dir(temp_dir):
    """Temporary directory for ChromaDB storage"""
    chroma_dir = os.path.join(temp_dir, "chroma_store")
    os.makedirs(chroma_dir, exist_ok=True)
    return chroma_dir


@pytest.fixture
def sample_documents():
    """Sample documents for testing"""
    return [
        "This is a test document about drug information.",
        "Another document with different content.",
        "Third document for vector search testing."
    ]


@pytest.fixture
def sample_embeddings():
    """Sample embeddings for testing"""
    return [
        [0.1] * 1536,
        [0.2] * 1536,
        [0.3] * 1536
    ]


@pytest.fixture
def sample_prompts_yaml(tmp_path):
    """Create a sample prompts.yaml file"""
    yaml_content = """
test_template:
  model: google/gemini-2.5-flash
  model_params:
    temperature: 0.1
  prompt: |
    This is a test prompt with {field1} and {field2}.
    
    Context: {context}
"""
    yaml_file = tmp_path / "prompts.yaml"
    yaml_file.write_text(yaml_content, encoding="utf-8")
    return str(yaml_file)


@pytest.fixture
def capture_print(monkeypatch):
    """Capture print statements"""
    import io
    from contextlib import redirect_stdout
    
    output = io.StringIO()
    
    def print_monkey(*args, **kwargs):
        print(*args, file=output, **kwargs)
    
    monkeypatch.setattr("builtins.print", print_monkey)
    return output


@pytest.fixture(autouse=True)
def reset_env_vars(monkeypatch):
    """Reset environment variables before each test"""
    # Remove OPENROUTER_API_KEY if it exists
    if "OPENROUTER_API_KEY" in os.environ:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    yield
    # Cleanup after test
    if "OPENROUTER_API_KEY" in os.environ:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

