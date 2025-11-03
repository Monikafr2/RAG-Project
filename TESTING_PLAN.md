# Testing Plan Documentation

## Overview

This document outlines the comprehensive testing strategy for the **drugs** package, a Python library for processing drug documentation (Charakterystyki Produktu Leczniczego - ChPL) from PDF files, extracting structured information using LLMs, and storing them in a vector database for semantic search.

## Testing Framework

- **Framework**: `pytest` (>=7.4.0)
- **Async Testing**: `pytest-asyncio` (>=0.21.0)
- **Coverage Tool**: `pytest-cov` (to be added)
- **Mocking**: `unittest.mock` (standard library) and `pytest-mock` (optional)

## Test Structure

```
tests/
├── __init__.py
├── conftest.py                    # Shared fixtures and configuration
├── unit/
│   ├── __init__.py
│   ├── test_pdf2md.py            # PDF to Markdown conversion tests
│   ├── test_openrouter.py        # OpenRouter client tests
│   ├── test_chromadbrouter.py    # ChromaDB + OpenRouter integration tests
│   ├── test_prompts.py           # Prompt template tests
│   └── test_logo.py              # Logo utility tests
├── integration/
│   ├── __init__.py
│   ├── test_pdf_processing.py    # End-to-end PDF processing
│   ├── test_vector_search.py     # Vector search integration
│   └── test_cost_tracking.py     # Cost tracking across modules
├── fixtures/
│   ├── __init__.py
│   ├── sample_pdfs/              # Sample PDF files for testing
│   └── test_configs/            # Test configuration files
└── helpers/
    ├── __init__.py
    └── test_helpers.py           # Common test utilities
```

## Coverage Goals

### Overall Coverage Target
- **Minimum**: 80% code coverage
- **Target**: 90% code coverage
- **Critical Modules**: 95%+ coverage (OpenRouter, ChromaOpenRouterEmbedder)

### Module-Specific Coverage Targets

| Module | Target Coverage | Priority |
|--------|----------------|----------|
| `pdf2md.py` | 85% | High |
| `openrouter.py` | 90% | Critical |
| `chromadbrouter.py` | 90% | Critical |
| `prompts.py` | 80% | Medium |
| `logo.py` | 70% | Low |
| `__init__.py` | 50% | Low |

## Test Categories

### 1. Unit Tests

#### 1.1 `pdf2md` Module Tests (`test_pdf2md.py`)

**Test Cases:**

1. **`test_pdf_to_markdown_with_tables_success`**
   - Valid PDF file conversion
   - Verify markdown output structure
   - Check table preservation

2. **`test_pdf_to_markdown_file_not_found`**
   - Raise `FileNotFoundError` for non-existent file

3. **`test_pdf_to_markdown_invalid_file_format`**
   - Raise `ValueError` for non-PDF files
   - Test various invalid extensions

4. **`test_pdf_to_markdown_invalid_output_path`**
   - Raise `ValueError` if output_path is not a directory

5. **`test_pdf_to_markdown_with_output_path`**
   - Save markdown file to specified directory
   - Verify file creation and content

6. **`test_pdf_to_markdown_separate_pages`**
   - Test page separator (`---`) when `separate_pages=True`

7. **`test_pdf_to_markdown_table_extraction`**
   - Verify tables are extracted and converted to markdown format
   - Test table positioning relative to text blocks

8. **`test_pdf_to_markdown_polish_characters`**
   - Ensure Polish characters (ą, ć, ę, ł, ń, ó, ś, ź, ż) are preserved

9. **`test_pdf_to_markdown_orphan_tables`**
   - Test handling of tables not associated with text blocks

10. **`test_pdf_to_markdown_empty_pages`**
    - Handle PDFs with empty pages

11. **`test_pdf_to_markdown_multiple_tables`**
    - Process PDFs with multiple tables per page

**Fixtures:**
- `sample_pdf_path`: Path to test PDF file
- `temp_output_dir`: Temporary directory for output files
- `complex_pdf_with_tables`: PDF with various table configurations

#### 1.2 `openrouter` Module Tests (`test_openrouter.py`)

**Test Cases:**

1. **`OpenRouterConfig` Class Tests:**
   - `test_config_init_with_valid_key`: Initialize with valid API key
   - `test_config_init_missing_key`: Raise `ValueError` when API key missing
   - `test_config_init_invalid_key_format`: Raise `ValueError` for invalid format
   - `test_validate_keyformat_valid`: Valid key format validation
   - `test_validate_keyformat_short`: Reject keys < 20 characters
   - `test_validate_keyformat_warning`: Warning for non-standard format

2. **`Usage` Class Tests:**
   - `test_usage_init`: Initialize with models info
   - `test_usage_reset`: Reset usage tracking
   - `test_calculate_cost_free_model`: Return 0.0 for free models
   - `test_calculate_cost_paid_model`: Calculate cost correctly
   - `test_count_tokens_valid_model`: Count tokens with valid model
   - `test_count_tokens_invalid_model_fallback`: Fallback to default tokenizer
   - `test_count_tokens_no_model`: Use default tokenizer when model is None
   - `test_usage_cost_calculation`: Aggregate cost across models
   - `test_update_cost`: Update usage tracking

3. **`OpenRouter` Class Tests:**
   - `test_openrouter_init_success`: Initialize OpenRouter client
   - `test_openrouter_init_missing_key`: Raise error on missing API key
   - `test_models_info_success`: Fetch models info successfully
   - `test_models_info_api_error`: Handle API errors
   - `test_get_model_info_found`: Retrieve model info when exists
   - `test_get_model_info_not_found`: Return None for non-existent model

4. **`send` Method Tests (Async):**
   - `test_send_success`: Successful prompt sending
   - `test_send_with_system_prompt`: Include system prompt
   - `test_send_without_prompt_or_system`: Raise `ValueError`
   - `test_send_retry_on_transient_error`: Retry on 429, 500, 502, 503, 504
   - `test_send_retry_with_exponential_backoff`: Verify backoff logic
   - `test_send_max_retries_exceeded`: Raise error after max retries
   - `test_send_non_retryable_error`: Raise error immediately
   - `test_send_network_error`: Handle connection errors
   - `test_send_timeout_error`: Handle timeout errors
   - `test_send_cost_tracking`: Track usage and cost
   - `test_send_extra_params`: Include extra parameters

5. **`embed` Method Tests (Async):**
   - `test_embed_success`: Successful embedding generation
   - `test_embed_invalid_response`: Handle invalid API response
   - `test_embed_retry_on_error`: Retry logic
   - `test_embed_cost_tracking`: Track embedding costs
   - `test_embed_different_models`: Test different embedding models
   - `test_embed_empty_text`: Handle empty text input

**Mocking Strategy:**
- Mock `requests.get` for `_models_info()`
- Mock `aiohttp.ClientSession` and responses for async methods
- Mock environment variables for API key testing
- Use `pytest-asyncio` for async test execution

**Fixtures:**
- `mock_openrouter_config`: Mock OpenRouterConfig
- `sample_models_info`: Sample models info response
- `mock_api_response`: Mock API responses
- `async_client_session`: Async test session

#### 1.3 `chromadbrouter` Module Tests (`test_chromadbrouter.py`)

**Test Cases:**

1. **`ChromaOpenRouterEmbedder` Class Tests:**

   **Initialization:**
   - `test_init_with_persist_directory`: Create with persistent storage
   - `test_init_without_persist`: In-memory collection
   - `test_init_collection_creation`: Verify collection creation

   **Cost Management:**
   - `test_update_cost`: Update cost buckets correctly
   - `test_get_cost_summary`: Return cost summary
   - `test_update_cost_invalid_bucket`: Raise error for invalid bucket

   **Embedding:**
   - `test_embed_text_success`: Embed text successfully
   - `test_embed_text_failure`: Handle embedding failures
   - `test_embed_text_cost_tracking`: Track embedding costs

   **Document Addition:**
   - `test_add_documents_success`: Add documents with embeddings
   - `test_add_documents_with_metadata`: Include metadata
   - `test_add_documents_length_mismatch`: Raise error on length mismatch
   - `test_add_documents_concurrent`: Concurrent embedding generation
   - `test_add_documents_sequential`: Sequential embedding generation

   **Query/Retrieval:**
   - `test_query_with_text`: Query with query text
   - `test_query_without_text`: Query without query text
   - `test_query_with_where_filter`: Apply metadata filters
   - `test_query_with_where_document_filter`: Apply document filters
   - `test_query_distance_threshold`: Filter by distance threshold
   - `test_query_prune_irrelevant`: Delete documents above threshold
   - `test_query_no_results`: Handle empty results

   **Auxiliary Methods:**
   - `test_estimate_result_count`: Estimate matching documents
   - `test_show_metadata_fields`: Display metadata fields

**Mocking Strategy:**
- Mock `chromadb.PersistentClient`
- Mock `OpenRouter` client methods
- Use temporary directories for ChromaDB storage

**Fixtures:**
- `temp_chroma_dir`: Temporary ChromaDB directory
- `mock_openrouter_client`: Mock OpenRouter client
- `sample_documents`: Test documents
- `sample_embeddings`: Mock embeddings

#### 1.4 `prompts` Module Tests (`test_prompts.py`)

**Test Cases:**

1. **`Prompt` Class Tests:**
   - `test_prompt_init`: Initialize Prompt object
   - `test_prompt_attributes`: Verify all attributes

2. **`PromptTemplate` Class Tests:**

   **Field Extraction:**
   - `test_extract_fields_names_simple`: Extract single field
   - `test_extract_fields_names_multiple`: Extract multiple fields
   - `test_extract_fields_names_nested`: Handle nested field names
   - `test_extract_fields_names_no_fields`: Empty fields list

   **Field Validation:**
   - `test_check_fields_all_present`: All fields provided
   - `test_check_fields_missing`: Raise `ValueError` for missing fields
   - `test_check_fields_extra_fields`: Allow extra fields

   **Template Filling:**
   - `test_fill_success`: Fill template successfully
   - `test_fill_with_all_fields`: Fill with all required fields
   - `test_fill_preserves_model_config`: Preserve model configuration

   **Template Loading:**
   - `test_template_from_file_success`: Load from YAML file
   - `test_template_from_file_not_found`: Raise `FileNotFoundError`
   - `test_template_from_file_template_not_found`: Raise `ValueError` for missing template
   - `test_template_from_file_invalid_yaml`: Handle YAML errors

   **Miscellaneous:**
   - `test_template_len`: Verify `__len__` method

**Fixtures:**
- `sample_template`: Sample template string
- `sample_prompts_yaml`: Sample prompts.yaml file
- `temp_yaml_file`: Temporary YAML file

#### 1.5 `logo` Module Tests (`test_logo.py`)

**Test Cases:**

1. **`test_logo_function`**:
   - `test_logo_prints_version`: Print logo with version
   - `test_logo_version_format`: Verify version formatting
   - `test_logo_output_format`: Check output structure

**Note**: Logo testing may require capturing stdout or using `unittest.mock.patch` for print statements.

### 2. Integration Tests

#### 2.1 PDF Processing Integration (`test_pdf_processing.py`)

**Test Cases:**

1. **`test_end_to_end_pdf_to_markdown`**:
   - Convert real PDF file to markdown
   - Verify output structure
   - Check file saving

2. **`test_pdf_to_markdown_to_sections`**:
   - PDF → Markdown → Section extraction workflow
   - Verify section structure

3. **`test_pdf_processing_with_openrouter`**:
   - Integrate PDF processing with OpenRouter API
   - Test section extraction using LLM
   - Verify cost tracking

#### 2.2 Vector Search Integration (`test_vector_search.py`)

**Test Cases:**

1. **`test_document_ingestion_workflow`**:
   - Add documents to ChromaDB
   - Verify embeddings generation
   - Check cost accumulation

2. **`test_query_workflow`**:
   - Query vector database
   - Verify relevance of results
   - Test distance filtering

3. **`test_end_to_end_rag_workflow`**:
   - Complete RAG pipeline:
     - PDF → Markdown → Sections → Embeddings → Query → Answer
   - Verify answer quality

#### 2.3 Cost Tracking Integration (`test_cost_tracking.py`)

**Test Cases:**

1. **`test_cost_tracking_across_modules`**:
   - Track costs from OpenRouter → ChromaOpenRouterEmbedder
   - Verify cost aggregation

2. **`test_cost_separation`**:
   - Separate embedding costs from query costs
   - Verify bucket separation

## Mocking Strategy

### External Dependencies to Mock

1. **OpenRouter API**
   - Use `unittest.mock` or `responses` library for HTTP mocking
   - Mock `aiohttp.ClientSession` for async requests
   - Create fixture for successful API responses

2. **ChromaDB**
   - Mock `chromadb.PersistentClient` when possible
   - Use temporary directories for integration tests
   - Consider using in-memory ChromaDB for faster tests

3. **File System Operations**
   - Use `tempfile` module for temporary files/directories
   - Mock file I/O operations when appropriate

4. **PDF Processing**
   - Use sample PDF files from `sample_data/`
   - Create minimal test PDFs for specific scenarios
   - Mock PyMuPDF and Camelot when testing error handling

### Example Mocking Patterns

```python
# OpenRouter API Mocking
@pytest.fixture
def mock_openrouter_response(mocker):
    mock_response = mocker.Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {
                "id": "test-model",
                "pricing": {"prompt": 0.001, "completion": 0.002, "is_free": False}
            }
        ]
    }
    mocker.patch('requests.get', return_value=mock_response)
    return mock_response

# Async API Mocking
@pytest.fixture
async def mock_async_response(mocker):
    async def mock_post(url, headers, json, timeout):
        mock_resp = mocker.AsyncMock()
        mock_resp.status = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Test response"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20}
        }
        return mock_resp
    mocker.patch('aiohttp.ClientSession.post', side_effect=mock_post)
```

## Test Data Requirements

### Sample PDF Files
- Use existing files from `sample_data/` directory
- Create minimal test PDFs for specific test cases:
  - Simple text PDF
  - PDF with tables
  - PDF with multiple pages
  - PDF with Polish characters
  - Empty or corrupted PDF (for error testing)

### Test Configuration Files
- Sample `prompts.yaml` file for prompt testing
- Test API keys (dummy values, never commit real keys)

### Test Embeddings
- Pre-computed embeddings for testing (avoid API calls)
- Sample vectors matching expected dimensions

## Running Tests

### Installation of Test Dependencies

```bash
# Install package with dev dependencies
pip install -e ".[dev]"

# Install additional test dependencies
pip install pytest-cov pytest-mock responses
```

### Running All Tests

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/unit/test_pdf2md.py

# Run specific test
pytest tests/unit/test_pdf2md.py::test_pdf_to_markdown_with_tables_success
```

### Running with Coverage

```bash
# Run tests with coverage report
pytest --cov=drugs --cov-report=html --cov-report=term

# Coverage with specific modules
pytest --cov=drugs.pdf2md --cov=drugs.openrouter --cov-report=html

# Minimum coverage threshold
pytest --cov=drugs --cov-report=term --cov-fail-under=80
```

### Running Async Tests

```bash
# Pytest-asyncio automatically handles async tests
pytest tests/unit/test_openrouter.py

# Or specify asyncio mode explicitly
pytest --asyncio-mode=auto
```

### Running Tests in Parallel

```bash
# Install pytest-xdist
pip install pytest-xdist

# Run tests in parallel
pytest -n auto

# Specific number of workers
pytest -n 4
```

## Continuous Integration

### GitHub Actions / CI Pipeline

```yaml
# Example .github/workflows/tests.yml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.8'
      - name: Install dependencies
        run: |
          pip install -e ".[dev]"
          pip install pytest-cov pytest-mock responses
      - name: Run tests
        env:
          OPENROUTER_API_KEY: ${{ secrets.TEST_API_KEY }}
        run: |
          pytest --cov=drugs --cov-report=xml --cov-report=term
      - name: Upload coverage
        uses: codecov/codecov-action@v3
```

### Pre-commit Hooks (Optional)

```yaml
# .pre-commit-config.yaml
repos:
  - repo: local
    hooks:
      - id: pytest
        name: pytest
        entry: pytest
        language: system
        pass_filenames: false
        always_run: true
```

## Test Best Practices

1. **Test Isolation**: Each test should be independent and not rely on other tests
2. **Fixtures**: Use pytest fixtures for common setup/teardown
3. **Naming**: Use descriptive test names that explain what is being tested
4. **AAA Pattern**: Arrange, Act, Assert structure
5. **Mock External Services**: Don't make real API calls in unit tests
6. **Fast Tests**: Keep unit tests fast (< 100ms each)
7. **Clear Assertions**: Use descriptive assertion messages
8. **Edge Cases**: Test boundary conditions and error paths
9. **Async Testing**: Properly handle async code with pytest-asyncio
10. **Coverage Gaps**: Focus on uncovered code paths

## Test Maintenance

### Regular Tasks

1. **Review Coverage Reports**: Weekly review of coverage reports to identify gaps
2. **Update Tests**: Update tests when functionality changes
3. **Refactor Tests**: Refactor tests to maintain readability
4. **Remove Dead Code**: Remove tests for deprecated functionality
5. **Performance**: Monitor test execution time and optimize slow tests

### Metrics to Track

- Test coverage percentage
- Number of tests
- Test execution time
- Test failure rate
- Code coverage trends over time

## Future Enhancements

1. **Property-based Testing**: Consider `hypothesis` for property-based tests
2. **Performance Testing**: Add performance benchmarks for critical paths
3. **Load Testing**: Test system under load (rate limiting, concurrency)
4. **Snapshot Testing**: Use `pytest-snapshot` for output verification
5. **Mutation Testing**: Use `mutmut` to verify test quality

## References

- [pytest Documentation](https://docs.pytest.org/)
- [pytest-asyncio Documentation](https://pytest-asyncio.readthedocs.io/)
- [pytest-cov Documentation](https://pytest-cov.readthedocs.io/)
- [Python Testing Best Practices](https://docs.python-guide.org/writing/tests/)

---

**Document Version**: 1.0  
**Last Updated**: 2025  
**Maintainer**: Drugs Package Development Team

