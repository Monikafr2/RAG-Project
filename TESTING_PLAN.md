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
│   ├── test_pdf2md_gemini.py     # Gemini-based PDF conversion tests
│   ├── test_grobid_to_md.py      # GROBID PDF conversion tests
│   ├── test_openrouter.py        # OpenRouter client tests
│   ├── test_chromadbrouter.py    # ChromaDB + OpenRouter integration tests
│   ├── test_prompts.py           # Prompt template tests
│   ├── test_logo.py              # Logo utility tests
│   ├── test_converters.py        # Batch converter tests
│   ├── test_md_file_splitter.py  # Markdown file splitter tests
│   ├── test_build_index_chromadb.py  # Index building tests
│   ├── test_question_answer_module.py  # Q&A module tests
│   └── test_cli.py               # CLI command tests
├── integration/
│   ├── __init__.py
│   ├── test_pdf_processing.py    # End-to-end PDF processing
│   ├── test_vector_search.py     # Vector search integration
│   ├── test_cost_tracking.py     # Cost tracking across modules
│   ├── test_rag_workflow.py      # Complete RAG pipeline tests
│   └── test_indexing_workflow.py # Document indexing workflow
├── e2e/
│   ├── __init__.py
│   ├── test_complete_pipeline.py # Full system end-to-end tests
│   └── test_streamlit_app.py     # Streamlit application tests
├── fixtures/
│   ├── __init__.py
│   ├── sample_pdfs/              # Sample PDF files for testing
│   └── test_configs/            # Test configuration files
└── helpers/
    ├── __init__.py
    ├── test_helpers.py           # Common test utilities
    └── mock_helpers.py           # Mock helper functions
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
| `pdf2md_gemini.py` | 80% | Medium |
| `grobid_to_md.py` | 80% | Medium |
| `openrouter.py` | 90% | Critical |
| `chromadbrouter.py` | 90% | Critical |
| `prompts.py` | 80% | Medium |
| `question_answer_module.py` | 85% | High |
| `build_index_chromadb.py` | 85% | High |
| `converters.py` | 80% | Medium |
| `md_file_splitter.py` | 85% | Medium |
| `cli.py` | 75% | Medium |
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

#### 1.6 `converters` Module Tests (`test_converters.py`)

**Test Cases:**

1. **`convert_pdfs_to_markdown` Function Tests:**
   - `test_convert_pdfs_to_markdown_success`: Convert all PDFs in directory
   - `test_convert_pdfs_to_markdown_empty_directory`: Handle empty directory
   - `test_convert_pdfs_to_markdown_invalid_directory`: Raise error for invalid path
   - `test_convert_pdfs_to_markdown_partial_failure`: Continue on individual failures
   - `test_convert_pdfs_to_markdown_output_path`: Save to specified output path
   - `test_convert_pdfs_to_markdown_return_list`: Return list of markdown paths

2. **`convert_pdfs_to_markdown_grobid` Function Tests:**
   - `test_convert_pdfs_to_markdown_grobid_success`: Convert using GROBID
   - `test_convert_pdfs_to_markdown_grobid_no_pdfs`: Raise error when no PDFs found
   - `test_convert_pdfs_to_markdown_grobid_invalid_dir`: Handle invalid directory
   - `test_convert_pdfs_to_markdown_grobid_output_creation`: Create output directory if needed

**Fixtures:**
- `sample_pdf_directory`: Directory with sample PDFs
- `empty_directory`: Empty directory for testing
- `temp_output_dir`: Temporary output directory

#### 1.7 `grobid_to_md` Module Tests (`test_grobid_to_md.py`)

**Test Cases:**

1. **`grobid_pdf_to_markdown` Function Tests:**
   - `test_grobid_pdf_to_markdown_success`: Successful conversion
   - `test_grobid_pdf_to_markdown_invalid_input_dir`: Raise `NotADirectoryError`
   - `test_grobid_pdf_to_markdown_no_pdfs`: Raise `ValueError` when no PDFs
   - `test_grobid_pdf_to_markdown_output_dir_creation`: Create output directory
   - `test_grobid_pdf_to_markdown_with_output_dir`: Use specified output directory
   - `test_grobid_pdf_to_markdown_without_output_dir`: Save to input directory
   - `test_grobid_pdf_to_markdown_n_workers`: Test different worker counts
   - `test_grobid_pdf_to_markdown_include_tables`: Test table inclusion flag
   - `test_grobid_pdf_to_markdown_return_dict`: Return dictionary mapping

**Mocking Strategy:**
- Mock `GrobidClient` to avoid requiring GROBID server
- Mock file system operations
- Mock GROBID processing results

**Fixtures:**
- `mock_grobid_client`: Mocked GrobidClient instance
- `sample_pdf_directory`: Directory with test PDFs

#### 1.8 `md_file_splitter` Module Tests (`test_md_file_splitter.py`)

**Test Cases:**

1. **`split_raw_markdown` Function Tests:**
   - `test_split_raw_markdown_basic`: Basic splitting functionality
   - `test_split_raw_markdown_small_text`: Handle text smaller than max_size
   - `test_split_raw_markdown_exact_size`: Handle text exactly at max_size
   - `test_split_raw_markdown_large_text`: Split large text into multiple chunks
   - `test_split_raw_markdown_preserves_lines`: Preserve line structure
   - `test_split_raw_markdown_empty`: Handle empty input
   - `test_split_raw_markdown_custom_max_size`: Test different max_size values
   - `test_split_raw_markdown_line_boundaries`: Split at line boundaries

**Fixtures:**
- `sample_markdown_text`: Sample markdown content
- `large_markdown_text`: Large markdown content for splitting

#### 1.9 `build_index_chromadb` Module Tests (`test_build_index_chromadb.py`)

**Test Cases:**

1. **`sanitize_metadata` Function Tests:**
   - `test_sanitize_metadata_none_values`: Replace None with empty strings
   - `test_sanitize_metadata_list_values`: Convert lists to JSON strings
   - `test_sanitize_metadata_dict_values`: Convert dicts to JSON strings
   - `test_sanitize_metadata_string_values`: Preserve string values
   - `test_sanitize_metadata_mixed`: Handle mixed value types

2. **`index_large_scientific_article` Function Tests (Async):**
   - `test_index_large_scientific_article_success`: Successful indexing
   - `test_index_large_scientific_article_file_not_found`: Handle missing file
   - `test_index_large_scientific_article_pre_split`: Test pre-splitting
   - `test_index_large_scientific_article_custom_max_size`: Custom chunk size
   - `test_index_large_scientific_article_collection_name`: Custom collection
   - `test_index_large_scientific_article_metadata_sanitization`: Metadata handling

3. **`index_multiple_large_articles` Function Tests (Async):**
   - `test_index_multiple_large_articles_success`: Index multiple files
   - `test_index_multiple_large_articles_empty_directory`: Handle empty directory
   - `test_index_multiple_large_articles_partial_failure`: Continue on errors
   - `test_index_multiple_large_articles_progress_tracking`: Track progress

**Mocking Strategy:**
- Mock OpenRouter client
- Mock ChromaDB operations
- Mock file I/O operations

**Fixtures:**
- `sample_markdown_file`: Sample markdown file path
- `sample_markdown_directory`: Directory with markdown files
- `mock_openrouter_client`: Mocked OpenRouter client

#### 1.10 `question_answer_module` Module Tests (`test_question_answer_module.py`)

**Test Cases:**

1. **`validate_question` Function Tests (Async):**
   - `test_validate_question_valid`: Validate good question
   - `test_validate_question_invalid`: Reject invalid question
   - `test_validate_question_empty`: Handle empty question
   - `test_validate_question_api_error`: Handle API errors
   - `test_validate_question_response_format`: Verify response format

2. **`validate_answer` Function Tests (Async):**
   - `test_validate_answer_valid`: Validate correct answer
   - `test_validate_answer_invalid`: Reject incorrect answer
   - `test_validate_answer_missing_context`: Handle missing context
   - `test_validate_answer_api_error`: Handle API errors

3. **`answer_and_validate` Function Tests (Async):**
   - `test_answer_and_validate_success`: Complete Q&A workflow
   - `test_answer_and_validate_no_results`: Handle no search results
   - `test_answer_and_validate_invalid_question`: Handle invalid question
   - `test_answer_and_validate_show_context`: Include context in response
   - `test_answer_and_validate_cost_tracking`: Track costs
   - `test_answer_and_validate_persist_directory`: Custom persist directory
   - `test_answer_and_validate_collection_name`: Custom collection
   - `test_answer_and_validate_metadata_filtering`: Apply metadata filters

**Mocking Strategy:**
- Mock OpenRouter client
- Mock ChromaDB query operations
- Mock prompt template loading

**Fixtures:**
- `mock_openrouter_client`: Mocked OpenRouter client
- `mock_chromadb_embedder`: Mocked ChromaOpenRouterEmbedder
- `sample_question`: Sample question for testing
- `sample_context`: Sample context for testing

#### 1.11 `cli` Module Tests (`test_cli.py`)

**Test Cases:**

1. **CLI Command Tests:**
   - `test_cli_pdf2md_command`: Test pdf2md command
   - `test_cli_pdf2md_missing_args`: Handle missing arguments
   - `test_cli_grobid_command`: Test grobid command
   - `test_cli_index_command`: Test index command
   - `test_cli_index_missing_directory`: Handle missing directory
   - `test_cli_question_command`: Test question command
   - `test_cli_question_missing_question`: Handle missing question
   - `test_cli_question_print_context`: Test print_context flag
   - `test_cli_help`: Test help command
   - `test_cli_invalid_command`: Handle invalid command

**Mocking Strategy:**
- Mock argparse
- Mock underlying functions (convert_pdfs_to_markdown, etc.)
- Capture stdout/stderr for command output

**Fixtures:**
- `mock_converters`: Mocked converter functions
- `mock_indexing`: Mocked indexing functions
- `mock_qa`: Mocked Q&A functions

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

#### 2.4 RAG Workflow Integration (`test_rag_workflow.py`)

**Test Cases:**

1. **`test_complete_rag_workflow`**:
   - PDF → Markdown → Section Extraction → Embeddings → Query → Answer
   - Verify end-to-end functionality
   - Check answer quality

2. **`test_rag_workflow_with_validation`**:
   - Include answer validation step
   - Verify validation results

3. **`test_rag_workflow_cost_tracking`**:
   - Track costs across entire workflow
   - Verify cost breakdown

#### 2.5 Indexing Workflow Integration (`test_indexing_workflow.py`)

**Test Cases:**

1. **`test_indexing_workflow_scientific_articles`**:
   - Index scientific articles from markdown
   - Verify chunking and embedding
   - Check metadata extraction

2. **`test_indexing_workflow_chpl_documents`**:
   - Index ChPL documents
   - Verify section extraction
   - Check drug name extraction

3. **`test_indexing_workflow_incremental`**:
   - Add documents to existing collection
   - Verify no duplicates
   - Check collection growth

### 3. End-to-End Tests

#### 3.1 Complete Pipeline Tests (`test_complete_pipeline.py`)

**Test Cases:**

1. **`test_pdf_to_indexed_collection`**:
   - Start with PDF files
   - Convert to markdown
   - Index into ChromaDB
   - Query and get answers
   - Full system test

2. **`test_multiple_pdfs_processing`**:
   - Process multiple PDFs
   - Index all documents
   - Query across all documents
   - Verify results

3. **`test_pipeline_error_recovery`**:
   - Test error handling at each stage
   - Verify graceful degradation
   - Check partial results

#### 3.2 Streamlit Application Tests (`test_streamlit_app.py`)

**Test Cases:**

1. **UI Component Tests:**
   - `test_streamlit_app_loads`: Application loads successfully
   - `test_streamlit_app_logo_display`: Logo displays correctly
   - `test_streamlit_app_ai_act_dialog`: AI Act dialog appears
   - `test_streamlit_app_configuration_tab`: Configuration tab works
   - `test_streamlit_app_debug_tab`: Debug tab functions

2. **Functionality Tests:**
   - `test_streamlit_app_query_processing`: Query processing works
   - `test_streamlit_app_context_display`: Context displays correctly
   - `test_streamlit_app_answer_validation`: Answer validation works
   - `test_streamlit_app_cost_display`: Cost tracking displays
   - `test_streamlit_app_collection_selection`: Collection switching works

3. **Integration Tests:**
   - `test_streamlit_app_with_mocked_backend`: Test with mocked backend
   - `test_streamlit_app_error_handling`: Error messages display correctly
   - `test_streamlit_app_session_state`: Session state management

**Testing Tools:**
- Use `streamlit.testing` for Streamlit app testing
- Mock backend services
- Test UI interactions

**Fixtures:**
- `streamlit_app`: Streamlit app instance
- `mock_backend`: Mocked backend services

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

## Test Execution Strategy

### Test Execution Order

1. **Unit Tests** (Fast, isolated)
   - Run first to catch basic errors quickly
   - Can run in parallel
   - Should complete in < 5 minutes

2. **Integration Tests** (Medium speed, some dependencies)
   - Run after unit tests pass
   - May require mocked external services
   - Should complete in < 15 minutes

3. **End-to-End Tests** (Slower, full system)
   - Run after integration tests
   - May require real or heavily mocked services
   - Should complete in < 30 minutes

### Test Markers

Use pytest markers to categorize tests:

```python
@pytest.mark.unit
@pytest.mark.integration
@pytest.mark.e2e
@pytest.mark.slow
@pytest.mark.api  # Tests requiring API access
```

Run specific test categories:
```bash
pytest -m unit
pytest -m "not slow"
pytest -m integration
```

## Test Data Management

### Sample Data Organization

```
tests/fixtures/
├── sample_pdfs/
│   ├── simple_text.pdf
│   ├── with_tables.pdf
│   ├── polish_characters.pdf
│   ├── multiple_pages.pdf
│   └── corrupted.pdf
├── sample_markdown/
│   ├── simple_article.md
│   ├── chpl_document.md
│   └── scientific_paper.md
└── test_configs/
    ├── prompts_test.yaml
    └── grobid_config_test.json
```

### Test Data Requirements

1. **PDF Files:**
   - Small test PDFs (< 1MB) for fast tests
   - Real sample PDFs for integration tests
   - Edge case PDFs (empty, corrupted, special characters)

2. **Markdown Files:**
   - Pre-converted markdown for testing indexing
   - Various formats and structures
   - Polish language content

3. **Configuration Files:**
   - Test prompt templates
   - Test GROBID configurations
   - Mock API responses

## Performance Testing

### Benchmark Tests

Add performance benchmarks for critical operations:

1. **PDF Conversion Performance:**
   - Measure conversion time for different PDF sizes
   - Track memory usage
   - Identify bottlenecks

2. **Embedding Generation Performance:**
   - Measure concurrent vs sequential embedding
   - Track API call efficiency
   - Monitor rate limiting

3. **Query Performance:**
   - Measure query response time
   - Test with different collection sizes
   - Track vector search efficiency

### Performance Targets

- PDF conversion: < 5 seconds per page
- Embedding generation: < 1 second per document
- Query response: < 2 seconds for 5 results
- End-to-end pipeline: < 30 seconds for single document

## Security Testing

### Security Test Cases

1. **API Key Handling:**
   - Test API key validation
   - Verify no key leakage in logs
   - Test key format validation

2. **Input Validation:**
   - Test SQL injection attempts (if applicable)
   - Test path traversal attacks
   - Test malicious file uploads

3. **Data Privacy:**
   - Verify no sensitive data in logs
   - Test data sanitization
   - Verify metadata handling

## Regression Testing

### Test Cases for Known Issues

Maintain a regression test suite for previously fixed bugs:

1. **PDF Conversion Issues:**
   - Polish character encoding
   - Table extraction accuracy
   - Page boundary handling

2. **API Integration Issues:**
   - Rate limiting handling
   - Retry logic
   - Error recovery

3. **ChromaDB Issues:**
   - Collection persistence
   - Metadata filtering
   - Query accuracy

## Future Enhancements

1. **Property-based Testing**: Consider `hypothesis` for property-based tests
2. **Performance Testing**: Add performance benchmarks for critical paths
3. **Load Testing**: Test system under load (rate limiting, concurrency)
4. **Snapshot Testing**: Use `pytest-snapshot` for output verification
5. **Mutation Testing**: Use `mutmut` to verify test quality
6. **Visual Regression Testing**: For Streamlit UI components
7. **Contract Testing**: For API integrations
8. **Chaos Engineering**: Test system resilience

## References

- [pytest Documentation](https://docs.pytest.org/)
- [pytest-asyncio Documentation](https://pytest-asyncio.readthedocs.io/)
- [pytest-cov Documentation](https://pytest-cov.readthedocs.io/)
- [Python Testing Best Practices](https://docs.python-guide.org/writing/tests/)

---

## Test Implementation Checklist

### Priority 1: Critical Modules (Must Have)

- [ ] `openrouter.py` - Complete test coverage
- [ ] `chromadbrouter.py` - Complete test coverage
- [ ] `question_answer_module.py` - Core functionality tests
- [ ] `pdf2md.py` - Basic conversion tests

### Priority 2: High Priority Modules

- [ ] `build_index_chromadb.py` - Indexing workflow tests
- [ ] `converters.py` - Batch processing tests
- [ ] `prompts.py` - Template management tests
- [ ] Integration tests for RAG workflow

### Priority 3: Medium Priority Modules

- [ ] `grobid_to_md.py` - GROBID conversion tests
- [ ] `md_file_splitter.py` - Text splitting tests
- [ ] `cli.py` - Command-line interface tests
- [ ] `pdf2md_gemini.py` - Gemini conversion tests

### Priority 4: Lower Priority Modules

- [ ] `logo.py` - Logo display tests
- [ ] Streamlit app tests
- [ ] End-to-end pipeline tests

## Test Coverage Reporting

### Generate Coverage Reports

```bash
# HTML report
pytest --cov=drugs --cov-report=html
# Open htmlcov/index.html

# Terminal report
pytest --cov=drugs --cov-report=term-missing

# XML report (for CI)
pytest --cov=drugs --cov-report=xml
```

### Coverage Analysis

Regularly review coverage reports to:
1. Identify untested code paths
2. Find dead code
3. Prioritize test development
4. Track coverage trends

## Test Maintenance Schedule

### Weekly
- Review test failures
- Update tests for code changes
- Check coverage reports

### Monthly
- Review and update test plan
- Add tests for new features
- Refactor slow tests
- Update test data

### Quarterly
- Comprehensive test review
- Performance benchmark updates
- Security test updates
- Documentation updates

---

**Document Version**: 2.0  
**Last Updated**: 2025  
**Maintainer**: Drugs Package Development Team

