# Drugs - Medical Semantic Search (RAG) System

## Table of Contents

1. [Overview](#overview)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Usage](#usage)
7. [API Reference](#api-reference)
8. [Streamlit Web Application](#streamlit-web-application)
9. [Docker Deployment](#docker-deployment)
10. [Configuration](#configuration)
11. [Testing](#testing)
12. [Project Structure](#project-structure)
13. [Contributing](#contributing)
14. [License](#license)

---

## Overview

**Drugs** is a Python-based Retrieval-Augmented Generation (RAG) system designed for processing and querying medical documentation, specifically:

- **Charakterystyki Produktu Leczniczego (ChPL)** - Polish drug product characteristics
- **Scientific articles** - Research papers on drug response prediction and related topics

The system converts PDF documents to structured markdown, extracts semantic sections using Large Language Models (LLMs), stores them in a vector database (ChromaDB), and enables semantic search with answer validation.

### Key Technologies

- **Python 3.8+**
- **ChromaDB** - Vector database for embeddings
- **OpenRouter API** - LLM access (Gemini, OpenAI embeddings)
- **PyMuPDF** - PDF processing
- **Streamlit** - Web interface
- **Docker** - Containerization

---

## Features

### Core Capabilities

1. **PDF to Markdown Conversion**
   - Preserves tables and Polish characters
   - Supports multiple conversion methods (PyMuPDF, GROBID, Gemini-based)
   - Handles complex document structures

2. **Intelligent Section Extraction**
   - Uses LLMs to automatically split documents into semantic sections
   - Extracts metadata (drug names, active substances, diseases, methods)
   - Structured JSON output

3. **Vector Database Storage**
   - ChromaDB integration with persistent storage
   - OpenRouter embeddings (OpenAI text-embedding-3-large)
   - Concurrent embedding generation
   - Metadata filtering and querying

4. **Semantic Search & Q&A**
   - Natural language queries
   - Context-aware answers
   - Answer validation using judge models
   - Cost tracking

5. **Web Interface**
   - Streamlit-based UI
   - Interactive query interface
   - Context visualization
   - Cost monitoring

---

## Architecture

### System Flow

```
PDF Documents
    ↓
[PDF to Markdown Converter]
    ↓
Markdown Text
    ↓
[LLM Section Extractor]
    ↓
Structured Sections (JSON)
    ↓
[Embedding Generator]
    ↓
[ChromaDB Vector Store]
    ↓
[Semantic Query]
    ↓
[Answer Generation + Validation]
    ↓
Final Answer
```

### Component Diagram

```mermaid
flowchart TD
    PDF(["PDF Documents"])-->PDF2MD[PDF to Markdown]
    PDF2MD-->MD[Markdown Text]
    MD-->LLM[LLM Section Extractor<br/>gemini-2.5-flash]
    LLM-->Sections[Structured Sections]
    Sections-->Embed[Embedding Generator<br/>text-embedding-3-large]
    Embed-->ChromaDB[(ChromaDB<br/>Vector Store)]
    Query[User Query]-->ChromaDB
    ChromaDB-->Results[Search Results]
    Results-->Answer[Answer Generator<br/>gemini-2.5-flash]
    Answer-->Judge[Judge Model<br/>Validation]
    Judge-->Final[Validated Answer]
```

### Data Flow

1. **Indexing Pipeline**
   - PDF → Markdown (preserving structure)
   - Markdown → Sections (LLM-based extraction)
   - Sections → Embeddings (vector generation)
   - Embeddings → ChromaDB (persistent storage)

2. **Query Pipeline**
   - Query → Embedding
   - Embedding → Vector Search
   - Results → Context Building
   - Context + Query → Answer Generation
   - Answer + Context → Validation

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- OpenRouter API key ([Get one here](https://openrouter.ai/keys))
- (Optional) Docker and Docker Compose for containerized deployment

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd drugs
```

### Step 2: Install Dependencies

#### Option A: Install from Source

```bash
cd code/drugs
pip install -e .
```

#### Option B: Install Dependencies Manually

```bash
pip install PyMuPDF pymupdf-layout pymupdf4llm camelot-py[cv] \
    chromadb requests aiohttp tiktoken PyYAML llama-index-core \
    streamlit tqdm
```

### Step 3: Set Environment Variables

```bash
export OPENROUTER_API_KEY="sk-or-your-api-key-here"
```

Or create a `.env` file:

```bash
OPENROUTER_API_KEY=sk-or-your-api-key-here
```

### Step 4: Verify Installation

```bash
python -c "from drugs import logo; logo()"
```

---

## Quick Start

### 1. Convert PDFs to Markdown

```bash
# Using CLI
drugs pdf2md --pdf_dir_path ./sample_data/CHPL --output_path ./output/markdown

# Or using Python
from drugs import pdf2md

markdown_text, output_file = pdf2md.pdf_to_markdown_with_tables(
    pdf_path="sample_data/CHPL/Charakterystyka-11015-2025-03-19-20858_N-2025-04-02.pdf",
    output_path="./output"
)
```

### 2. Index Documents

```bash
# Index markdown files into ChromaDB
drugs index ./sample_data/RAG_input_md --collection drug_documents
```

### 3. Query the Database

```bash
# Ask a question
drugs question "What is the recommended dosage?" --collection drug_documents
```

### 4. Run Web Interface

```bash
cd streamapp
streamlit run app.py
```

Or using Docker:

```bash
docker-compose up
```

---

## Usage

### Python API

#### Example 1: Complete Indexing Workflow

```python
import asyncio
import json
from drugs import pdf2md, openrouter, chromadbrouter, prompts

async def index_drug_document(pdf_path: str):
    """Process a PDF and add it to the vector database."""
    
    # Step 1: Convert PDF to markdown
    markdown_text, _ = pdf2md.pdf_to_markdown_with_tables(pdf_path)
    
    # Step 2: Load section extraction prompt
    split_template = prompts.PromptTemplate.template_from_file(
        template_path="code/drugs/src/drugs/config/prompts.yaml",
        name="splittxt"
    )
    
    # Step 3: Extract sections using LLM
    client = openrouter.OpenRouter()
    filled_prompt = split_template.fill(chpl=markdown_text)
    
    result = await client.send(
        prompt=filled_prompt.prompt,
        model=filled_prompt.model_name,
        **filled_prompt.model_params
    )
    
    # Parse JSON response
    sections = json.loads(result["text"])
    
    # Step 4: Prepare documents for embedding
    documents = []
    ids = []
    metadatas = []
    
    for idx, section in enumerate(sections):
        doc_text = f"{section['section_title']}: {section['content']}"
        documents.append(doc_text)
        ids.append(f"{section['product_name']}_{idx}")
        metadatas.append({
            "drug_name": section["product_name"],
            "section_name": section["section_title"]
        })
    
    # Step 5: Add to ChromaDB
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name="drug_documents"
    )
    
    await embedder.add_documents(
        docs=documents,
        ids=ids,
        metadatas=metadatas,
        concurrent=True
    )
    
    print(f"✓ Indexed {len(documents)} sections")
    print(f"Cost: ${embedder.get_cost_summary()['total']:.5f}")

# Run
asyncio.run(index_drug_document("sample_data/CHPL/example.pdf"))
```

#### Example 2: Query and Answer

```python
import asyncio
from drugs import chromadbrouter, openrouter, prompts

async def answer_question(question: str, drug_name: str = None):
    """Answer a question about drugs using the vector database."""
    
    # Query vector database
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name="drug_documents"
    )
    
    where = {"drug_name": drug_name} if drug_name else None
    
    results = await embedder.query(
        query_text=question,
        n_results=5,
        where=where,
        distance_threshold=0.7
    )
    
    if not results["documents"]:
        return None
    
    # Build context
    context = "\n\n".join([
        f"Section: {meta.get('section_name', 'Unknown')}\n{doc}"
        for doc, meta in zip(results["documents"], results["metadatas"])
    ])
    
    # Generate answer
    answer_template = prompts.PromptTemplate.template_from_file(
        template_path="code/drugs/src/drugs/config/prompts.yaml",
        name="answer"
    )
    
    filled_prompt = answer_template.fill(
        context=context,
        question=question,
        no_info_message="Na podstawie dostarczonego kontekstu nie mogę udzielić odpowiedzi."
    )
    
    client = openrouter.OpenRouter()
    answer_result = await client.send(
        prompt=filled_prompt.prompt,
        model=filled_prompt.model_name,
        **filled_prompt.model_params
    )
    
    return answer_result["text"]

# Run
answer = asyncio.run(answer_question(
    question="What is the recommended dosage?",
    drug_name="Paracetamol"
))
print(answer)
```

#### Example 3: Using the Question-Answer Module

```python
import asyncio
from drugs import question_answer_module

async def main():
    result = await question_answer_module.answer_and_validate(
        question="What disease is DiSyn designed for?",
        collection_name="scientific_articles_split_without_references",
        show_context=True,
        persist_directory="./chroma_store"
    )
    
    print(f"Answer: {result['answer']}")
    print(f"Valid: {result['is_valid']}")
    print(f"Cost: ${result['cost']:.5f}")

asyncio.run(main())
```

### Command Line Interface

The package provides a CLI tool for common operations:

```bash
# Convert PDFs to markdown
drugs pdf2md --pdf_dir_path ./pdfs --output_path ./markdown

# Convert using GROBID
drugs grobid --pdf_dir_path ./pdfs --output_path ./markdown

# Index markdown files
drugs index ./markdown_files --collection my_collection

# Ask a question
drugs question "What is the dosage?" --collection my_collection
```

---

## API Reference

### Core Modules

#### `pdf2md` - PDF to Markdown Converter

**Function:** `pdf_to_markdown_with_tables(pdf_path, output_path=None, separate_pages=False)`

Converts PDF files to markdown format.

**Parameters:**
- `pdf_path` (str): Path to the PDF file
- `output_path` (str, optional): Directory to save markdown file
- `separate_pages` (bool): If True, pages are separated with `---`

**Returns:** `tuple[str, str]` - (markdown_text, output_file_path)

#### `openrouter` - OpenRouter API Client

**Class:** `OpenRouter`

**Methods:**
- `async send(prompt, model, temperature=0.7, system=None, ...)` - Send prompt to LLM
- `async embed(text, model="openai/text-embedding-3-large", ...)` - Generate embeddings
- `get_model_info(model_name)` - Get model information

#### `chromadbrouter` - ChromaDB Integration

**Class:** `ChromaOpenRouterEmbedder`

**Methods:**
- `async embed_text(text, model=..., cost_bucket="embeddings")` - Embed single text
- `async add_documents(docs, ids, metadatas=None, concurrent=True)` - Add documents
- `async query(query_text, n_results=3, where=None, ...)` - Query database
- `get_cost_summary()` - Get cost summary
- `estimate_result_count(where=None)` - Estimate matching documents

#### `prompts` - Prompt Template Management

**Class:** `PromptTemplate`

**Methods:**
- `fill(**fields)` - Fill template with variables
- `template_from_file(template_path, name)` - Load from YAML

**Class:** `Prompt`

Represents a filled prompt ready for use.

#### `question_answer_module` - Q&A with Validation

**Functions:**
- `async validate_question(question)` - Validate question quality
- `async validate_answer(question, answer, context)` - Validate answer
- `async answer_and_validate(question, collection_name, ...)` - Complete Q&A workflow

For detailed API documentation, see [documentation.md](./documentation.md).

---

## Streamlit Web Application

### Features

- **Interactive Query Interface** - Natural language questions
- **Context Visualization** - View supporting and irrelevant context
- **Answer Validation** - Automatic validation using judge models
- **Cost Tracking** - Monitor API costs per query
- **Multiple Collections** - Switch between different document collections
- **Configuration Tab** - Manage API keys and settings
- **Debug Tools** - Test connections and view collection statistics

### Running the Application

#### Local Development

```bash
cd streamapp
streamlit run app.py
```

#### Docker

```bash
docker-compose up
```

Access at: `http://localhost:40126`

### Configuration

The app uses environment variables:
- `OPENROUTER_API_KEY` - Required for LLM access
- `CHROMA_PERSIST_PATH` - Path to ChromaDB storage (default: `./chroma_store`)

### UI Components

1. **Search Tab** - Main query interface
2. **Configuration Tab** - API key management and settings
3. **Debug Tab** - Diagnostic tools and collection info

---

## Docker Deployment

### Building the Image

```bash
docker build -t drugs-app .
```

### Using Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Environment Variables

Create a `.env` file:

```bash
OPENROUTER_API_KEY=sk-or-your-key
PYTHONUNBUFFERED=1
```

### Volume Mounts

The `docker-compose.yml` mounts:
- `./data:/app/data` - Data directory
- `./chromadb:/app/chromadb` - ChromaDB persistent storage

### Port Configuration

Default port: `40126` (mapped to container port `8504`)

---

## Configuration

### Prompt Templates

Prompts are configured in `code/drugs/src/drugs/config/prompts.yaml`:

```yaml
template_name:
  model: "google/gemini-2.5-flash"
  description: "Template description"
  model_params:
    temperature: 0.1
  prompt: |
    Template text with {variables}
```

### Available Templates

- **splittxt** - Extract sections from ChPL documents
- **splittxt2/splittxt3** - Split scientific articles into chunks
- **answer/answer2/answer3/answer4** - Answer questions based on context
- **judge/judge2/judge3/judge4/judge5** - Validate answers
- **alko** - Validate question quality

### ChromaDB Configuration

Default settings:
- **Persist Directory**: `./chroma_store`
- **Collection Name**: `scientific_articles_split_without_references`
- **Embedding Model**: `openai/text-embedding-3-large`

### Cost Tracking

The system tracks costs in two buckets:
- **embeddings** - Costs for generating embeddings
- **queries** - Costs for query embeddings and LLM calls

Access cost summary:
```python
embedder = chromadbrouter.ChromaOpenRouterEmbedder()
summary = embedder.get_cost_summary()
print(f"Total: ${summary['total']:.5f}")
```

---

## Testing

### Running Tests

```bash
# Install test dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=drugs --cov-report=html

# Run specific test file
pytest tests/unit/test_pdf2md.py
```

### Test Structure

```
tests/
├── unit/              # Unit tests
├── integration/       # Integration tests
├── fixtures/          # Test data
└── helpers/           # Test utilities
```

For detailed testing documentation, see [TESTING_PLAN.md](./TESTING_PLAN.md).

---

## Project Structure

```
drugs/
├── code/
│   └── drugs/
│       ├── src/
│       │   └── drugs/
│       │       ├── __init__.py
│       │       ├── pdf2md.py              # PDF conversion
│       │       ├── openrouter.py         # OpenRouter client
│       │       ├── chromadbrouter.py      # ChromaDB integration
│       │       ├── prompts.py            # Prompt management
│       │       ├── question_answer_module.py  # Q&A workflow
│       │       ├── converters.py         # Batch converters
│       │       ├── build_index_chromadb.py    # Indexing
│       │       ├── cli.py                 # Command-line interface
│       │       └── config/
│       │           └── prompts.yaml        # Prompt templates
│       ├── tests/                         # Test suite
│       └── setup.py                       # Package setup
├── streamapp/
│   ├── app.py                            # Streamlit app
│   ├── file_helper.py                    # File utilities
│   └── requirements.txt                   # App dependencies
├── sample_data/                          # Sample documents
├── chromadb/                             # ChromaDB storage
├── Dockerfile                            # Docker image
├── docker-compose.yml                    # Docker Compose config
├── README.md                             # Basic README
├── documentation.md                      # Detailed API docs
├── design.md                             # Design documentation
├── TESTING_PLAN.md                       # Testing strategy
└── PROJECT_DOCUMENTATION.md              # This file
```

---

## Contributing

### Development Setup

1. Fork the repository
2. Create a feature branch
3. Install development dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
4. Make changes and add tests
5. Run tests and linting:
   ```bash
   pytest
   black .
   flake8
   ```
6. Submit a pull request

### Code Style

- Follow PEP 8
- Use `black` for formatting
- Use type hints where appropriate
- Write docstrings for all public functions

### Team

- **Mentor**: Mateusz Bednarski
- **Team Members**:
  - Dorota Danielak
  - Ewa Militowska
  - Monika Fajfer-Jakubek
  - Konrad J. Dębski

---

## License

See project license file.

---

## Additional Resources

- [OpenRouter Documentation](https://openrouter.ai/docs)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [PyMuPDF Documentation](https://pymupdf.readthedocs.io/)

---

## Version

Current version: **0.0.3**

---

## Support

For issues, questions, or contributions, please use the project's issue tracker or contact the development team.

---

**Last Updated**: 2025

