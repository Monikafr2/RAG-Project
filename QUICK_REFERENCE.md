# Quick Reference Guide

## Installation

```bash
cd code/drugs
pip install -e .
export OPENROUTER_API_KEY="sk-or-your-key"
```

## Common Commands

### PDF Conversion
```bash
# PyMuPDF method
drugs pdf2md --pdf_dir_path ./pdfs --output_path ./markdown

# GROBID method
drugs grobid --pdf_dir_path ./pdfs --output_path ./markdown
```

### Indexing
```bash
drugs index ./markdown_files --collection collection_name
```

### Querying
```bash
drugs question "Your question" --collection collection_name
```

## Python API Quick Examples

### 1. Convert PDF to Markdown
```python
from drugs import pdf2md

text, file = pdf2md.pdf_to_markdown_with_tables("file.pdf")
```

### 2. Generate Embedding
```python
import asyncio
from drugs import openrouter

async def embed():
    client = openrouter.OpenRouter()
    result = await client.embed("text to embed")
    return result["embedding"]

asyncio.run(embed())
```

### 3. Add Documents to ChromaDB
```python
import asyncio
from drugs import chromadbrouter

async def add_docs():
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name="my_collection"
    )
    await embedder.add_documents(
        docs=["Document 1", "Document 2"],
        ids=["doc1", "doc2"],
        metadatas=[{"source": "pdf1"}, {"source": "pdf2"}]
    )

asyncio.run(add_docs())
```

### 4. Query Vector Database
```python
import asyncio
from drugs import chromadbrouter

async def query():
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name="my_collection"
    )
    results = await embedder.query(
        query_text="What is the dosage?",
        n_results=5
    )
    return results

asyncio.run(query())
```

### 5. Complete Q&A Workflow
```python
import asyncio
from drugs import question_answer_module

async def qa():
    result = await question_answer_module.answer_and_validate(
        question="What disease is X designed for?",
        collection_name="scientific_articles_split_without_references"
    )
    print(result["answer"])

asyncio.run(qa())
```

## Configuration

### Environment Variables
```bash
OPENROUTER_API_KEY=sk-or-your-key
CHROMA_PERSIST_PATH=./chroma_store
```

### Prompt Templates
Location: `code/drugs/src/drugs/config/prompts.yaml`

Key templates:
- `splittxt` - ChPL section extraction
- `splittxt2/splittxt3` - Scientific article chunking
- `answer` - Answer generation
- `judge` - Answer validation
- `alko` - Question validation

## Cost Tracking

```python
from drugs import chromadbrouter

embedder = chromadbrouter.ChromaOpenRouterEmbedder()
summary = embedder.get_cost_summary()
print(f"Embeddings: ${summary['embeddings']:.5f}")
print(f"Queries: ${summary['queries']:.5f}")
print(f"Total: ${summary['total']:.5f}")
```

## Streamlit App

```bash
cd streamapp
streamlit run app.py
```

Or with Docker:
```bash
docker-compose up
```

Access at: `http://localhost:40126`

## Common Issues

### API Key Error
```bash
export OPENROUTER_API_KEY="sk-or-your-key"
```

### Import Error
```bash
# Make sure package is installed
pip install -e code/drugs

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/code/drugs/src"
```

### ChromaDB Permission Error
```bash
# Ensure write permissions
chmod -R 755 ./chroma_store
```

## File Paths

- Package source: `code/drugs/src/drugs/`
- Prompts config: `code/drugs/src/drugs/config/prompts.yaml`
- Streamlit app: `streamapp/app.py`
- ChromaDB storage: `chromadb/` or `code/drugs/src/chroma_store/`
- Sample data: `sample_data/`

## Models Used

- **Section Extraction**: `google/gemini-2.5-flash`
- **Answer Generation**: `google/gemini-2.5-flash`
- **Answer Validation**: `google/gemini-2.0-flash-lite-001` or `google/gemini-2.5-flash`
- **Embeddings**: `openai/text-embedding-3-large`

## Collection Names

Common collections:
- `scientific_articles_split_without_references` - GROBID processed articles
- `scientific_articles_gemini3` - Gemini 3 processed articles
- `drug_documents` - ChPL documents

