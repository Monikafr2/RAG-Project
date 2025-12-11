# Drugs Package Documentation

## Overview

The **drugs** package is a Python library for processing drug documentation (Charakterystyki Produktu Leczniczego - ChPL) from PDF files, extracting structured information using LLMs, and storing them in a vector database for semantic search and question answering.

### Key Features

- **PDF to Markdown Conversion**: Converts PDF documents to markdown format while preserving tables and Polish characters
- **Section Extraction**: Uses LLMs to automatically split documents into structured sections
- **Vector Storage**: Stores document sections as embeddings in ChromaDB for semantic search
- **Cost Tracking**: Monitors and tracks API costs for OpenRouter usage
- **Question Answering**: Query the database to answer questions about drug information

### Architecture

```
PDF → Markdown → Section Extraction (LLM) → Embeddings → ChromaDB → Query → Results
```

---

## Installation

### Prerequisites

```bash
pip install chromadb PyMuPDF camelot-py openpyxl tiktoken requests aiohttp pyyaml tqdm
```

### Environment Variables

Set the OpenRouter API key:

```bash
export OPENROUTER_API_KEY="sk-or-..."
```

---

## Module Reference

### 1. `pdf2md` - PDF to Markdown Converter

Converts PDF files to markdown format while preserving tables and Polish characters using PyMuPDF (fitz) and Camelot.

#### Functions

##### `pdf_to_markdown_with_tables(pdf_path, output_path=None, separate_pages=False)`

Converts a PDF file to markdown format.

**Parameters:**
- `pdf_path` (str): Path to the PDF file
- `output_path` (str, optional): Directory path to save the markdown file
- `separate_pages` (bool): If `True`, pages are separated with `---`

**Returns:**
- `tuple[str, str]`: Tuple containing `(markdown_text, output_file_path)`

**Raises:**
- `FileNotFoundError`: If the input file is not found
- `ValueError`: If the input file is not a PDF or output path is invalid

**Example:**

```python
from drugs import pdf2md

# Convert PDF to markdown
markdown_text, output_file = pdf2md.pdf_to_markdown_with_tables(
    pdf_path="sample_data/Charakterystyka-11015-2025-03-19-20858_N-2025-04-02.pdf",
    output_path="./output",
    separate_pages=False
)

print(f"Converted {len(markdown_text)} characters")
print(f"Saved to: {output_file}")
```

---

### 2. `openrouter` - OpenRouter API Client

Provides an async client for OpenRouter API with cost tracking, token counting, and automatic retry logic.

#### Classes

##### `OpenRouter`

Main client for interacting with OpenRouter API.

**Methods:**

###### `__init__()`

Initializes the OpenRouter client. Reads API key from `OPENROUTER_API_KEY` environment variable.

**Raises:**
- `ValueError`: If API key is missing or invalid

###### `async send(prompt, model, temperature=0.7, system=None, extra_params=None, max_retries=5, initial_backoff=1.0, max_backoff=10.0, timeout=90)`

Sends a prompt to OpenRouter API asynchronously.

**Parameters:**
- `prompt` (str, optional): User prompt text
- `model` (str): Model name (e.g., `"google/gemini-2.5-flash"`)
- `temperature` (float): Temperature for generation (default: 0.7)
- `system` (str, optional): System prompt
- `extra_params` (dict, optional): Additional parameters for the API call
- `max_retries` (int): Maximum number of retry attempts (default: 5)
- `initial_backoff` (float): Initial backoff time in seconds (default: 1.0)
- `max_backoff` (float): Maximum backoff time in seconds (default: 10.0)
- `timeout` (int): Request timeout in seconds (default: 90)

**Returns:**
- `dict`: Dictionary with keys:
  - `text` (str): Generated text
  - `usage` (dict): Token usage information
  - `cost` (float): Cost of the request

**Example:**

```python
import asyncio
from drugs import openrouter

async def main():
    client = openrouter.OpenRouter()
    
    result = await client.send(
        prompt="What are the side effects of this medication?",
        model="google/gemini-2.5-flash",
        temperature=0.1,
        system="You are a medical assistant."
    )
    
    print(result["text"])
    print(f"Tokens used: {result['usage']['total_tokens']}")
    print(f"Cost: ${result['cost']:.5f}")

asyncio.run(main())
```

###### `async embed(text, model="openai/text-embedding-3-large", max_retries=5, initial_backoff=1.0, max_backoff=10.0, timeout=90)`

Generates embeddings for text using OpenRouter API.

**Parameters:**
- `text` (str): Text to embed
- `model` (str): Embedding model name (default: `"openai/text-embedding-3-large"`)
- `max_retries` (int): Maximum retry attempts
- `initial_backoff` (float): Initial backoff time
- `max_backoff` (float): Maximum backoff time
- `timeout` (int): Request timeout

**Returns:**
- `dict`: Dictionary with keys:
  - `embedding` (list[float]): Embedding vector
  - `usage` (dict): Token usage information
  - `cost` (float): Cost of the request

**Example:**

```python
import asyncio
from drugs import openrouter

async def main():
    client = openrouter.OpenRouter()
    
    result = await client.embed(
        text="This is a sample text to embed.",
        model="openai/text-embedding-3-large"
    )
    
    print(f"Embedding dimension: {len(result['embedding'])}")
    print(f"Cost: ${result['cost']:.5f}")

asyncio.run(main())
```

###### `get_model_info(model_name)`

Gets information about a specific model.

**Parameters:**
- `model_name` (str): Name of the model

**Returns:**
- `dict | None`: Model information dictionary or `None` if not found

---

### 3. `chromadbrouter` - ChromaDB and OpenRouter Integration

Integration layer between OpenRouter embeddings and ChromaDB for persistent vector storage.

#### Classes

##### `ChromaOpenRouterEmbedder`

Manages ChromaDB collections with OpenRouter embeddings.

**Methods:**

###### `__init__(collection_name="default_collection", persist_directory="./chroma_store")`

Initializes the embedder with a ChromaDB collection.

**Parameters:**
- `collection_name` (str): Name of the ChromaDB collection
- `persist_directory` (str, optional): Directory for persistent storage

**Example:**

```python
from drugs import chromadbrouter

embedder = chromadbrouter.ChromaOpenRouterEmbedder(
    collection_name="drug_documents",
    persist_directory="./chroma_store"
)
```

###### `async embed_text(text, model="openai/text-embedding-3-large", cost_bucket="embeddings")`

Generates an embedding for a single text.

**Parameters:**
- `text` (str): Input text
- `model` (str): Embedding model name
- `cost_bucket` (str): Cost tracking bucket (`"embeddings"` or `"queries"`)

**Returns:**
- `dict`: Dictionary with `embedding`, `usage`, and `cost`

**Example:**

```python
import asyncio
from drugs import chromadbrouter

async def main():
    embedder = chromadbrouter.ChromaOpenRouterEmbedder()
    
    result = await embedder.embed_text(
        text="Section title: Composition. Content: Active ingredient: 10mg"
    )
    
    print(f"Embedding generated, cost: ${result['cost']:.5f}")

asyncio.run(main())
```

###### `async add_documents(docs, ids, metadatas=None, model="openai/text-embedding-3-large", concurrent=True)`

Adds multiple documents to the collection with embeddings.

**Parameters:**
- `docs` (List[str]): List of document texts
- `ids` (List[str]): List of unique IDs for each document
- `metadatas` (List[Dict], optional): List of metadata dictionaries
- `model` (str): Embedding model name
- `concurrent` (bool): If `True`, embeddings are generated concurrently

**Example:**

```python
import asyncio
from drugs import chromadbrouter

async def main():
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name="drug_sections"
    )
    
    documents = [
        "Section: Composition. Active ingredient: 10mg paracetamol.",
        "Section: Dosage. Take 1-2 tablets every 6 hours.",
        "Section: Storage. Store at room temperature."
    ]
    
    ids = ["doc_1", "doc_2", "doc_3"]
    
    metadatas = [
        {"drug_name": "Paracetamol", "section_name": "Composition"},
        {"drug_name": "Paracetamol", "section_name": "Dosage"},
        {"drug_name": "Paracetamol", "section_name": "Storage"}
    ]
    
    await embedder.add_documents(
        docs=documents,
        ids=ids,
        metadatas=metadatas,
        concurrent=True
    )
    
    print(f"Added {len(documents)} documents")
    print(f"Cost summary: {embedder.get_cost_summary()}")

asyncio.run(main())
```

###### `async query(query_text=None, n_results=3, where=None, where_document=None, model="openai/text-embedding-3-large", distance_threshold=None, prune_irrelevant=False)`

Performs semantic search on the collection.

**Parameters:**
- `query_text` (str, optional): Query text to search for
- `n_results` (int): Number of results to return (default: 3)
- `where` (dict, optional): Metadata filter (e.g., `{"drug_name": "Paracetamol"}`)
- `where_document` (dict, optional): Document content filter
- `model` (str): Embedding model name
- `distance_threshold` (float, optional): Maximum distance for results
- `prune_irrelevant` (bool): If `True`, removes results above threshold from collection

**Returns:**
- `dict`: Dictionary with keys:
  - `ids` (List[str]): Document IDs
  - `documents` (List[str]): Document texts
  - `metadatas` (List[dict]): Metadata dictionaries
  - `distances` (List[float]): Distance scores
  - `query_embedding` (list[float]): Query embedding vector
  - `cost` (float): Query cost
  - `pruned_ids` (List[str]): IDs of pruned documents
  - `pruned_count` (int): Number of pruned documents

**Example:**

```python
import asyncio
from drugs import chromadbrouter

async def main():
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name="drug_sections"
    )
    
    # Query by text
    results = await embedder.query(
        query_text="What is the recommended dosage?",
        n_results=5,
        distance_threshold=0.5
    )
    
    print(f"Found {len(results['documents'])} results:")
    for doc, distance in zip(results['documents'], results['distances']):
        print(f"Distance: {distance:.3f} - {doc[:100]}...")
    
    # Query with metadata filter
    results = await embedder.query(
        query_text="storage conditions",
        where={"drug_name": "Paracetamol"},
        n_results=3
    )
    
    print(f"\nFiltered results: {len(results['documents'])}")
    
    print(f"\nTotal cost: ${embedder.get_cost_summary()['total']:.5f}")

asyncio.run(main())
```

###### `get_cost_summary()`

Returns accumulated cost summary.

**Returns:**
- `dict`: Dictionary with `embeddings`, `queries`, and `total` costs

**Example:**

```python
cost_summary = embedder.get_cost_summary()
print(f"Embeddings: ${cost_summary['embeddings']:.5f}")
print(f"Queries: ${cost_summary['queries']:.5f}")
print(f"Total: ${cost_summary['total']:.5f}")
```

###### `estimate_result_count(where=None, where_document=None)`

Estimates the number of documents matching filters.

**Parameters:**
- `where` (dict, optional): Metadata filter
- `where_document` (dict, optional): Document content filter

**Returns:**
- `int`: Number of matching documents

**Example:**

```python
count = embedder.estimate_result_count(
    where={"drug_name": "Paracetamol"}
)
print(f"Found {count} documents for Paracetamol")
```

###### `show_metadata_fields()`

Prints all metadata fields present in the collection.

**Example:**

```python
embedder.show_metadata_fields()
# Output: [ INFO ] Metadata fields in 'drug_sections': {'drug_name', 'section_name'}
```

---

### 4. `prompts` - Prompt Template Management

Manages prompt templates loaded from YAML files.

#### Classes

##### `PromptTemplate`

Template for filling prompts with variables.

**Methods:**

###### `__init__(template, name, model_name, model_params)`

Initializes a prompt template.

**Parameters:**
- `template` (str): Template string with `{field_name}` placeholders
- `name` (str): Template name
- `model_name` (str): Default model name
- `model_params` (dict): Default model parameters

###### `fill(**fields) -> Prompt`

Fills the template with provided fields.

**Parameters:**
- `**fields`: Keyword arguments matching template field names

**Returns:**
- `Prompt`: Filled prompt object

**Raises:**
- `ValueError`: If required fields are missing

**Example:**

```python
from drugs import prompts

template = prompts.PromptTemplate(
    template="Answer this question: {question}",
    name="qa_template",
    model_name="google/gemini-2.5-flash",
    model_params={"temperature": 0.1}
)

filled_prompt = template.fill(question="What is the dosage?")
print(filled_prompt.prompt)
# Output: "Answer this question: What is the dosage?"
```

###### `template_from_file(template_path, name) -> PromptTemplate`

Loads a template from a YAML file.

**Parameters:**
- `template_path` (str): Path to YAML file
- `name` (str): Template name in the YAML file

**Returns:**
- `PromptTemplate`: Loaded template

**Raises:**
- `FileNotFoundError`: If the file is not found
- `ValueError`: If the template name is not found

**Example:**

```python
from drugs import prompts

# Load template from prompts.yaml
template = prompts.PromptTemplate.template_from_file(
    template_path="code/drugs/src/drugs/config/prompts.yaml",
    name="splittxt"
)

# Fill template
filled = template.fill(chpl="<document content here>")

print(f"Model: {filled.model_name}")
print(f"Prompt length: {len(filled.prompt)}")
```

##### `Prompt`

Represents a filled prompt ready for use.

**Attributes:**
- `name` (str): Template name
- `prompt` (str): Filled prompt text
- `model_name` (str): Model name to use
- `model_params` (dict): Model parameters

**Example:**

```python
from drugs import prompts

template = prompts.PromptTemplate(
    template="Context: {context}\nQuestion: {question}",
    name="qa",
    model_name="google/gemini-2.5-flash",
    model_params={"temperature": 0.1}
)

filled = template.fill(
    context="This medication contains 10mg of active ingredient.",
    question="What is the active ingredient amount?"
)

# Use with OpenRouter
import asyncio
from drugs import openrouter

async def main():
    client = openrouter.OpenRouter()
    result = await client.send(
        prompt=filled.prompt,
        model=filled.model_name,
        **filled.model_params
    )
    print(result["text"])

asyncio.run(main())
```

---

## Complete Workflow Examples

### Example 1: Indexing a Drug Document

Complete workflow for processing a PDF document and adding it to the vector database.

```python
import asyncio
import json
from drugs import pdf2md, openrouter, chromadbrouter, prompts

async def index_drug_document(pdf_path: str):
    """Process a PDF document and add it to the vector database."""
    
    # Step 1: Convert PDF to markdown
    print("Step 1: Converting PDF to markdown...")
    markdown_text, _ = pdf2md.pdf_to_markdown_with_tables(pdf_path)
    
    # Step 2: Load section extraction prompt
    print("Step 2: Loading section extraction prompt...")
    split_template = prompts.PromptTemplate.template_from_file(
        template_path="code/drugs/src/drugs/config/prompts.yaml",
        name="splittxt"
    )
    
    # Step 3: Extract sections using LLM
    print("Step 3: Extracting sections...")
    client = openrouter.OpenRouter()
    filled_prompt = split_template.fill(chpl=markdown_text)
    
    result = await client.send(
        prompt=filled_prompt.prompt,
        model=filled_prompt.model_name,
        **filled_prompt.model_params
    )
    
    # Parse JSON response
    sections = json.loads(result["text"])
    print(f"Extracted {len(sections)} sections")
    
    # Step 4: Prepare documents for embedding
    print("Step 4: Preparing documents for embedding...")
    documents = []
    ids = []
    metadatas = []
    
    for idx, section in enumerate(sections):
        # Format: "section_name: section_content"
        doc_text = f"{section['section_title']}: {section['content']}"
        documents.append(doc_text)
        ids.append(f"{section['product_name']}_{idx}")
        metadatas.append({
            "drug_name": section["product_name"],
            "section_name": section["section_title"]
        })
    
    # Step 5: Add to ChromaDB
    print("Step 5: Adding to vector database...")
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
    print(f"Cost summary: {embedder.get_cost_summary()}")
    
    return sections

# Usage
asyncio.run(index_drug_document(
    "sample_data/Charakterystyka-11015-2025-03-19-20858_N-2025-04-02.pdf"
))
```

### Example 2: Querying the Database

Query the vector database to answer questions about drugs.

```python
import asyncio
from drugs import chromadbrouter, openrouter, prompts

async def answer_question(question: str, drug_name: str = None):
    """Answer a question about drugs using the vector database."""
    
    # Step 1: Query vector database
    print(f"Question: {question}")
    
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name="drug_documents"
    )
    
    # Build query filters
    where = {"drug_name": drug_name} if drug_name else None
    
    results = await embedder.query(
        query_text=question,
        n_results=5,
        where=where,
        distance_threshold=0.7
    )
    
    if not results["documents"]:
        print("No relevant documents found.")
        return None
    
    # Step 2: Build context from results
    context = "\n\n".join([
        f"Section: {meta.get('section_name', 'Unknown')}\n{doc}"
        for doc, meta in zip(results["documents"], results["metadatas"])
    ])
    
    print(f"Found {len(results['documents'])} relevant sections")
    
    # Step 3: Load answer prompt template
    answer_template = prompts.PromptTemplate.template_from_file(
        template_path="code/drugs/src/drugs/config/prompts.yaml",
        name="answer"
    )
    
    # Step 4: Generate answer
    filled_prompt = answer_template.fill(
        context=context,
        question=question,
        no_info_message="Na podstawie dostarczonego kontekstu nie mogę udzielić odpowiedzi na to pytanie."
    )
    
    client = openrouter.OpenRouter()
    answer_result = await client.send(
        prompt=filled_prompt.prompt,
        model=filled_prompt.model_name,
        **filled_prompt.model_params
    )
    
    answer = answer_result["text"]
    
    print(f"\nAnswer:\n{answer}")
    print(f"\nTotal cost: ${embedder.get_cost_summary()['total']:.5f}")
    
    return answer

# Usage
asyncio.run(answer_question(
    question="What is the recommended dosage?",
    drug_name="Paracetamol"
))
```

### Example 3: Validation with Judge Model

Validate answers using a judge model.

```python
import asyncio
from drugs import chromadbrouter, openrouter, prompts

async def validate_answer(question: str, answer: str, context: str):
    """Validate an answer using a judge model."""
    
    judge_template = prompts.PromptTemplate.template_from_file(
        template_path="code/drugs/src/drugs/config/prompts.yaml",
        name="judge"
    )
    
    filled_prompt = judge_template.fill(
        context=context,
        question=question,
        answer=answer
    )
    
    client = openrouter.OpenRouter()
    result = await client.send(
        prompt=filled_prompt.prompt,
        model=filled_prompt.model_name,
        **filled_prompt.model_params
    )
    
    validation = result["text"].strip().upper()
    
    if "POPRAWNE" in validation:
        print("✓ Answer is VALID")
        return True
    else:
        print("✗ Answer is INVALID")
        return False

# Usage
asyncio.run(validate_answer(
    question="What is the dosage?",
    answer="The recommended dosage is 1-2 tablets every 6 hours.",
    context="Section: Dosage. Take 1-2 tablets every 6 hours. Do not exceed 6 tablets per day."
))
```

---

## Configuration

### Prompts Configuration

Prompts are stored in `code/drugs/src/drugs/config/prompts.yaml`. The file structure:

```yaml
template_name:
  model: "model_name"
  description: "Template description"
  model_params:
    temperature: 0.1
  prompt: |
    Template text with {variables}
```

Available templates:
- **splittxt**: Extracts sections from ChPL documents
- **answer**: Answers questions based on context
- **judge**: Validates answer correctness

---

## Best Practices

1. **Cost Management**: Always check cost summaries after batch operations
   ```python
   cost = embedder.get_cost_summary()
   print(f"Total cost: ${cost['total']:.5f}")
   ```

2. **Concurrent Embeddings**: Use `concurrent=True` for faster batch processing
   ```python
   await embedder.add_documents(docs, ids, concurrent=True)
   ```

3. **Distance Thresholds**: Use appropriate distance thresholds to filter irrelevant results
   ```python
   results = await embedder.query(
       query_text=question,
       distance_threshold=0.7  # Adjust based on your needs
   )
   ```

4. **Metadata Filtering**: Use metadata filters to narrow down searches
   ```python
   results = await embedder.query(
       query_text=question,
       where={"drug_name": "Specific Drug"}
   )
   ```

5. **Error Handling**: Always handle errors when processing documents
   ```python
   try:
       markdown, _ = pdf2md.pdf_to_markdown_with_tables(pdf_path)
   except FileNotFoundError:
       print("PDF file not found")
   except ValueError as e:
       print(f"Error: {e}")
   ```

---

## Troubleshooting

### Common Issues

1. **API Key Error**
   - **Symptom**: `ValueError: OPENROUTER_API_KEY is not set`
   - **Solution**: Set the environment variable: `export OPENROUTER_API_KEY="sk-or-..."`

2. **Import Errors**
   - **Symptom**: `ModuleNotFoundError: No module named 'drugs'`
   - **Solution**: Ensure the package is installed or add the source directory to `PYTHONPATH`

3. **ChromaDB Connection Issues**
   - **Symptom**: Permission errors when creating persistent directory
   - **Solution**: Ensure write permissions for the `persist_directory`

4. **PDF Conversion Issues**
   - **Symptom**: Tables are missing or malformed
   - **Solution**: Ensure `camelot-py` and `ghostscript` are properly installed

---

## Version

Current version: **0.0.1**

---

## License

See project license file.

