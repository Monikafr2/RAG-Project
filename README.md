# Drugs - Medical Semantic Search (RAG) System

A Python-based Retrieval-Augmented Generation (RAG) system for processing and querying medical documentation, including Polish drug product characteristics (ChPL) and scientific articles on drug response prediction.

## 🚀 Quick Start

```bash
# Install
cd code/drugs
pip install -e .

# Set API key
export OPENROUTER_API_KEY="sk-or-your-key"

# Convert PDFs to markdown
drugs pdf2md --pdf_dir_path ./sample_data/CHPL --output_path ./output

# Index documents
drugs index ./output --collection drug_documents

# Query
drugs question "What is the recommended dosage?" --collection drug_documents

# Run web interface
cd streamapp && streamlit run app.py
```

## 📋 Features

- **PDF to Markdown Conversion** - Preserves tables and Polish characters
- **Intelligent Section Extraction** - LLM-based document structuring
- **Vector Database Storage** - ChromaDB with OpenRouter embeddings
- **Semantic Search & Q&A** - Natural language queries with answer validation
- **Web Interface** - Streamlit-based interactive UI
- **Cost Tracking** - Monitor API usage and costs

## 📚 Documentation

- **[Complete Project Documentation](./PROJECT_DOCUMENTATION.md)** - Comprehensive guide
- **[API Documentation](./documentation.md)** - Detailed API reference
- **[Design Documentation](./design.md)** - System architecture
- **[Testing Plan](./TESTING_PLAN.md)** - Testing strategy

## 🏗️ Architecture

```
PDF → Markdown → Section Extraction (LLM) → Embeddings → ChromaDB → Query → Results
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- OpenRouter API key ([Get one here](https://openrouter.ai/keys))

### Install Dependencies

```bash
pip install PyMuPDF pymupdf-layout pymupdf4llm camelot-py[cv] \
    chromadb requests aiohttp tiktoken PyYAML llama-index-core \
    streamlit tqdm
```

Or install from source:

```bash
cd code/drugs
pip install -e .
```

## 🐳 Docker Deployment

```bash
# Using Docker Compose
docker-compose up

# Access at http://localhost:40126
```

## 📖 Usage Examples

### Python API

```python
import asyncio
from drugs import question_answer_module

async def main():
    result = await question_answer_module.answer_and_validate(
        question="What disease is DiSyn designed for?",
        collection_name="scientific_articles_split_without_references"
    )
    print(f"Answer: {result['answer']}")
    print(f"Valid: {result['is_valid']}")

asyncio.run(main())
```

### Command Line

```bash
# Convert PDFs
drugs pdf2md --pdf_dir_path ./pdfs --output_path ./markdown

# Index documents
drugs index ./markdown --collection my_collection

# Ask questions
drugs question "Your question here" --collection my_collection
```

## 🧪 Testing

```bash
# Install test dependencies
pip install -e ".[dev]"

# Run tests
pytest

# With coverage
pytest --cov=drugs --cov-report=html
```

## 📁 Project Structure

```
drugs/
├── code/drugs/          # Main package
├── streamapp/          # Streamlit web app
├── sample_data/        # Sample documents
├── chromadb/           # Vector database storage
└── tests/              # Test suite
```

## 👥 Team

**Mentor**: Mateusz Bednarski

- Dorota Danielak
- Ewa Militowska
- Monika Fajfer-Jakubek
- Konrad J. Dębski

## 📊 Project Board

[ClickUp Board](https://app.clickup.com/90151851303/v/b/6-901516878090-2)

## 📝 License

See project license file.

## 🔗 Additional Resources

- [OpenRouter Documentation](https://openrouter.ai/docs)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

**Version**: 0.0.3

For detailed documentation, see [PROJECT_DOCUMENTATION.md](./PROJECT_DOCUMENTATION.md).

