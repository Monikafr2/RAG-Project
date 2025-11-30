import asyncio
import re, json
from pathlib import Path
from . import openrouter, chromadbrouter, prompts, md_file_splitter


def sanitize_metadata(data: dict):
    """
    Sanitizes metadata by replacing None values with empty strings and
    converting lists/dicts to JSON strings.

    Args:
        data (dict): The metadata to sanitize.

    Returns:
        dict: The sanitized metadata.
    """
    cleaned = {}
    for k, v in data.items():
        if v is None:
            cleaned[k] = ""
        elif isinstance(v, (list, dict)):
            cleaned[k] = json.dumps(v)
        else:
            cleaned[k] = v
    return cleaned

async def index_large_scientific_article(MD_path: str, 
                                   collection_name: str = "scientific_articles_split_without_references",
                                   max_pre_chunk_size: int = 24000):

    print("Step 1: Reading markdown text...")
    markdown_text = open(MD_path, "r", encoding="utf-8").read()
    print(f"  ✓ Loaded {len(markdown_text)} characters")

    # NEW STEP — pre-split BEFORE sending to LLM
    print(f"Step 1.5: pre-splitting markdown into <= {max_pre_chunk_size} char segments")
    raw_chunks = md_file_splitter.split_raw_markdown(markdown_text, max_size=max_pre_chunk_size)
    print(f"  ✓ MD split into {len(raw_chunks)} raw blocks")

    # Load prompt
    print("Step 2: Loading chunking prompt...")
    split_template = prompts.PromptTemplate.template_from_file(
        template_path="drugs/config/prompts.yaml",
        name="splittxt3"
    )

    print("Step 3: Extracting semantic chunks from each block...")
    client = openrouter.OpenRouter()

    semantic_chunks = []
    total_calls = 0

    for i, raw_chunk in enumerate(raw_chunks, 1):
        print(f"  - Processing raw block {i}/{len(raw_chunks)} ({len(raw_chunk)} chars)")

        filled_prompt = split_template.fill(article_text=raw_chunk)

        result = await client.send(
            prompt=filled_prompt.prompt,
            model=filled_prompt.model_name,
            **filled_prompt.model_params
        )

        raw = result["text"].strip()
        clean = re.sub(r"```(?:json)?", "", raw)
        clean = re.sub(r"```", "", clean)
        clean = clean.strip()

        try:
            local_chunks = json.loads(clean)
        except Exception:
            print("!! JSON decode error on block", i)
            continue

        for ch in local_chunks:
            ch["chunk_position"] = len(semantic_chunks) + 1

        semantic_chunks.extend(local_chunks)
        total_calls += 1

    print(f"  ✓ Total semantic chunks: {len(semantic_chunks)}")
    print(f"  ✓ LLM calls: {total_calls}")
    article_title = semantic_chunks[0].get("article_title", "Unknown")
    
    # Step 4: Prepare documents for ChromaDB
    print("Step 4: Preparing documents for embedding...")
    documents = []
    ids = []
    metadatas = []
    
    for idx, chunk in enumerate(semantic_chunks):
        # Compose document text with section/subsection
        doc_text = chunk.get("section", "Unknown")
        if chunk.get("subsection"):
            doc_text += f" - {chunk['subsection']}"
        doc_text += f": {chunk.get('content', '')}"
        documents.append(doc_text)
        
        chunk_id = chunk.get("chunk_id", f"chunk-{idx}")
        ids.append(chunk_id)
        
        metadatas.append(sanitize_metadata({
            "article_title": chunk.get("article_title", ""),
            "model_name": chunk.get("model_name", ""),
            "disease_name": chunk.get("disease_name", ""),
            "chunk_id": chunk_id,
            "section": chunk.get("section", ""),
            "subsection": chunk.get("subsection", ""),
            "section_hierarchy": chunk.get("section_hierarchy", ""),
            "chunk_position": chunk.get("chunk_position", idx + 1),
            "chunk_type": chunk.get("chunk_type", "content"),
            "word_count": chunk.get("word_count", 0),
            "diseases": chunk.get("diseases", ""),
            "drugs": chunk.get("drugs", ""),
            "methods": chunk.get("methods", ""),
            "datasets": chunk.get("datasets", ""),
            "references_figures": chunk.get("references_figures", ""),
            "context_before": chunk.get("context_before", "") or "",
            "context_after": chunk.get("context_after", "") or ""
        }))
    
    print(f"  ✓ Prepared {len(documents)} documents for ChromaDB")
    
    # Step 5: Add to ChromaDB
    print(f"Step 5: Adding to ChromaDB collection '{collection_name}'...")
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(collection_name=collection_name)
    await embedder.add_documents(docs=documents, ids=ids, metadatas=metadatas, concurrent=True)
    
    # Summary
    sections = sorted(set(chunk.get("section", "") for chunk in semantic_chunks))
    print(f"✓ Successfully indexed article: {article_title}")
    print(f"  • Total chunks: {len(documents)}")
    print(f"  • Sections: {', '.join(sections)}")
    print(f"  • Cost summary: {embedder.get_cost_summary()}")
    
    return {
        "chunks": semantic_chunks,
        "indexed_count": len(documents),
        "article_title": article_title,
        "sections": sections
    }
    


async def index_multiple_large_articles(
    directory: str, 
    collection_name: str = "scientific_articles_split_without_references"):
    """Scan directory for .md files and index articles into ChromaDB."""
    
    # 1) Validate input directory
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise ValueError(f"Invalid directory path: {directory}")

    # 2) collect all markdown files
    MD_paths = sorted([str(p) for p in dir_path.glob("*.md")])

    print(f"=== Found {len(MD_paths)} markdown files in {directory} ===")
    for md in MD_paths:
        print("   →", md)
    
    print(f"\n=== Indexing {len(MD_paths)} articles into collection '{collection_name}' ===\n")

    results = []
    
    for i, md_path in enumerate(MD_paths, 1):
        print(f"\n[{i}/{len(MD_paths)}] Processing: {md_path.split('/')[-1]}")
        print("-" * 80)
        
        try:
            result = await index_large_scientific_article(md_path, collection_name)
            results.append({
                "path": md_path,
                "status": "success",
                "chunks": result["indexed_count"],
                "title": result["article_title"]
            })
        except Exception as e:
            print(f"✗ Error processing {md_path}: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append({
                "path": md_path,
                "status": "error",
                "error": str(e)
            })
    
    # Summary
    print("\n" + "=" * 80)
    print("INDEXING SUMMARY")
    print("=" * 80)
    successful = sum(1 for r in results if r["status"] == "success")
    total_chunks = sum(r.get("chunks", 0) for r in results if r["status"] == "success")
    
    print(f"✓ Successfully indexed: {successful}/{len(MD_paths)} articles")
    print(f"✓ Total chunks: {total_chunks}")
    
    for result in results:
        status_icon = "✓" if result["status"] == "success" else "✗"
        if result["status"] == "success":
            print(f"  {status_icon} {result['title'][:60]}... ({result['chunks']} chunks)")
        else:
            print(f"  {status_icon} {result['path'].split('/')[-1]} - Error: {result['error']}")
    
    return results


