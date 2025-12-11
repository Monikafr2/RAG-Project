from pathlib import Path
import asyncio
from typing import Optional

from . import openrouter, chromadbrouter, prompts


BASE_DIR = Path(__file__).resolve().parent
PROMPT_PATH = BASE_DIR / "config" / "prompts.yaml"


async def validate_question(question: str):
    """Validate an question using a judge model."""

    judge_template = prompts.PromptTemplate.template_from_file(
        template_path=str(PROMPT_PATH),
        name="alko"
    )

    filled_prompt = judge_template.fill(
        question=question
    )

    client = openrouter.OpenRouter()
    result = await client.send(
        prompt=filled_prompt.prompt,
        model=filled_prompt.model_name,
        **filled_prompt.model_params
    )

    validation = result["text"].strip().upper()

    return validation

async def validate_answer(question: str, answer: str, context: str):
    """Validate an answer using a judge model."""
    
    judge_template = prompts.PromptTemplate.template_from_file(
        template_path=str(PROMPT_PATH),
        name="judge5"
    )
    
    filled_prompt = judge_template.fill(
        context=context,
        question=question,
        answer=answer,
    )
    
    client = openrouter.OpenRouter()
    result = await client.send(
        prompt=filled_prompt.prompt,
        model=filled_prompt.model_name,
        **filled_prompt.model_params
    )
    
    validation = result["text"].strip().upper()


    if "UNSUPPORTED" in validation.upper():
        print("✗ Answer is INVALID")
        return False
    if "SUPPORTED" in validation.upper():
        print("✓ Answer is VALID")
        return True
    else:
        print("INVALID judgment!!!")
        return False
    
async def answer_and_validate(question: str, 
                              collection_name: str = "scientific_articles_split_without_references", 
                              show_context: bool = False, 
                              persist_directory: Optional[str] = "./chroma_store"):
    """Answer a question and validate the answer using Judge model."""

    # --- Step 1: Query vector database ---
    print(f"Question: {question}")
    
    embedder = chromadbrouter.ChromaOpenRouterEmbedder(
        collection_name=collection_name, 
        persist_directory=persist_directory
    )

    results = await embedder.query(
        query_text=question,
        n_results=5,
        distance_threshold=1.5,
    )

    if not results["documents"]:
        print("No relevant documents found.")
        return {
            "answer" : None,
            "is_valid": None,
            "cost": None,
            "context": None,
            "context_part_valid_status": None
        }

    # --- Step 2: Build context WITH METADATA ---
    context_parts = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        # Format metadata clearly for the LLM
        metadata_block = f"""[METADATA]
- Article: {meta.get('article_title', 'Unknown')}
- Model: {meta.get('model_name', 'N/A')}
- Disease: {meta.get('disease_name', 'N/A')}
- Section: {meta.get('section', 'Unknown')}
- Subsection: {meta.get('subsection', 'N/A')}
- Diseases mentioned: {meta.get('diseases', 'N/A')}
- Drugs mentioned: {meta.get('drugs', 'N/A')}
- Methods mentioned: {meta.get('methods', 'N/A')}
- Datasets mentioned: {meta.get('datasets', 'N/A')}
[/METADATA]

[CONTENT]
{doc}
[/CONTENT]"""
        
        context_parts.append(metadata_block)
    
    context = "\n\n---\n\n".join(context_parts)
    
    print(f"Found {len(results['documents'])} relevant sections")

    # --- Step 3: Generate answer ---
    answer_template = prompts.PromptTemplate.template_from_file(
        template_path=str(PROMPT_PATH),
        name="answer4"
    )

    # Escape braces for safe formatting
    safe_context = context.replace("{", "{{").replace("}", "}}")

    filled_prompt = answer_template.fill(
        context=safe_context,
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
    print(dir(answer))
    print(f"\nAnswer:\n{answer}")
    cost = embedder.get_cost_summary()["total"]
    print(f"\nTotal cost: ${cost:.5f}")

    validate_res = []
    for part in context_parts:
        safe_part = part.replace("{", "{{").replace("}", "}}")
        # --- Step 4: Validate answer ---
        is_valid = await validate_answer(
            question=question,
            answer=answer,
            context=safe_part
        )
        validate_res.append((is_valid, part))
    is_valid = any([v[0] for v in validate_res])
    print(f"Answer valid? {is_valid}")
        
    return {
        "answer" : answer,
        "is_valid": is_valid,
        "cost": cost,
        "context": context,
        "context_part_valid_status": validate_res
    }