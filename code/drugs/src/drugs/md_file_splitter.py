
def split_raw_markdown(markdown_text: str, max_size: int = 24000):
    """Split raw markdown into smaller pieces before calling LLM."""
    chunks = []
    current = []

    for line in markdown_text.splitlines(True):
        if sum(len(x) for x in current) + len(line) > max_size:
            chunks.append("".join(current))
            current = []
        current.append(line)

    if current:
        chunks.append("".join(current))

    return chunks