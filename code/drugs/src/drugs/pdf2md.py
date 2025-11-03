"""
Converts text PDF files to markdown format
Keeps track of all tables and works with polish letters
"""
import os
import re
import fitz
import camelot
from tqdm import tqdm


def pdf_to_markdown_with_tables(pdf_path: str, output_path: str = None, separate_pages: bool = False) -> str:
    """
    PDF to Markdown converter - keeps track of all tables

    Args:
        pdf_path (str): path to pdf file
        output_path (str): path to output directory
        separate_pages (bool): if True pages are separated with '---'

    Returns:
        (str, str): (text, path_to_markdown)

    Raises:
        FileNotFound if input file not found
        ValueError if input file is not pdf file
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"[ ERROR ] Input file not found")
    if not pdf_path.endswith(("pdf", "PDF")):
        raise ValueError(f"[ ERROR ] Unsupported input file format - supporting only pdf files")
    if output_path and not os.path.isdir(output_path):
        raise ValueError(f"[ ERROR ] Output path is not a directory")   

    # read pdf
    doc = fitz.open(pdf_path)
    tables = camelot.read_pdf(pdf_path, pages='all')
    
    markdown_parts = []

    for page_num, page in enumerate(tqdm(doc, desc="Processing pages..."), start=1):
        # 1. Text blocks
        blocks = page.get_text("blocks")
        blocks = [b for b in blocks if b[4].strip()]
        blocks.sort(key=lambda b: b[1])  # sortujemy po y0

        # 2. Tables
        page_tables = [t for t in tables if t.parsing_report["page"] == page_num]

        # 3. Connecting
        for block in blocks:
            x0, y0, x1, y1, text, *_ = block
            markdown_parts.append(text.strip())

            # Check which table is the closest one
            for t in page_tables:
                # Get table coords
                if hasattr(t, "_bbox") and t._bbox:
                    bbox = t._bbox
                elif hasattr(t, "_image_bbox") and t._image_bbox:
                    bbox = t._image_bbox
                else:
                    bbox = (0, 0, 0, 0)
                
                x1, y1, x2, y2 = bbox
                table_y = y1

                if abs(table_y - y0) < 50:  # tabel close to text
                    markdown_parts.append(t.df.to_markdown(index=False))
                    page_tables.remove(t)  # remove used table

        # orphant tables
        for t in page_tables:
            markdown_parts.append(t.df.to_markdown(index=False))
        
        if separate_pages:
            markdown_parts.append("\n---\n")  # page separator

    result_md = "\n\n".join(markdown_parts)

    # save to markdown
    if output_path:
        out_fn = re.sub("\\.pdf$", ".md", os.path.basename(pdf_path), flags=re.IGNORECASE)
        output_path = os.path.join(output_path, out_fn)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result_md)

    return (result_md, output_path)

