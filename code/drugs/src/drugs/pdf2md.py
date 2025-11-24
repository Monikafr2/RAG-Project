"""
Converts text PDF files to markdown format
Keeps track of all tables and works with polish letters
"""
import os
import re

import pymupdf.layout
import pymupdf4llm

from tqdm import tqdm

def pdf2md(pdf_path: str, output_path: str = None)-> (str, str):
    """
    Converts pdf to markdown

    Args:
        pdf_path (str): path to pdf file
        output_path (str): path to output directory
    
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

    doc = pymupdf.open(pdf_path)
    result_md = pymupdf4llm.to_markdown(doc, header=False, footer=False)
    
    # save to markdown
    if output_path:
        out_fn = re.sub("\\.pdf$", ".md", os.path.basename(pdf_path), flags=re.IGNORECASE)
        output_path = os.path.join(output_path, out_fn)

        print(f"[ INFO ] Saving {pdf_path} to markdown {out_fn}")
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result_md)

    return (result_md, output_path)

