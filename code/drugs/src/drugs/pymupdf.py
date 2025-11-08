"""
Converts text PDF files to markdown format
Keeps track of all tables and works with polish letters
"""
import os
import re
import fitz
import camelot
from tqdm import tqdm
import pymupdf4llm as pymupdf
import pathlib


def is_footer(line: str) -> bool:
    """Detect if line is likely a footer"""
    line = line.strip().lower()
    # Add your footer detection logic
    if re.match(r'^\d+$', line):  # Just page numbers
        return True
    if len(line) < 50 and any(word in line for word in ['strona', 'page', '©']):
        return True
    return False

def pymupdf_to_markdown_with_tables(pdf_path: str, 
                                    output_path: str = None, 
                                    ignore_code:bool = False,
                                    extract_words:bool = False,
                                    table_strategy: str = 'lines_strict',
                                    ) -> str:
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
    #doc = fitz.open(pdf_path)
    #tables = camelot.read_pdf(pdf_path, pages='all')
    # convert to markdown
    
    result_md = pymupdf.to_markdown(pdf_path, 
                                    ignore_code=ignore_code, 
                                    extract_words=extract_words,
                                    table_strategy=table_strategy)
    

    # Remove footers manually if needed
    lines = result_md.split('\n')
    filtered_lines = [line for line in lines if not is_footer(line)]
    result_md = '\n'.join(filtered_lines)
    
    # save to markdown
    if output_path:
        out_fn = re.sub("\\.pdf$", "_pymupdf.md", os.path.basename(pdf_path), flags=re.IGNORECASE)
        output_path = os.path.join(output_path, out_fn)

        #with open(output_path, "w", encoding="utf-8") as f:
        #    f.write(result_md)
        pathlib.Path(output_path).write_bytes(result_md.encode("utf-8"))
    return (result_md, output_path)

