import os
import re
from tqdm import tqdm

from .pdf2md import pdf2md
from .duckling_to_md import pdf2doc2md

def convert_pdfs_to_markdown(pdf_dir_path: str, output_path: str = None) -> list[str]:
    """
    Converts all PDF files in the given directory to markdown files.

    Args:
        pdf_dir_path: Path to the directory containing the PDF files.
        output_path: Path to the directory where the markdown files will be saved.

    Returns:
        A list of paths to the markdown files.
    """
    markdown_files = []
    for pdf_file in tqdm(os.listdir(pdf_dir_path), desc="Converting PDFs to Markdown"):
        pdf_path = os.path.join(pdf_dir_path, pdf_file)
        try:
            _, markdown_path = pdf2md(pdf_path, output_path)
        except Exception as e:
            print(f"[ ERROR ] Error converting {pdf_path} to Markdown: {e}")
            continue
        markdown_files.append(markdown_path)
    return markdown_files

def convert_pdfs_to_markdown_docling(pdf_dir_path: str, output_path: str = None) -> list[str]:
    """
    Converts all PDF files in the given directory to markdown files using docling library.

    Args:
        pdf_dir_path: Path to the directory containing the PDF files.
        output_path: Path to the directory where the markdown files will be saved.

    Returns:
        A list of paths to the markdown files.
    """
    markdown_files = []
    for pdf_file in tqdm(os.listdir(pdf_dir_path), desc="Converting PDFs to Markdown"):
        pdf_path = os.path.join(pdf_dir_path, pdf_file)
        try:
            _, markdown_path = pdf2doc2md(pdf_path, output_path)
        except Exception as e:
            print(f"[ ERROR ] Error converting {pdf_path} to Markdown: {e}")
            continue
        markdown_files.append(markdown_path)
    return markdown_files
