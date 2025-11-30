import argparse
import asyncio
from .converters import convert_pdfs_to_markdown, convert_pdfs_to_markdown_grobid
from .build_index_chromadb import index_multiple_large_articles
from .question_answer_module import answer_and_validate

from . import __version__

def main():
    """
    Converts all PDF files in the given directory to markdown files.
    """
    parser = argparse.ArgumentParser(prog="drugs", description="Drugs CLI v{__version__}")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    
    pdf2md_parser = subparsers.add_parser("pdf2md", help="Convert all PDFs in a directory to Markdown files using pymupdf4llm")
    pdf2md_parser.add_argument("--pdf_dir_path", type=str, required=True, help="Directory containing PDF files")
    pdf2md_parser.add_argument("--output_path", type=str, required=True, help="Directory to save Markdown files")

    pdf2md_parser_grobid = subparsers.add_parser("grobid", help="Convert all PDFs in a directory to Markdown files using GROBID")
    pdf2md_parser_grobid.add_argument("--pdf_dir_path", type=str, required=True, help="Directory containing PDF files")
    pdf2md_parser_grobid.add_argument("--output_path", type=str, required=True, help="Directory to save Markdown files")
    
    index_parser = subparsers.add_parser("index", help="Index scientific articles into ChromaDB")
    index_parser.add_argument("directory", type=str, help="Path to a directory containing markdown files.")
    index_parser.add_argument("--collection", type=str, default="scientific_articles", help="Name of the ChromaDB collection to index into.")
    
    question_parser = subparsers.add_parser("question", help="Ask a question about the indexed scientific articles.")
    question_parser.add_argument("question", type=str, help="The question to ask.")
    question_parser.add_argument("--collection", type=str, default="scientific_articles", help="Name of the ChromaDB collection to index into.")
    question_parser.add_argument("--print_context", type=bool, default=False, action="store_true", help="Print the context used for the answer.")

    args = parser.parse_args()
    if args.command == "pdf2md":
        convert_pdfs_to_markdown(args.pdf_dir_path, args.output_path)
    elif args.command == "grobid":
        convert_pdfs_to_markdown_grobid(args.pdf_dir_path, args.output_path)
    elif args.command == "index":
        asyncio.run(index_multiple_large_articles(args.directory, args.collection))
    elif args.command == "question":
        asyncio.run(answer_and_validate(args.question, args.collection, args.print_context))
    else:
        parser.print_help()
        return

if __name__ == "__main__":
    main()
