import argparse

from .converters import convert_pdfs_to_markdown
from . import __version__

def main():
    """
    Converts all PDF files in the given directory to markdown files.
    """
    parser = argparse.ArgumentParser(prog="drugs", description="Drugs CLI v{__version__}")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    pdf2md_parser = subparsers.add_parser("pdf2md", help="Convert all PDFs in a directory to Markdown files")
    pdf2md_parser.add_argument("--pdf_dir_path", type=str, required=True, help="Directory containing PDF files")
    pdf2md_parser.add_argument("--output_path", type=str, required=True, help="Directory to save Markdown files")

    args = parser.parse_args()
    if args.command == "pdf2md":
        convert_pdfs_to_markdown(args.pdf_dir_path, args.output_path)
    else:
        parser.print_help()
        return

if __name__ == "__main__":
    main()
