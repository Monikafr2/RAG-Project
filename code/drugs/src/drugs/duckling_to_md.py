import os
import re
from docling.document_converter import DocumentConverter


def pdf2doc2md(pdf_path: str, output_path: str = None)-> (str, str):
    
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"[ ERROR ] Input file not found")
    if not pdf_path.endswith(("pdf", "PDF")):
        raise ValueError(f"[ ERROR ] Unsupported input file format - supporting only pdf files")
    if output_path and not os.path.isdir(output_path):
        raise ValueError(f"[ ERROR ] Output path is not a directory")   
    
    converter = DocumentConverter()
    result = converter.convert(pdf_path)
    
    result_md = result.document.export_to_markdown()
    
    if output_path:
        out_fn = re.sub("\\.pdf$", ".md", os.path.basename(pdf_path), flags=re.IGNORECASE)
        output_path = os.path.join(output_path, out_fn)

        print(f"[ INFO ] Saving {pdf_path} to markdown {out_fn}")
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result_md)

    return (result_md, output_path)
