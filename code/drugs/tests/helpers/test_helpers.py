"""
Common test utilities
"""
import os
from pathlib import Path


def get_sample_pdf_path():
    """Get path to a sample PDF file"""
    project_root = Path(__file__).parent.parent.parent
    sample_dir = project_root / "sample_data"
    
    if not sample_dir.exists():
        return None
    
    pdfs = list(sample_dir.glob("*.pdf"))
    if pdfs:
        return str(pdfs[0])
    return None


def create_temp_pdf(temp_dir, content=b"%PDF-1.4\n"):
    """Create a minimal test PDF file"""
    pdf_path = os.path.join(temp_dir, "test.pdf")
    with open(pdf_path, "wb") as f:
        f.write(content)
    return pdf_path

