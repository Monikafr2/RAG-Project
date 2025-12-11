import os
from pathlib import Path
from grobid_client.grobid_client import GrobidClient

def grobid_pdf_to_markdown(input_dir: str, output_dir: str = None,
                           n_workers: int = 5,
                           include_tables: bool = True) -> tuple[str, str]:
    
    """
    Convert all PDFs in a directory to markdown using GROBID.
    
    Args:
        input_dir: Directory containing input PDF files
        output_dir: Directory where markdown files will be saved (optional)
                   If not provided, saves to input_dir
        timeout: Timeout in seconds for GROBID processing (default: 600)
        n_workers: Number of parallel workers (default: 3, max recommended: 5)
        include_tables: Whether to include tables in markdown (default: True)
    
    Returns:
        Dictionary mapping PDF filenames to their markdown output file paths
    """
    
    # Validate input directory
    if not os.path.isdir(input_dir):
        raise NotADirectoryError(f"[ ERROR ] Input path is not a directory: {input_dir}")
    
    # Check if directory contains any PDF files
    pdf_files = [f for f in os.listdir(input_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        raise ValueError(f"[ ERROR ] No PDF files found in directory: {input_dir}")
    
    # Determine output directory
    if output_dir:
        if not os.path.isdir(output_dir):
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
        output_path = output_dir
    else:
        output_path = input_dir  # save in same directory as input
    
    # Initialize GROBID client
    script_dir = Path(__file__).parent
    config_file = script_dir / "config" / "grobid_config.json"
    client = GrobidClient(config_path=str(config_file))

    # Run GROBID on entire directory
    try:
        client.process(
            service="processFulltextDocument",
            input_path=input_dir,
            output=output_path,
            consolidate_citations=False,
            markdown_output=True,
            tei_coordinates=False,  # Enable coordinate extraction for tables
            segment_sentences=True,  # Better sentence segmentation
            include_raw_citations=False,    # Set to True if you want raw citation text
            include_raw_affiliations=False, # Set to True for affiliation details
            n=n_workers,
            force=True
        )
    except Exception as e:
        print(f"[ ERROR ] GROBID processing encountered issues: {e}")
        print("[ INFO ] Checking for partial results...")


    # Collect results - map each PDF to its markdown output
    results = {}
    for pdf_file in pdf_files:
        pdf_name = os.path.splitext(pdf_file)[0]
        md_filename = pdf_name + ".md"
        md_filepath = os.path.join(output_path, md_filename)
        
        if os.path.exists(md_filepath):
            results[pdf_file] = md_filepath
        else:
            print(f"[ WARNING ] Markdown not created for: {pdf_file}")
    
    if not results:
        raise RuntimeError(f"[ ERROR ] No markdown files were created by GROBID")
    
    print(f"[ SUCCESS ] Processed {len(results)}/{len(pdf_files)} PDF files")
    return results
