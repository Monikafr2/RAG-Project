import fitz
import base64
import streamlit as st
import re

def extract_paragraph(pdf_path: str) -> str:
    """
    Zwraca pierwszy paragraf z pierwszej strony pliku PDF.
    Paragraf definiowany jako tekst rozdzielony pustą linią.
    """
    try:
        doc = fitz.open(pdf_path)
        lines = []

        # Collect all text lines from all pages
        for page in doc:
            page_text = page.get_text("text")  # text mode preserves line breaks
            for line in page_text.splitlines():
                clean_line = line.strip()
                if clean_line:  # skip fully empty lines
                    lines.append(clean_line)

        doc.close()

        # Regex pattern for header detection
        header_pattern = re.compile(r"(?:^1\.?\s*)?nazwa [własna ]*produktu leczniczego", re.IGNORECASE)

        found_header = False

        for line in lines:
            l = line.strip()
            # detect header line
            if header_pattern.search(l):
                found_header = True
                continue

            if found_header:
                # skip lines that are empty or just numbers
                if l and not re.match(r"^\d+$", l):
                    return l.strip()  # return first meaningful line

        # fallback if nothing found
        return ""

    except Exception as e:
        print(f"Error extracting paragraph from {pdf_path}: {e}")
        return ""

def display_pdf(file_path):
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')

    pdf_display = f'''
        <iframe src="data:application/pdf;base64,{base64_pdf}"
                width="100%" height="600px" type="application/pdf"></iframe>
        '''
    st.markdown(pdf_display, unsafe_allow_html=True)