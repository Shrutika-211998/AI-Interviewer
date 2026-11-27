import re
from pathlib import Path

from pypdf import PdfReader

# Extract all readable text from a PDF file.
def extract_text_from_pdf(file_path: str) -> str:
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(path))

    pages = []

    for page in reader.pages:
        text = page.extract_text()

        if text:
            pages.append(text)

    extracted_text = "\n".join(pages).strip()

    if not extracted_text:
        raise ValueError(
            "No readable text found in the PDF."
        )

    # Normalize excessive whitespace produced by PDF extraction.
    extracted_text = "\n".join(
        re.sub(r"\s+", " ", line).strip()
        for line in extracted_text.splitlines() if line.strip()
    )

    return extracted_text