
import pymupdf
# import fitz
import os


def extract_pdf_text(pdf_path):
    """
    Extract text from a PDF file.

    Returns:
        List of dictionaries containing:
        - text
        - page_number
        - paper_title
        - filename
    """

    documents = []

    filename = os.path.basename(pdf_path)

    pdf = pymupdf.open(pdf_path)

    # Extract title from PDF metadata
    metadata = pdf.metadata
    paper_title = metadata.get("title") if metadata else None

    if not paper_title:
        paper_title = os.path.splitext(filename)[0]

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text("text")

        if text.strip():

            documents.append({
                "text": text,
                "page_number": page_number,
                "paper_title": paper_title,
                "filename": filename
            })

    pdf.close()

    return documents


def load_all_pdfs(folder_path):
    """
    Load all PDF files from a folder.
    """

    all_documents = []

    for filename in os.listdir(folder_path):

        if filename.lower().endswith(".pdf"):

            pdf_path = os.path.join(folder_path, filename)

            print(f"Extracting: {filename}")

            documents = extract_pdf_text(pdf_path)

            all_documents.extend(documents)

    return all_documents
