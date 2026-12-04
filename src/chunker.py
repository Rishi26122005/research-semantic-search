
def chunk_text(documents, chunk_size=500, overlap=100):
    """
    Split documents into smaller chunks.

    Args:
        documents: Extracted PDF pages
        chunk_size: Number of words per chunk
        overlap: Number of overlapping words

    Returns:
        List of text chunks with metadata
    """

    chunks = []

    for document in documents:

        words = document["text"].split()

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[start:end]

            chunk = " ".join(chunk_words)

            if chunk.strip():

                chunks.append({

                    "text": chunk,

                    "paper_title": document["paper_title"],

                    "filename": document["filename"],

                    "page_number": document["page_number"]

                })

            start += chunk_size - overlap

    return chunks
