from pypdf import PdfReader
import chromadb
import os

# ── 1. Read the PDF ──────────────────────────────────────────
PDF_PATH = "document.pdf"  # Put your PDF in the project folder with this name

reader = PdfReader(PDF_PATH)
full_text = ""
for page in reader.pages:
    full_text += page.extract_text() + "\n"

print(f"✅ Extracted {len(reader.pages)} pages from PDF")

# ── 2. Split into chunks ─────────────────────────────────────
def split_into_chunks(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

chunks = split_into_chunks(full_text)
print(f"✅ Split into {len(chunks)} chunks")

# ── 3. Store chunks in ChromaDB ──────────────────────────────
client = chromadb.PersistentClient(path="./chroma_db")

# Delete collection if it already exists (for re-ingestion)
try:
    client.delete_collection("pdf_docs")
except:
    pass

collection = client.create_collection("pdf_docs")

collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print(f"✅ Stored {len(chunks)} chunks in ChromaDB")
print("✅ Ingestion complete! Now run: python chat.py")