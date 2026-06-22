import chromadb
import ollama

# ── 1. Connect to ChromaDB ───────────────────────────────────
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("pdf_docs")

MODEL = "llama3:latest"

print("🤖 RAG PDF Chatbot (type 'quit' to exit)")
print("─" * 45)

# ── 2. Chat loop ─────────────────────────────────────────────
while True:
    question = input("\nYou: ").strip()
    if question.lower() in ["quit", "exit", "q"]:
        print("Goodbye!")
        break
    if not question:
        continue

    # ── 3. Retrieve relevant chunks ──────────────────────────
    results = collection.query(
        query_texts=[question],
        n_results=3
    )
    context_chunks = results["documents"][0]
    context = "\n\n".join(context_chunks)

    # ── 4. Build prompt with context ─────────────────────────
    prompt = f"""You are a helpful assistant. Answer the user's question using ONLY the context below.
If the answer is not in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}
Answer:"""

    # ── 5. Generate answer with Ollama ───────────────────────
    print("\nAssistant: ", end="", flush=True)
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )
    for chunk in response:
        print(chunk["message"]["content"], end="", flush=True)
    print()