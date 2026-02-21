import streamlit as st  
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
import os

# -----------------------------
# HuggingFace Client
# -----------------------------
client = InferenceClient(token=os.getenv("HF_TOKEN"))

st.title("📄 PDF Chatbot (RAG + TinyLlama)")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

# -----------------------------
# Load embedding model once
# -----------------------------
@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embed_model = load_embed_model()

# -----------------------------
# Simple text splitter
# -----------------------------
def split_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks

# -----------------------------
# Load saved FAISS if exists
# -----------------------------
if os.path.exists("faiss_index.bin") and os.path.exists("chunks.npy"):
    index = faiss.read_index("faiss_index.bin")
    chunks = np.load("chunks.npy", allow_pickle=True).tolist()
    st.session_state.index = index
    st.session_state.chunks = chunks

# -----------------------------
# Process PDF (first time only)
# -----------------------------
if uploaded_file is not None and "index" not in st.session_state:

    with st.spinner("Processing PDF... Please wait ⏳"):

        reader = PdfReader(uploaded_file)
        text = ""

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text

        chunks = split_text(text)

        embeddings = embed_model.encode(chunks, batch_size=32)

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings))

        # Save for reuse
        faiss.write_index(index, "faiss_index.bin")
        np.save("chunks.npy", chunks)

        st.session_state.index = index
        st.session_state.chunks = chunks

    st.success("PDF processed successfully! ✅")

# -----------------------------
# Ask Questions
# -----------------------------
if "index" in st.session_state:

    question = st.text_input("Ask a question about the PDF")

    def search_pdf(question, top_k=5):
        q_vector = embed_model.encode([question])
        distances, indices = st.session_state.index.search(
            np.array(q_vector), top_k
        )
        return [st.session_state.chunks[i] for i in indices[0]]

    def ask_llm(question):
        context = "\n".join(search_pdf(question))

        prompt = f"""
You are an intelligent assistant.
Answer strictly based on the provided PDF context.
If the answer is not found, say "Not found in document".
Give clear and structured answers.

Context:
{context}

Question: {question}
"""

        response = client.text_generation(
            model="mistralai/Mistral-7B-Instruct-v0.2",
            prompt=prompt,
            max_new_tokens=300,
        )

        return response

    if question:
        with st.spinner("Generating answer... 🤖"):
            answer = ask_llm(question)
            st.write("### 🤖 Answer")
            st.write(answer)