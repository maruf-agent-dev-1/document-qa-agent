import streamlit as st
import os
from groq import Groq
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("API key not found. Please check your .env file.")
    st.stop()

client = Groq(api_key=api_key)

st.set_page_config(page_title="Document Q&A Agent", page_icon="📄")
st.title("📄 Document Q&A Agent")
st.caption("Upload a PDF and ask questions — answers are grounded in the document content.")

# Set up ChromaDB (in-memory vector store) with a default embedding function
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
chroma_client = chromadb.Client()

# Helper: split text into chunks
def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# File upload
uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")

if uploaded_file:
    if "processed_file" not in st.session_state or st.session_state.processed_file != uploaded_file.name:
        with st.spinner("Reading and indexing document..."):
            # Extract text
            reader = PdfReader(uploaded_file)
            full_text = ""
            for page in reader.pages:
                full_text += page.extract_text() + "\n"

            # Chunk text
            chunks = chunk_text(full_text)

            # Create/reset collection
            try:
                chroma_client.delete_collection("doc_collection")
            except Exception:
                pass
            collection = chroma_client.create_collection(name="doc_collection", embedding_function=embedding_fn)

            # Add chunks to collection
            ids = [f"chunk_{i}" for i in range(len(chunks))]
            collection.add(documents=chunks, ids=ids)

            st.session_state.collection = collection
            st.session_state.processed_file = uploaded_file.name

        st.success(f"Document indexed! ({len(chunks)} chunks created)")

    # Question input
    question = st.text_input("Ask a question about the document:")

    if question:
        with st.spinner("Searching document and generating answer..."):
            # Retrieve relevant chunks
            results = st.session_state.collection.query(query_texts=[question], n_results=3)
            retrieved_chunks = results["documents"][0]
            context = "\n\n---\n\n".join(retrieved_chunks)

            # Generate answer using Groq
            prompt = f"""Answer the question based only on the following context from the document. If the answer isn't in the context, say so clearly.

Context:
{context}

Question: {question}

Answer:"""

            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[{"role": "user", "content": prompt}],
                )
                answer = response.choices[0].message.content

                st.markdown("### Answer")
                st.write(answer)

                with st.expander("View source excerpts used"):
                    for i, chunk in enumerate(retrieved_chunks):
                        st.markdown(f"**Excerpt {i+1}:**")
                        st.text(chunk[:300] + "...")
            except Exception as e:
                st.error(f"Something went wrong: {e}")
else:
    st.info("Upload a PDF to get started.")
