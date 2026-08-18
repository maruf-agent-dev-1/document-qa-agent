# document-qa-agent

AI-powered Document Q&A agent using RAG (Retrieval-Augmented Generation) — upload a PDF and ask questions, get answers with cited sources. Built with Python, Streamlit, Groq API, and ChromaDB.

## Features
- **RAG-based Retrieval**: Splits documents into chunks, indexes them in a vector database (ChromaDB), and retrieves only the most relevant sections to answer each question.
- **Hallucination-Resistant**: Answers are grounded strictly in the uploaded document. When asked something outside the document's content, the agent clearly states the information isn't available rather than guessing.
- **Source Transparency**: Shows the exact document excerpts used to generate each answer.
- **Fast Inference**: Powered by Groq API for near-instant responses.

## Tech Stack
- Python
- Streamlit (UI)
- Groq API (LLM inference)
- ChromaDB (vector database)
- pypdf (PDF text extraction)
- sentence-transformers (embeddings)

## How It Works
1. User uploads a PDF document.
2. The text is extracted and split into overlapping chunks.
3. Each chunk is embedded and stored in a ChromaDB vector collection.
4. When a question is asked, the most relevant chunks are retrieved based on semantic similarity.
5. The retrieved chunks are passed as context to the LLM, which generates an answer grounded in the document.

## Setup & Run Locally
\`\`\`bash
git clone https://github.com/maruf-agent-dev-1/document-qa-agent.git
cd document-qa-agent
pip install -r requirements.txt
echo "GROQ_API_KEY=your_api_key_here" > .env
streamlit run app.py
\`\`\`

## Demo
<img width="1366" height="768" alt="Screenshot 2026-08-18 000038" src="https://github.com/user-attachments/assets/26e160e3-9fdc-4eb3-a356-f64842f7c54f" />
<img width="1366" height="768" alt="Screenshot 2026-08-18 001442" src="https://github.com/user-attachments/assets/50cbe1b8-4898-4f9b-a21b-b50c398ade29" />
<img width="1366" height="768" alt="Screenshot 2026-08-18 001708" src="https://github.com/user-attachments/assets/833eb713-1b54-409d-bba6-31d9afb29211" />
<img width="1366" height="768" alt="Screenshot 2026-08-18 001802" src="https://github.com/user-attachments/assets/dc9daccf-b913-4039-a3e8-895b79882c96" />



## Use Case
This project demonstrates how businesses can turn static documents (manuals, policies, reports, contracts) into an interactive Q&A system — useful for internal knowledge bases, customer self-service, and research assistance.

