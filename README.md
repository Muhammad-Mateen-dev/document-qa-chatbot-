# Document Q&A Chatbot

An AI-powered chatbot that answers questions from any uploaded PDF document using RAG (Retrieval-Augmented Generation).

## Features
- Upload any PDF document
- Ask questions about its content
- Get accurate, context-based answers
- Chat history with sidebar navigation
- Built entirely with free, open-source AI models

## How it works
1. PDF text is extracted and cleaned
2. Text is split into chunks and converted into embeddings
3. Embeddings are stored in a vector database (ChromaDB)
4. When a question is asked, the most relevant chunks are retrieved
5. A language model (Flan-T5) generates an answer based on the retrieved context

## Tech Stack
- Python
- Streamlit (UI)
- ChromaDB (vector database)
- Sentence-Transformers (embeddings)
- Hugging Face Transformers (Flan-T5 LLM)
- PyPDF (PDF text extraction)

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Made by
Muhammad Mateen
