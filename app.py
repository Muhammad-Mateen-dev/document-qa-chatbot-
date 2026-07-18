from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re
import streamlit as st

@st.cache_resource
def load_embedder():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource
def load_llm():
    model_name = "google/flan-t5-large"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def clean_text(text):
    cleaned = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return cleaned

def split_text_into_chunks(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1
        
        if current_length >= chunk_size:
            chunks.append(" ".join(current_chunk))
            overlap_words = current_chunk[-(overlap // 5):]
            current_chunk = overlap_words
            current_length = sum(len(w) + 1 for w in overlap_words)
    
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def store_chunks_in_db(chunks):
    embedder = load_embedder()
    client = chromadb.Client()
    
    try:
        client.delete_collection(name="document_chunks")
    except Exception:
        pass
    
    collection = client.create_collection(name="document_chunks")
    embeddings = embedder.encode(chunks).tolist()
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    
    collection.add(documents=chunks, embeddings=embeddings, ids=ids)
    return collection

def search_relevant_chunks(collection, query, embedder, top_k=2):
    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    return results['documents'][0]

def generate_answer(query, relevant_chunks):
    tokenizer, model = load_llm()
    
    context = " ".join(relevant_chunks)
    prompt = f"""Based on the following context, list the tools mentioned in a short, clear sentence.

Context: {context}

Question: {query}

Give a brief, direct answer:"""
    
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    # output_ids = model.generate(inputs["input_ids"], max_length=100)
    output_ids = model.generate(
    inputs["input_ids"], 
    max_length=100,
    repetition_penalty=2.0,      # Penalize repeating the same words
    no_repeat_ngram_size=3        # Don't allow the same 3-word phrase twice
)
    answer = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    
    return answer