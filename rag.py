import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer 

def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks

def generate_embeddings(chunks):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)

    return embeddings

def retrieve_chunks(question, chunks, embeddings, top_k=5):
    model = SentenceTransformer("all-MiniLM-L6-v2")

    question_embedding = model.encode([question])[0]

    similarities = np.dot(embeddings, question_embedding) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(question_embedding)
    )

    ranked_indices = np.argsort(similarities)[::-1]


    best_indices = ranked_indices[:top_k]

    retrieved_chunks = [chunks[i] for i in best_indices]

    return retrieved_chunks

def generate_answer(question, retrieved_chunks, client, model_name):
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
    Answer the student's question using only the context below.

    If the answer is not present in the context, say that you
    couldn't find the answer in the uploaded document.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful student assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content