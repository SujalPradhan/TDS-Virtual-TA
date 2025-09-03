"""
TDS Knowledge Retrieval System
This module manages semantic search operations and LLM-assisted question answering capabilities
"""

import json
from dotenv import load_dotenv
load_dotenv()

import os
import numpy as np
import httpx
import time
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from openai import OpenAI

# === Service access configuration ===
API_KEY = os.environ.get("OPENAI_API_KEY")
print("🔑 API key status:", "Available" if API_KEY else "Missing")

# Initialize OpenAI client
client = OpenAI(api_key=API_KEY)

# === Vector encoding service ===
def generate_embedding(text_fragments):
    """Transform text into numerical vectors"""
    try:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text_fragments
        )
        return [data.embedding for data in response.data]
    except Exception as err:
        print(f"Error generating embeddings: {err}")
        raise

# === Vector database access ===
def initialize_knowledge_base(directory_path="vectorstore"):
    """Load vector database from disk"""
    # Create wrapper for compatibility with stored indexes
    embedding_interface = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=API_KEY
    )
    return FAISS.load_local(directory_path, embedding_interface, allow_dangerous_deserialization=True)

# === Query processing system ===
def process_query(user_query, knowledge_base, result_count=5):
    """Find relevant information and generate response"""
    # Convert question to vector representation
    start_time = time.time()
    query_vector = np.array(generate_embedding([user_query])[0], dtype=np.float32)
    
    # Ensure dimensional compatibility with knowledge base
    vector_dimension = knowledge_base.index.d
    
    # Handle dimension mismatch if necessary
    if len(query_vector) != vector_dimension:
        print(f"⚠️ Vector dimension mismatch. Got {len(query_vector)}, expected {vector_dimension}")
        # Align dimensions through padding or truncation
        if len(query_vector) < vector_dimension:
            query_vector = np.pad(query_vector, (0, vector_dimension - len(query_vector)))
        else:
            query_vector = query_vector[:vector_dimension]
    
    # Retrieve most relevant documents
    relevant_docs = knowledge_base.similarity_search_by_vector(query_vector, k=result_count)
    relevant_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    # Prepare for LLM consultation using OpenAI client
    system_message = (
        "You are a knowledgeable Teaching Assistant for the Tools for Data Science (TDS) course. "
        "Respond to questions based on this reference information:\n\n"
        f"{relevant_text}\n\n"
        "If reference information includes source links, format your response as JSON:\n"
        "{\n  \"answer\": \"...\",\n  \"links\": [\n    {\"url\": \"...\", \"text\": \"...\"}, ...\n  ]\n}\n"
        "Otherwise, provide a plain text response."
    )
    
    try:
        # Request answer from language model
        response = client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_query}
            ]
        )
        model_response = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error in chat completion: {e}")
        raise

    # Process and structure the response
    try:
        parsed_response = json.loads(model_response)
        final_answer = parsed_response["answer"]
        reference_links = parsed_response.get("links", [])
    except (json.JSONDecodeError, KeyError, TypeError):
        # Fall back to plain text with auto-extracted references
        final_answer = model_response
        reference_links = []
        for doc in relevant_docs:
            source_url = doc.metadata.get("source", "Unknown")
            content_preview = doc.page_content.strip().split("\n")[0][:300]
            reference_links.append({
                "url": source_url,
                "text": content_preview
            })

    print(f"⏱️ Query processed in {time.time() - start_time:.2f} seconds")
    return final_answer, reference_links