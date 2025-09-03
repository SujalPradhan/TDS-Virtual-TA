"""
Script to test API key configuration and connection
"""
import os
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI

# Check if API key is set
api_key = os.environ.get("OPENAI_API_KEY")
print(f"API key exists: {api_key is not None}")
print(f"API key length: {len(api_key) if api_key else 0}")

# Test a simple API call
if api_key:
    try:
        print("Testing API connection...")
        
        # Initialize OpenAI client
        client = OpenAI(api_key=api_key)
        
        # Test embeddings
        print("Testing embeddings API...")
        embedding_response = client.embeddings.create(
            model="text-embedding-3-small",
            input=["Test connection"]
        )
        print("Embeddings API connection successful!")
        print(f"First few embedding values: {embedding_response.data[0].embedding[:5]}")
        
        # Test chat completions
        print("Testing chat completions API...")
        chat_response = client.chat.completions.create(
            model="gpt-4.1-nano",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Say hello!"}
            ]
        )
        print("Chat completions API connection successful!")
        print(f"Response: {chat_response.choices[0].message.content}")
        
    except Exception as e:
        print(f"API connection failed: {e}")
else:
    print("Cannot test connection without API key")
    print("Cannot test connection without API key")