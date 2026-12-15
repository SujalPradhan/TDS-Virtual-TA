# TDS Virtual TA Project

This project is a Virtual Teaching Assistant (TA) for the "Tools for Data Science" (TDS) course. It provides an API and tools to collect, process, and serve course content and forum discussions, enabling knowledge retrieval and question answering for students.

## Features
- **Course Material Harvester**: Scrapes and structures content from the TDS course website for indexing and retrieval.
- **Forum Content Collector**: Extracts relevant discussions from the IITM Discourse forum for the TDS course.
- **API Server**: FastAPI-based backend serving course and forum knowledge, supporting question answering and integration with LLMs.
- **Vector Store**: Uses FAISS for efficient semantic search over course and forum content.
- **Configurable Pipeline**: Modular data preprocessing and pipeline management.

## Project Structure
- `main.py` — FastAPI server entry point.
- `pipeline.py` — Data processing and pipeline logic.
- `data_preprocessing.py` — Data cleaning and preparation utilities.
- `scrape_tds.py` — Scrapes TDS course materials.
- `scrape.py` — Scrapes Discourse forum posts.
- `test_api_key.py` — Script to test API key and connection to the OpenAI proxy.
- `data/` — Stores processed course and forum data in JSON format.
- `vectorstore/` — Stores FAISS vector index files.
- `requirements.txt` — Python dependencies.
- `render.yaml` — Deployment configuration for Render.com.
- `project-tds-virtual-ta-promptfoo.yaml` — Promptfoo test configuration for LLM evaluation.

## Setup & Installation
1. **Clone the repository**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Set up environment variables**:
   - Create a `.env` file with `OPENAI_API_KEY`. To use AI Pipe instead of OpenAI, also set `OPENAI_BASE_URL=https://aipipe.org/openai/v1` and put your AI Pipe token in `OPENAI_API_KEY`.
   - `scrape.py` keeps your forum login in `auth.json` and `playwright_user_data/`. Both are git-ignored; never commit them.
4. **Run data collection scripts**:
   - Scrape course content: `python scrape_tds.py`
   - Scrape forum posts: `python scrape.py`
5. **Start the API server** (then open http://localhost:8000 for the chat page):
   ```bash
   uvicorn main:app --reload
   ```

## Deployment
- The API will be available at the deployed endpoint.
  https://tds-virtual-ta-jr64.onrender.com

## API Usage

### POST `/query`
Ask questions about the TDS course and receive AI-powered answers with relevant references.

**Request Body:**
```json
{
  "question": "What is the difference between supervised and unsupervised learning?",
  "image": null
}
```

**Response:**
```json
{
  "answer": "Supervised learning uses labeled training data where the correct output is known, allowing the model to learn the mapping between inputs and outputs. Examples include classification and regression tasks. Unsupervised learning works with unlabeled data to find patterns, structures, or relationships within the data itself, such as clustering and dimensionality reduction.",
  "links": [
    {
      "url": "https://tds.example.com/week3/machine-learning",
      "text": "Machine Learning Fundamentals - Week 3"
    }
  ]
}
```

**Example using cURL:**
```bash
curl -X POST "https://tds-virtual-ta-jr64.onrender.com/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the difference between supervised and unsupervised learning?"}'
```

**Example using Python:**
```python
import requests

response = requests.post(
    "https://tds-virtual-ta-jr64.onrender.com/query",
    json={"question": "What is the difference between supervised and unsupervised learning?"}
)

data = response.json()
print(f"Answer: {data['answer']}")
print(f"References: {data['links']}")
```

## Notes
- Chromium user data and settings are stored in `playwright_user_data/` and should not be modified directly.
- All scraping scripts require manual login for authentication on first run.
- The project uses OpenAI-compatible APIs via a proxy for LLM features.

## License
This project is for educational use in the TDS course. See individual files for additional license or usage notes.
