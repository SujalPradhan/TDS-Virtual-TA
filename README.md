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
   - Create a `.env` file or set `AIPROXY_TOKEN` in your environment for API access.
4. **Run data collection scripts**:
   - Scrape course content: `python scrape_tds.py`
   - Scrape forum posts: `python scrape.py`
5. **Start the API server**:
   ```bash
   uvicorn main:app --reload
   ```

## Deployment
- The project is ready for deployment on [Render.com](https://render.com/) using the provided `render.yaml`.
- The API will be available at the deployed endpoint.

## Notes
- Chromium user data and settings are stored in `playwright_user_data/` and should not be modified directly.
- All scraping scripts require manual login for authentication on first run.
- The project uses OpenAI-compatible APIs via a proxy for LLM features.

## License
This project is for educational use in the TDS course. See individual files for additional license or usage notes.
