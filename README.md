# RAG Client Demo Project

A dynamic FastAPI-based RAG (Retrieval-Augmented Generation) system for educational content processing.

## Features

- **PDF Upload & Indexing**: Upload PDFs and automatically extract, chunk, and index content
- **Topic-based Q&A**: Ask questions about specific topics or across the entire document
- **Syllabus Generation**: Automatically generate structured syllabi from uploaded content
- **Answer Evaluation**: Submit your answers and get feedback on topic understanding

## API Endpoints

- `POST /upload` - Upload and index a PDF
- `GET /topics/{doc_id}` - List detected topics for a document
- `POST /ask` - Ask a question (optionally scoped to a topic)
- `POST /topic-answer` - Ask a question scoped to a specific topic
- `POST /syllabus` - Generate syllabus from a document corpus
- `POST /submit-answer` - Submit user answer for a topic and get feedback

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set environment variable:
```bash
export OPENAI_API_KEY=your_api_key_here
```

3. Run the server:
```bash
uvicorn edu:app --host 0.0.0.0 --port 8000
```

## Requirements

- Python 3.9+
- OpenAI API key
- See `requirements.txt` for full dependency list

