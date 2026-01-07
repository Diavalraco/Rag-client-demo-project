import os
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
from pathlib import Path
from typing import List, Optional
from functools import lru_cache

import faiss
import fitz
import nltk
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from paddleocr import PaddleOCR
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found in environment.")

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

client = OpenAI(api_key=OPENAI_API_KEY)

print("Initializing OCR model...")
ocr = PaddleOCR(use_angle_cls=True, lang="en")

print("OCR model ready")

print("Loading sentence transformer...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

embedder.encode(["warmup"], show_progress_bar=False)
print("Embedder ready")


executor = ThreadPoolExecutor(max_workers=4)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "index"
UPLOADS_DIR = DATA_DIR / "uploads"

INDEX_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


def extract_text_from_pdf(pdf_path: str) -> list[str]:
    doc = fitz.open(pdf_path)
    pages_text: list[str] = []

    for page in doc:
        text = page.get_text().strip()
       
        if len(text) < 30:
            pix = page.get_pixmap(dpi=200)
            img_path = f"temp_{page.number}.png"
            pix.save(img_path)
            try:
                result = ocr.ocr(img_path)
                if result and result[0]:
                    text = " ".join([line[1][0] for line in result[0]])
            except:
                pass
            finally:
                try:
                    os.remove(img_path)
                except:
                    pass

        pages_text.append(text)
    return pages_text


def chunk_text(text: str, max_tokens: int = 500) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []

    for word in words:
        current.append(word)
        if len(current) >= max_tokens:
            chunks.append(" ".join(current))
            current = []

    if current:
        chunks.append(" ".join(current))

    return chunks


def classify_topic(text_chunk: str) -> str:
    prompt = f"""
Classify the topic or lesson name for the following educational content.
Return ONLY a short topic name.

Content:
{text_chunk}
"""

    res = client.responses.create(model="gpt-4.1-mini", input=prompt)
    return res.output_text.strip()


def classify_topics_batch(chunks: List[str], batch_size: int = 5) -> List[str]:
    topics = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        combined = "\n\n---\n\n".join([f"Chunk {j+1}:\n{chunk}" for j, chunk in enumerate(batch)])
        
        prompt = f"""
Classify the topic or lesson name for each of the following educational content chunks.
Return ONLY a short topic name for each chunk, one per line, in order.

Content:
{combined}
"""
        
        try:
            res = client.responses.create(model="gpt-4.1-mini", input=prompt)
            batch_topics = [t.strip() for t in res.output_text.strip().split("\n") if t.strip()]
      
            while len(batch_topics) < len(batch):
                batch_topics.append(batch_topics[-1] if batch_topics else "General")
            topics.extend(batch_topics[:len(batch)])
        except:
            for chunk in batch:
                topics.append(classify_topic(chunk))
    
    return topics


def build_index(chunks_with_meta: list[dict], index_path: Path, meta_path: Path) -> None:
    texts = [c["text"] for c in chunks_with_meta]
    embeddings = embedder.encode(texts, show_progress_bar=False)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, str(index_path))

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(chunks_with_meta, f, indent=2, ensure_ascii=False)


def ingest_pdf(pdf_path: Path, doc_id: Optional[str] = None) -> tuple[str, list[dict]]:
    doc_id = doc_id or uuid4().hex
    pages = extract_text_from_pdf(str(pdf_path))

    all_chunks: list[tuple[str, int]] = [] 
    for page_no, page_text in enumerate(pages):
        for chunk in chunk_text(page_text):
            all_chunks.append((chunk, page_no))
    
    chunk_texts = [c[0] for c in all_chunks]
    topics = classify_topics_batch(chunk_texts, batch_size=5)
    
    chunks_with_meta: list[dict] = []
    for (chunk, page_no), topic in zip(all_chunks, topics):
        chunks_with_meta.append(
            {"text": chunk, "topic": topic, "source": pdf_path.name, "page": page_no}
        )

    index_path = INDEX_DIR / f"{doc_id}.index"
    meta_path = INDEX_DIR / f"{doc_id}.json"
    build_index(chunks_with_meta, index_path, meta_path)

    return doc_id, chunks_with_meta


def _load_meta(doc_id: str) -> list[dict]:
    meta_path = INDEX_DIR / f"{doc_id}.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata for document '{doc_id}' not found.")
    return json.load(meta_path.open())


def _load_index(doc_id: str) -> faiss.Index:
    index_path = INDEX_DIR / f"{doc_id}.index"
    if not index_path.exists():
        raise FileNotFoundError(f"Index for document '{doc_id}' not found.")
    return faiss.read_index(str(index_path))


def ask(question: str, doc_id: str, topic: Optional[str] = None, top_k: int = 5) -> dict:
    meta = _load_meta(doc_id)
    top_k = max(1, min(top_k, len(meta)))

    if topic:
        filtered = [m for m in meta if m["topic"].lower() == topic.lower()]
        if not filtered:
            raise ValueError(f"No content found for topic '{topic}'.")

        texts = [m["text"] for m in filtered]
        embeddings = embedder.encode(texts, show_progress_bar=False)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)

        q_emb = embedder.encode([question])
        _, ids = index.search(q_emb, min(top_k, len(filtered)))
        context = "\n\n".join(filtered[i]["text"] for i in ids[0])
        used_topic = topic
    else:
        index = _load_index(doc_id)
        q_emb = embedder.encode([question])
        _, ids = index.search(q_emb, min(top_k, index.ntotal))
        context = "\n\n".join(meta[i]["text"] for i in ids[0])
        used_topic = None

    prompt = f"""
Answer the user strictly using ONLY the context below.

Context:
{context}

Question:
{question}
"""

    res = client.responses.create(model="gpt-4.1", input=prompt)
    return {"answer": res.output_text.strip(), "context": context, "topic": used_topic}


class Topic(BaseModel):
    topic_title: str
    explanation: str
    example: str
    student_reflection_question: str


class Lesson(BaseModel):
    lesson_number: int
    lesson_title: str
    lesson_objective: str
    topics: List[Topic]


class SyllabusOutput(BaseModel):
    subject: str
    assumed_student_level: str
    syllabus: List[Lesson]
    recommended_study_order_notes: str


class SyllabusRequest(BaseModel):
    doc_id: str
    max_lessons: int = 10


_syllabus_cache: dict[str, SyllabusOutput] = {}


def _get_corpus_sample(meta: list[dict], max_chars: int = 50000) -> str:
    texts = [item["text"].strip() for item in meta if item["text"].strip()]
    
    total_chars = sum(len(t) for t in texts)
    if total_chars <= max_chars:
        return "\n\n".join(texts)
    
    n = len(texts)
    if n <= 20:
        return "\n\n".join(texts)
    
    first = int(n * 0.3)
    last = int(n * 0.7)
    sampled = texts[:first] + texts[first:last] + texts[last:]
    
    result = []
    current_len = 0
    for text in sampled:
        if current_len + len(text) > max_chars:
            break
        result.append(text)
        current_len += len(text)
    
    return "\n\n".join(result)


def generate_syllabus_from_full_corpus(doc_id: str, max_lessons: int = 6):
    cache_key = f"{doc_id}_{max_lessons}"
    if cache_key in _syllabus_cache:
        return _syllabus_cache[cache_key]

    meta = _load_meta(doc_id)
    if not meta:
        raise RuntimeError("Corpus is empty. Cannot generate syllabus.")

    corpus_text = _get_corpus_sample(meta, max_chars=50000)

    system_prompt = """
You are an experienced school-level curriculum designer.

RULES:
1. Choose ONLY ONE subject from:
   Maths, English Lit, English Lang, Biology,
   Chemistry, Physics, French, German, Spanish.

2. Infer student level ONLY from the provided content.

3. Create a clear, progressive syllabus:
   - Ordered lessons
   - No repetition
   - Keep the intensity of the ideas and knowledge in the same level as the content fed

4. Use external knowledge ONLY to clarify ideas already present.

5. Each topic MUST include:
   - Explanation
   - Simple example
   - One reflective question

6. Output must strictly follow the provided schema.
"""

    user_prompt = f"""
Below is OCR-extracted educational content (representative sample).

CONTENT:
{corpus_text}

Create a syllabus with at most {max_lessons} lessons.
"""

    response = client.responses.parse(
        model="gpt-4o-2024-08-06",
        input=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        text_format=SyllabusOutput,
    )

    if response.output_parsed is None:
        raise RuntimeError("Model refused to generate syllabus.")

    _syllabus_cache[cache_key] = response.output_parsed
    return response.output_parsed


class UploadResponse(BaseModel):
    doc_id: str
    topics: List[str]
    chunk_count: int


class AskRequest(BaseModel):
    doc_id: str
    question: str
    topic: Optional[str] = None
    top_k: int = 5


class AskResponse(BaseModel):
    answer: str
    context: str
    topic: Optional[str] = None


class UserAnswerRequest(BaseModel):
    doc_id: str
    topic: str
    question: str
    user_answer: str


class UserAnswerResponse(BaseModel):
    question: str
    user_answer: str
    correct_answer: str
    topic_content: str
    feedback: str
    topic: str


app = FastAPI(title="Dynamic RAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    print("Server ready! All models loaded.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse, summary="Upload and index a PDF")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    doc_id = uuid4().hex
    pdf_path = UPLOADS_DIR / f"{doc_id}.pdf"

    try:
        content = await file.read()
        pdf_path.write_bytes(content)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}") from exc

    try:
        loop = asyncio.get_event_loop()
        _, chunks_with_meta = await loop.run_in_executor(executor, ingest_pdf, pdf_path, doc_id)
    except Exception as exc:
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    topics = sorted({c["topic"] for c in chunks_with_meta})
    return UploadResponse(doc_id=doc_id, topics=topics, chunk_count=len(chunks_with_meta))


@app.get("/topics/{doc_id}", summary="List detected topics for a document")
def list_topics(doc_id: str):
    meta = _load_meta(doc_id)
    return {"doc_id": doc_id, "topics": sorted({m["topic"] for m in meta})}


@app.post("/syllabus", response_model=SyllabusOutput, summary="Generate syllabus from a document corpus")
async def syllabus(payload: SyllabusRequest):
    try:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            executor, generate_syllabus_from_full_corpus, payload.doc_id, payload.max_lessons
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ask", response_model=AskResponse, summary="Ask a question (optionally scoped to a topic)")
def ask_question(payload: AskRequest):
    try:
        result = ask(payload.question, payload.doc_id, topic=payload.topic, top_k=payload.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AskResponse(**result)


@app.post("/topic-answer", response_model=AskResponse, summary="Ask a question scoped to a specific topic")
def ask_by_topic(payload: AskRequest):
    if not payload.topic:
        raise HTTPException(status_code=400, detail="Provide a topic to use this endpoint.")
    try:
        result = ask(payload.question, payload.doc_id, topic=payload.topic, top_k=payload.top_k)
    except ValueError as exc:
        try:
            meta = _load_meta(payload.doc_id)
            
            syllabus_key = f"{payload.doc_id}_10"
            syllabus = None
            for key in _syllabus_cache.keys():
                if key.startswith(f"{payload.doc_id}_"):
                    syllabus = _syllabus_cache[key]
                    break
            
            if not syllabus:
                try:
                    syllabus = generate_syllabus_from_full_corpus(payload.doc_id, max_lessons=10)
                    _syllabus_cache[f"{payload.doc_id}_10"] = syllabus
                except:
                    pass
            
            if syllabus:
                syllabus_topic = None
                for lesson in syllabus.syllabus:
                    for topic in lesson.topics:
                        if topic.topic_title.lower() == payload.topic.lower():
                            syllabus_topic = topic
                            break
                    if syllabus_topic:
                        break
                
                if syllabus_topic:
                    topic_query = f"{syllabus_topic.topic_title} {syllabus_topic.explanation}"
                    q_emb = embedder.encode([topic_query])
                    index = _load_index(payload.doc_id)
                    _, ids = index.search(q_emb, min(payload.top_k * 2, index.ntotal))
                    
                    context = "\n\n".join(meta[i]["text"] for i in ids[0][:payload.top_k])
                    
                    prompt = f"""
Answer the user strictly using ONLY the context below.

Context:
{context}

Question:
{payload.question}
"""
                    res = client.responses.create(model="gpt-4.1", input=prompt)
                    result = {
                        "answer": res.output_text.strip(),
                        "context": context,
                        "topic": payload.topic
                    }
                    return AskResponse(**result)
            
            raise HTTPException(
                status_code=404,
                detail=f"Topic '{payload.topic}' not found. Use topics from /topics/{payload.doc_id} or syllabus topic titles."
            ) from exc
        except FileNotFoundError as file_exc:
            raise HTTPException(status_code=404, detail=str(file_exc)) from file_exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AskResponse(**result)


@app.post("/submit-answer", response_model=UserAnswerResponse, summary="Submit user answer for a topic question and get feedback")
async def submit_user_answer(payload: UserAnswerRequest):
    try:
        meta = _load_meta(payload.doc_id)
        correct_result = None
        correct_answer = ""
        topic_chunks = None
        
        try:
            correct_result = ask(payload.question, payload.doc_id, topic=payload.topic, top_k=5)
            correct_answer = correct_result["answer"]
            topic_chunks = [m for m in meta if m["topic"].lower() == payload.topic.lower()]
        except ValueError as ve:
            syllabus_key = f"{payload.doc_id}_10"
            syllabus = None
            for key in _syllabus_cache.keys():
                if key.startswith(f"{payload.doc_id}_"):
                    syllabus = _syllabus_cache[key]
                    break
            
            if not syllabus:
                try:
                    loop = asyncio.get_event_loop()
                    syllabus = await loop.run_in_executor(
                        executor,
                        generate_syllabus_from_full_corpus,
                        payload.doc_id,
                        10
                    )
                    _syllabus_cache[f"{payload.doc_id}_10"] = syllabus
                except Exception as e:
                    print(f"Failed to generate syllabus: {e}")
                    pass
            else:
                topic_found_in_cache = False
                topic_lower = payload.topic.lower().strip()
                for lesson in syllabus.syllabus:
                    for topic_obj in lesson.topics:
                        if topic_obj.topic_title.lower().strip() == topic_lower:
                            topic_found_in_cache = True
                            break
                    if topic_found_in_cache:
                        break
                
                if not topic_found_in_cache:
                    try:
                        print(f"Topic '{payload.topic}' not in cached syllabus, regenerating...")
                        loop = asyncio.get_event_loop()
                        syllabus = await loop.run_in_executor(
                            executor,
                            generate_syllabus_from_full_corpus,
                            payload.doc_id,
                            10
                        )
                        _syllabus_cache[f"{payload.doc_id}_10"] = syllabus
                    except Exception as e:
                        print(f"Failed to regenerate syllabus: {e}")
                        pass
            
            if syllabus:
                syllabus_topic = None
                topic_lower = payload.topic.lower().strip()
                
                for lesson in syllabus.syllabus:
                    for topic_obj in lesson.topics:
                        if topic_obj.topic_title.lower().strip() == topic_lower:
                            syllabus_topic = topic_obj
                            break
                    if syllabus_topic:
                        break
                
                if not syllabus_topic:
                    for lesson in syllabus.syllabus:
                        for topic_obj in lesson.topics:
                            topic_title_lower = topic_obj.topic_title.lower().strip()
                            if topic_lower in topic_title_lower or topic_title_lower in topic_lower:
                                syllabus_topic = topic_obj
                                break
                        if syllabus_topic:
                            break
                
                if syllabus_topic:
                    topic_query = f"{syllabus_topic.topic_title} {syllabus_topic.explanation}"
                    q_emb = embedder.encode([topic_query])
                    index = _load_index(payload.doc_id)
                    _, ids = index.search(q_emb, min(10, index.ntotal))
                    
                    topic_chunks = [meta[i] for i in ids[0][:5]]
                    
                    q_emb_question = embedder.encode([payload.question])
                    _, ids_question = index.search(q_emb_question, min(5, index.ntotal))
                    context = "\n\n".join(meta[i]["text"] for i in ids_question[0])
                    
                    def get_answer():
                        prompt = f"""
Answer the user strictly using ONLY the context below.

Context:
{context}

Question:
{payload.question}
"""
                        res = client.responses.create(model="gpt-4.1", input=prompt)
                        return res.output_text.strip()
                    
                    loop = asyncio.get_event_loop()
                    correct_answer = await loop.run_in_executor(executor, get_answer)
                else:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Topic '{payload.topic}' not found. Available topics from syllabus: {', '.join([t.topic_title for lesson in syllabus.syllabus for t in lesson.topics])}"
                    )
            else:
                raise HTTPException(
                    status_code=404,
                    detail=f"Topic '{payload.topic}' not found in metadata. Could not generate syllabus to check syllabus topics."
                )
        
        topic_content = "\n\n".join([chunk["text"] for chunk in topic_chunks]) if topic_chunks else (correct_result.get("context", "") if correct_result else "")
        
        def get_feedback():
            feedback_prompt = f"""
You are an educational tutor providing feedback on a student's answer to a question.

Question: {payload.question}
Topic: {payload.topic}

Student's Answer:
{payload.user_answer}

Correct Answer (from the material):
{correct_answer}

Provide constructive feedback:
1. What the student got right
2. What they missed or got wrong
3. Key points they should remember
4. Encouragement to improve

Keep feedback concise and educational.
"""
            feedback_response = client.responses.create(model="gpt-4.1-mini", input=feedback_prompt)
            return feedback_response.output_text.strip()
        
        loop = asyncio.get_event_loop()
        feedback = await loop.run_in_executor(executor, get_feedback)
        
        return UserAnswerResponse(
            question=payload.question,
            user_answer=payload.user_answer,
            correct_answer=correct_answer,
            topic_content=topic_content[:1000] + "..." if len(topic_content) > 1000 else topic_content,
            feedback=feedback,
            topic=payload.topic
        )
        
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process answer: {exc}") from exc


__all__ = [
    "app",
    "ask",
    "build_index",
    "chunk_text",
    "classify_topic",
    "extract_text_from_pdf",
    "generate_syllabus_from_full_corpus",
    "ingest_pdf",
]