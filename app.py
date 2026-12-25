from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from rag_bot import ask_bot_with_sources, build_index

app = FastAPI(title="ShopEasy Support Bot")

# Load the store documents into the vector database once at startup
build_index()


# The shape of the JSON the API expects: {"question": "..."}
class Question(BaseModel):
    question: str


# API ENDPOINT: the frontend (or Postman, or a test) sends a question here
@app.post("/api/ask")
def ask(q: Question):
    question = q.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is empty")
    if len(question) > 500:
        raise HTTPException(status_code=400, detail="Question is too long")
    answer, chunks, sources, distances = ask_bot_with_sources(question)
    return {"answer": answer, "sources": sources}


# FRONTEND: send the chat page to the browser
@app.get("/", response_class=HTMLResponse)
def home():
    with open("index.html", encoding="utf-8") as f:
        return f.read()