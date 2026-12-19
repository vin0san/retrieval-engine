import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.server.generate import GenerationError
from src.server.pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    force=True,
)

pipeline = RAGPipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline.load()  # load once at startup
    yield


app = FastAPI(title="retrieval-engine", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(pipeline.chunks)}


@app.post("/ask")
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    try:
        return pipeline.query(req.question, k=req.k)
    except GenerationError as e:
        raise HTTPException(status_code=502, detail=str(e))