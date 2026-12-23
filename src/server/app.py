import threading
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.server.generate import GenerationError
from src.server.pipeline import RAGPipeline

# Global quota protection (set slightly below Google AI Studio RPM limit)
RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_WINDOW_S = 60.0

_request_timestamps: deque[float] = deque()
_rate_limit_lock = threading.Lock()

pipeline = RAGPipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline.load()
    yield


app = FastAPI(title="Retrieval Engine", lifespan=lifespan)


def _check_rate_limit() -> None:
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_S

    with _rate_limit_lock:
        while _request_timestamps and _request_timestamps[0] <= cutoff:
            _request_timestamps.popleft()

        if len(_request_timestamps) >= RATE_LIMIT_REQUESTS:
            retry_after = int(_request_timestamps[0] + RATE_LIMIT_WINDOW_S - now) + 1
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(max(1, retry_after))},
            )

        _request_timestamps.append(now)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def reject_blank_question(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("question must not be blank")
        return stripped


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(pipeline.chunks)}


@app.post("/ask", dependencies=[Depends(_check_rate_limit)])
def ask(req: AskRequest) -> dict:
    try:
        return pipeline.query(req.question, k=req.k)
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc