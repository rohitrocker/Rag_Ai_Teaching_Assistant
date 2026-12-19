
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )


class RetrievedChunk(BaseModel):
    title: str
    number: int
    start: float
    end: float
    text: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk]
