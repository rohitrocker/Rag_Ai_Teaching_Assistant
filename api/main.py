
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from api.schemas import AskRequest, AskResponse
from services.rag_service import RAGService


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Load the RAG service once during application startup
    app.state.rag_service = RAGService(
        embeddings_path="embeddings.joblib"
    )

    yield

    # Cleanup if required
    app.state.rag_service = None


app = FastAPI(
    title="RAG AI Teaching Assistant API",
    description="Ask questions about course lecture videos.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():

    return {
        "message": "RAG AI Teaching Assistant API is running"
    }


@app.get("/health")
def health(request: Request):

    service = getattr(request.app.state, "rag_service", None)

    return {
        "status": "healthy" if service is not None else "unavailable"
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(
    payload: AskRequest,
    request: Request
):

    service = request.app.state.rag_service

    try:

        result = service.ask(
            query=payload.question.strip(),
            top_k=payload.top_k
        )

        return result

    except Exception as exc:

        raise HTTPException(
            status_code=503,
            detail=f"Unable to process question: {str(exc)}"
        )
