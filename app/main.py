import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1 import health, chat

def create_application() -> FastAPI:
    app = FastAPI(
        title="AI Medical Assistant - Production RAG API",
        description="Enterprise Retrieval-Augmented Generation API for context-aware symptom analysis.",
        version="1.0.0"
    )

    # Allow CORS for trusted frontend domains
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Restrict to your specific AWS CloudFront or domain in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Session-ID"],
    )

    # Custom Middleware to inject server processing time header into every response
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start_time = time.perf_counter()
        response = await call_next(request)
        process_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        response.headers["X-Process-Time-Ms"] = str(process_time_ms)
        return response

    # Include REST API Routers
    app.include_router(health.router, prefix="", tags=["Infrastructure Probes"])
    app.include_router(chat.router, prefix="", tags=["RAG Query Engine"])

    return app

app = create_application()