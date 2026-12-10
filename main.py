from fastapi import FastAPI
from sqlmodel import text
from .db.main import async_session_factory, engine, settings
from contextlib import asynccontextmanager
from .routes.novel import router as novel_router
from .routes.chapters import router as chapters_router
from .routes.stories import router as stories_router
from .routes.frontend import router as frontend_router
from fastapi.middleware.cors import CORSMiddleware
import httpx
from .llm.openrouter import ConfigurationError, OpenRouterTransport
from .routes.generation import router as generation_router
from .routes.rewrite import router as rewrite_router
from .routes.library import router as library_router
from .routes.autostory import router as autostory_router
from .routes.reference_books import router as reference_books_router
from .services.generation.runner import GenerationRunner
from .services.reference_books import sync_book_folder


@asynccontextmanager
async def lifespan(app: FastAPI):
    provider_client = httpx.AsyncClient()
    transport = (
        OpenRouterTransport(settings, provider_client)
        if settings.OPENROUTER_API_KEY
        else _MissingProviderTransport()
    )
    app.state.transport = transport
    app.state.generation_runner = GenerationRunner(
        async_session_factory,
        transport,
        settings,
    )
    try:
        print("server is starting")
        async with engine.begin() as conn:
            await conn.execute(text("SELECT 1"))
            print("connection established")
        try:
            added = await sync_book_folder(async_session_factory)
            print(f"loaded {added} new reference books")
        except Exception as exc:
            print(f"reference books not loaded: {type(exc).__name__}")
        await app.state.generation_runner.recover()
        yield
    finally:
        print("Server shutting down....")
        await app.state.generation_runner.shutdown(grace_seconds=5.0)
        await provider_client.aclose()
        await engine.dispose()
        print("Server shut down")


app = FastAPI(
    title="AI Novel Worldbuilding API",
    description="An API for generating and managing AI-assisted novel worldbuilding elements.",
    version="1.0.0",
    lifespan=lifespan
)
# CORS settings - adjust origins as needed for your frontend

origins = [
    "http://127.0.0.1:5500",  # if you open your Vue index.html via VSCode Live Server
    "http://localhost:5500",  # another common live server port
    "http://127.0.0.1:8080",  # if you later use Vue CLI / Vite dev server
    "http://localhost:8080",
    "http://127.0.0.1:8000",  # optional (if frontend also served by FastAPI)
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,       # or ["*"] to allow all origins
    allow_credentials=True,
    allow_methods=["*"],         # allow all methods (GET, POST, etc.)
    allow_headers=["*"],         # allow all headers
)




app.include_router(novel_router, tags=["novel"])
app.include_router(chapters_router)
app.include_router(stories_router)
app.include_router(generation_router)
app.include_router(rewrite_router)
app.include_router(library_router)
app.include_router(autostory_router)
app.include_router(reference_books_router)
app.include_router(frontend_router)


class _MissingProviderTransport:
    """Defer absent credentials to a safe job failure instead of app startup."""

    async def complete(self, *_args, **_kwargs):
        raise ConfigurationError("OpenRouter API key is not configured")
