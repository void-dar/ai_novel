"""HTTP API for the style-reference library (ingested epubs, prose inspiration only)."""

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlmodel.ext.asyncio.session import AsyncSession

from ..db.main import get_db
from ..schemas.reference import ReferenceBookRead
from ..services.epub_ingest import EpubParseError
from ..services.reference_books import (
    delete_reference_book,
    ingest_epub,
    list_reference_books,
)

router = APIRouter(prefix="/reference-books", tags=["reference-books"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@router.get("", response_model=list[ReferenceBookRead])
async def reference_books(
    story_id: int | None = Query(default=None),
    session: AsyncSession = Depends(get_db),
):
    rows = await list_reference_books(session, story_id=story_id)
    return [
        ReferenceBookRead.model_validate({**book.model_dump(), "chunk_count": count})
        for book, count in rows
    ]


@router.post("", response_model=ReferenceBookRead, status_code=status.HTTP_201_CREATED)
async def upload_reference_book(
    file: UploadFile = File(...),
    story_id: int | None = Query(default=None),
    title: str | None = Query(default=None),
    session: AsyncSession = Depends(get_db),
):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="Epub file is too large"
        )
    try:
        book, chunk_count = await ingest_epub(
            session,
            data=data,
            filename=file.filename or "upload.epub",
            title_override=title,
            story_id=story_id,
        )
    except EpubParseError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ReferenceBookRead.model_validate(
        {**book.model_dump(), "chunk_count": chunk_count}
    )


@router.delete("/{book_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_reference_book(book_id: int, session: AsyncSession = Depends(get_db)):
    deleted = await delete_reference_book(session, book_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Reference book not found")
