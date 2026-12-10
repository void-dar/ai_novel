# app/api/story.py
from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/story", tags=["story"])

@router.post("/generate")
async def generate_chapter_endpoint():
    """Retired: clients must use the story-scoped durable generation API."""
    raise HTTPException(
        status_code=410,
        detail="This generation endpoint is retired; use /stories/{story_id}/generation/jobs.",
    )
