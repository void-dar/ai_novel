from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse


router = APIRouter()
FRONTEND_FILE = Path(__file__).resolve().parents[1] / "frontend" / "index.html"


@router.get("/", include_in_schema=False)
async def frontend():
    return FileResponse(FRONTEND_FILE, media_type="text/html")
