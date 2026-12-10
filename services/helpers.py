# app/services/helpers.py
from sqlmodel.ext.asyncio.session import AsyncSession as Asyncdb
from ..models.main import Faction, Location, Chapter
from sqlmodel import select

async def get_next_chapter_number(db: Asyncdb) -> int:
    result = await db.exec(select(Chapter).order_by(Chapter.number.desc()))
    last_chapter = result.first()
    return (last_chapter.number + 1) if last_chapter else 1

async def get_or_create_faction(db: Asyncdb, name: str, ftype: str = "unknown", description: str = None):
    result = await db.exec(select(Faction).where(Faction.name == name))
    faction = result.first()
    if not faction:
        faction = Faction(name=name, type=ftype, description=description)
        db.add(faction)
        await db.commit()
        await db.refresh(faction)
    return faction

async def get_or_create_location(db: Asyncdb, name: str, ltype: str = "world", description: str = None, parent: str = None):
    result = await db.exec(select(Location).where(Location.name == name))
    location = result.first()
    if not location:
        parent_id = None
        if parent:
            parent_result = await db.exec(select(Location).where(Location.name == parent))
            parent_loc = parent_result.first()
            if parent_loc:
                parent_id = parent_loc.id
        location = Location(name=name, type=ltype, description=description, parent_id=parent_id)
        db.add(location)
        await db.commit()
        await db.refresh(location)
    return location
