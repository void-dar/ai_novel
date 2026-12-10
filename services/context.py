# app/context_builder.py
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession as Session
from ..models.main import Chapter, Character, Faction, Location
import json

MAX_CHAPTERS = 10  # number of recent chapters to feed

async def build_world_context(session: Session) -> str:
    """
    Builds a structured context string for the AI, summarizing
    the world, factions, characters, locations, and recent events.
    """
    context = []

    # -------------------
    # Recent Chapters
    # -------------------
    recent_chapters = await session.exec(
        select(Chapter).order_by(Chapter.number.desc()).limit(MAX_CHAPTERS))
    recent_chapters = recent_chapters.all()
    
    if not recent_chapters:
        return "No prior chapters available."

    for ch in reversed(recent_chapters):
        context.append(f"Chapter {ch.number}: {ch.text[:300]}...")  # first 300 chars
        try:
            meta = json.loads(ch.meta_info or "{}")
            if meta.get("expansions"):
                context.append(f"Expansions: {meta['expansions']}")
        except json.JSONDecodeError:
            pass

    # -------------------
    # Key Factions
    # -------------------
    factions = await session.exec(select(Faction))
    factions = factions.all()
    faction_summaries = []
    for f in factions:
        faction_summaries.append(f"{f.name} ({f.type} in {f.realm or 'unknown'})")
    context.append(f"Factions: {', '.join(faction_summaries)}")

    # -------------------
    # Key Characters
    # -------------------
    characters = await session.exec(select(Character))
    characters = characters.all()
    char_summaries = []
    for c in characters:
        char_summaries.append(f"{c.name} ({c.role}, {c.race}, {c.power_level})")
    context.append(f"Characters: {', '.join(char_summaries)}")

    # -------------------
    # Locations
    # -------------------
    locations = await session.exec(select(Location))
    locations = locations.all()
    loc_summaries = []
    for l in locations:
        loc_summaries.append(f"{l.name} ({l.type})")
    context.append(f"Locations: {', '.join(loc_summaries)}")

    return "\n".join(context)
