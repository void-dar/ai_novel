# app/story_service.py
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession
from ..models.main import Chapter, Character, Faction, Location, ChapterAppearance
from ..llm.mistra import generate_chapter_with_expansion, summarize_chapter, store_chapter_chunks
from typing import Dict
import json

async def create_chapter(prompt: str, session: AsyncSession, universe_id: int = 1, event_seed: dict = None) -> Dict:
    """
    Generates a chapter with Mistral + Ollama, stores it in Postgres,
    handles summarization, chunking, and multiverse tracking.
    """
    # 1️⃣ Generate chapter + summary
    result = await generate_chapter_with_expansion(prompt, session, event_seed)
    chapter_title = result.get("chapter_title", "Untitled Chapter")
    chapter_text = result.get("chapter_text", "")
    expansions = result.get("expansions", {})
    chapter_summary = await summarize_chapter(chapter_text)

    # 2️⃣ Determine chapter number within universe
    last_number_result = await session.exec(
        select(Chapter.number)
        .where(Chapter.universe_id == universe_id)
        .order_by(Chapter.number.desc())
    )
    last_number = last_number_result.first() or 0


    metadata = {
        "expansions": expansions,
        "event_seed": event_seed or {}
    }

    # 3️⃣ Save chapter
    chapter = Chapter(
        number=last_number + 1,
        title=chapter_title,
        text=chapter_text,
        summary=chapter_summary,
        meta_info=json.dumps(metadata),
        universe_id=universe_id
    )
    session.add(chapter)
    await session.commit()
    await session.refresh(chapter)

    # 4️⃣ Store chunks for embeddings
    await store_chapter_chunks(session, chapter.number, chapter_text)

    # 5️⃣ Process factions
    for f in expansions.get("new_factions", []):
        existing_result = await session.exec(
            select(Faction)
            .where(Faction.name == f["name"], Faction.universe_id == universe_id)
        )
        if not existing_result.first():
            faction = Faction(
                name=f["name"],
                type=f.get("type", "guild"),
                realm=f.get("realm"),
                description=f.get("description"),
                meta_info=json.dumps(f),
                universe_id=universe_id
            )
            session.add(faction)
    await session.commit()

    # 6️⃣ Process locations
    for l in expansions.get("new_locations", []):
        parent = None
        if l.get("parent"):
            parent_result = await session.exec(
                select(Location)
                .where(Location.name == l["parent"], Location.universe_id == universe_id)
            )
            parent = parent_result.first()
        existing_result = await session.exec(
            select(Location)
            .where(Location.name == l["name"], Location.universe_id == universe_id)
        )
        if not existing_result.first():
            location = Location(
                name=l["name"],
                type=l.get("type", "world"),
                description=l.get("description"),
                parent_id=parent.id if parent else None,
                meta_info=json.dumps(l),
                universe_id=universe_id
            )
            session.add(location)
    await session.commit()

    # 7️⃣ Process characters
    for c in expansions.get("new_characters", []):
        existing_result = await session.exec(
            select(Character)
            .where(Character.name == c["name"], Character.universe_id == universe_id)
        )
        if not existing_result.first():
            faction_result = await session.exec(
                select(Faction).where(Faction.name == c.get("faction"), Faction.universe_id == universe_id)
            )
            faction = faction_result.first()
            character = Character(
                name=c["name"],
                role=c.get("role", "side"),
                race=c.get("race"),
                power_level=c.get("power_level"),
                faction_id=faction.id if faction else None,
                description=c.get("description"),
                universe_id=universe_id
            )
            session.add(character)
            await session.commit()
            await session.refresh(character)

            appearance = ChapterAppearance(
                chapter_id=chapter.number,
                character_id=character.id,
                role_in_chapter=c.get("role")
            )
            session.add(appearance)
    await session.commit()

    return {
        "chapter_id": chapter.number,
        "chapter_text": chapter_text,
        "summary": chapter_summary,
        "expansions": expansions
    }
