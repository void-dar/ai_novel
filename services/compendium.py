"""Author-editable story entities (after Writingway's Compendium).

Chapter analysis creates and updates these rows automatically. An entry the
author saves can be locked so later chapters stop overwriting it. The lock is a
marker in the row's existing ``history`` list, so no migration is needed.
"""

from __future__ import annotations

from typing import Any

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from ..models.main import (
    Ability, ChapterAppearance, Character, Faction, Location, PowerSystem, Species,
)

LOCK = {"author_locked": True}

# kind -> (model, editable fields, defaults for required columns)
KINDS: dict[str, tuple[type, tuple[str, ...], dict[str, str]]] = {
    "character": (Character, ("name", "role", "pronoun", "race", "power_level", "age", "description"), {"role": "side"}),
    "faction": (Faction, ("name", "type", "realm", "description", "meta_info"), {"type": "group"}),
    "location": (Location, ("name", "type", "description", "meta_info"), {"type": "place"}),
    "power_system": (PowerSystem, ("name", "stage_order", "description", "meta_info"), {}),
    "species": (Species, ("name", "traits", "description", "meta_info"), {}),
    "ability": (Ability, ("name", "description"), {}),
}


def is_locked(row: Any) -> bool:
    return LOCK in (getattr(row, "history", None) or [])


def _view(kind: str, row: Any) -> dict[str, Any]:
    fields = {name: getattr(row, name) for name in KINDS[kind][1]}
    return {"kind": kind, "id": row.id, "locked": is_locked(row), "fields": fields}


async def list_entries(session: AsyncSession, story_id: int) -> list[dict[str, Any]]:
    entries = []
    for kind, (model, _fields, _defaults) in KINDS.items():
        result = await session.exec(select(model).where(model.story_id == story_id).order_by(model.id))
        entries.extend(_view(kind, row) for row in result.all())
    return entries


def _clean(kind: str, values: dict[str, Any]) -> dict[str, Any]:
    _model, fields, defaults = KINDS[kind]
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}")
    cleaned: dict[str, Any] = {}
    for name in fields:
        value = values.get(name)
        value = value.strip() if isinstance(value, str) else value
        if value in (None, ""):
            cleaned[name] = defaults.get(name)
        elif name == "age":
            cleaned[name] = int(value)
            if not 0 <= cleaned[name] <= 10_000:
                raise ValueError("Age is out of range")
        else:
            cleaned[name] = str(value)[:4_000]
    if not cleaned["name"]:
        raise ValueError("A name is required")
    return cleaned


async def save_entry(
    session: AsyncSession,
    story_id: int,
    kind: str,
    values: dict[str, Any],
    *,
    entry_id: int | None = None,
    locked: bool = True,
) -> dict[str, Any] | None:
    cleaned = _clean(kind, values)
    model = KINDS[kind][0]
    async with session.begin():
        if entry_id is None:
            row = model(story_id=story_id, **cleaned)
        else:
            row = await session.get(model, entry_id, with_for_update=True)
            if row is None or row.story_id != story_id:
                return None
            for name, value in cleaned.items():
                setattr(row, name, value)
        history = [item for item in (row.history or []) if item != LOCK]
        row.history = [*history, LOCK] if locked else history
        session.add(row)
        await session.flush()
        view = _view(kind, row)
    return view


async def delete_entry(session: AsyncSession, story_id: int, kind: str, entry_id: int) -> bool:
    model = KINDS[kind][0]
    # Columns pointing at the deleted row are cleared first.
    references = {
        "character": ((Location, "ruler_id"), (Ability, "character_id")),
        "faction": ((Character, "faction_id"),),
        "location": ((Character, "location_id"), (Location, "parent_id")),
        "power_system": ((Ability, "power_system_id"),),
    }.get(kind, ())
    async with session.begin():
        row = await session.get(model, entry_id, with_for_update=True)
        if row is None or row.story_id != story_id:
            return False
        for other, column in references:
            result = await session.exec(select(other).where(getattr(other, column) == entry_id))
            for item in result.all():
                setattr(item, column, None)
                session.add(item)
        if kind == "character":
            result = await session.exec(
                select(ChapterAppearance).where(ChapterAppearance.character_id == entry_id)
            )
            for item in result.all():
                await session.delete(item)
        await session.flush()
        await session.delete(row)
    return True
