"""Atomic, retry-safe transition from a fully validated draft to story canon."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable

from sqlmodel import select

from ...models.main import (
    Ability,
    Chapter,
    ChapterAppearance,
    ChapterChunk,
    ChapterDraft,
    Character,
    Faction,
    GenerationJob,
    Location,
    PowerSystem,
    Species,
    Story,
)
from ...services.chunker import chunk_text
from ...services.compendium import is_locked


class PublicationConflict(RuntimeError):
    """The job/draft no longer satisfies the publication preconditions."""


_LEADING_ARTICLE = re.compile(r"^(the|an?)\s+", re.IGNORECASE)


def _entity_key_name(name: str) -> str:
    """Normalize an entity name for identity matching, not display.

    Production incident: "Obsidian Consortium" and "The Obsidian Consortium"
    were stored as two separate Faction rows (a plain casefold treats them as
    different strings), so the story ended up with duplicate, independently
    described entities for what the model clearly meant as the same faction.
    Every one of those rows gets fed into future prompts as established
    fact, so a fork like this reads as two factions where the story only
    ever intended one. Stripping a leading article before casefolding is a
    cheap, low-risk normalization that catches this specific, observed
    variant without attempting general fuzzy matching.
    """
    return _LEADING_ARTICLE.sub("", name.strip()).casefold()


def _apply_entity_update(row: Any, updates: dict[str, Any], chapter: Chapter) -> None:
    """Overwrite a re-mentioned entity's fields with an audit trail, not silence.

    Production incident: when a proposed entity already existed, nothing
    ever updated its fields -- a character's power level or a faction's
    status could go stale forever, and every future prompt kept citing the
    outdated fact as established truth (the entity had a valid provenance,
    the description just never caught up with the story). Only overwrite a
    field when the newly-proposed value is truthy, so an incomplete
    extraction can never blank out a fact that was previously known; the
    superseded value is appended to `history` (never discarded) so the
    change is both applied and auditable.
    """
    if is_locked(row):
        return
    changed = {
        field: getattr(row, field)
        for field, value in updates.items()
        if value and getattr(row, field) != value
    }
    if not changed:
        return
    row.history = [
        *(row.history or []),
        {"chapter_id": chapter.id, "chapter_number": chapter.number, **changed},
    ]
    for field, value in updates.items():
        if value:
            setattr(row, field, value)


async def publish_draft(
    session_factory: Callable[[], Any],
    job_id: int,
    draft_id: int,
    *,
    validation_draft_id: int | None = None,
    after_write: Callable[[str], None] | None = None,
) -> Chapter:
    """Publish all canonical rows in one transaction, or persist none of them."""
    async with session_factory() as session:
        async with session.begin():
            job = await session.get(GenerationJob, job_id, with_for_update=True)
            if job is None:
                raise PublicationConflict("Generation job not found")
            draft = await session.get(ChapterDraft, draft_id, with_for_update=True)
            authorized_revalidation = (
                validation_draft_id == draft_id
                and (job.stage_progress or {}).get("revalidate_draft_id") == draft_id
                and draft is not None
                and draft.story_id == job.story_id
            )
            if draft is None or (
                (draft.generation_job_id != job.id and not authorized_revalidation)
                or draft.story_id != job.story_id
            ):
                raise PublicationConflict("Draft does not belong to this job and story")
            existing_result = await session.exec(
                select(Chapter).where(
                    Chapter.generation_job_id == draft.generation_job_id
                )
            )
            existing = existing_result.first()
            if existing is not None:
                return existing
            if job.status not in {"running", "warning_review"} or job.cancellation_requested:
                raise PublicationConflict("Generation job is not eligible for publication")
            if validation_draft_id is not None and job.cancellation_requested:
                raise PublicationConflict("Validation job was cancelled")
            if validation_draft_id is not None and job.stage != "publication":
                raise PublicationConflict("Validation job is not ready to publish")
            if draft.published_at is not None:
                raise PublicationConflict("Draft is already published without its chapter link")
            validation = draft.validation_result or {}
            if (
                validation_draft_id is not None
                and validation_draft_id != draft.id
            ):
                raise PublicationConflict("Validation does not belong to this draft")
            if draft.validation_revision is None or draft.validation_revision != draft.content_revision:
                raise PublicationConflict("Draft validation is missing or stale")
            # `passed` is already the single source of truth (computed in
            # pipeline.py/runner.py using the same hard-blocker-only policy:
            # a soft finding -- a missed beat, an over-length chapter, the
            # model's own subjective severity call -- no longer prevents
            # publication once the bounded revision budget is spent). This
            # used to re-check every finding's severity/blocking flag too,
            # which silently reimposed the old all-warnings-block policy here
            # even after the pipeline itself had been relaxed.
            if validation.get("passed") is not True:
                raise PublicationConflict("Draft has unresolved validation findings")
            if not draft.current_text.strip() or not (draft.proposed_title or "").strip():
                raise PublicationConflict("Draft title and text are required")

            story_result = await session.exec(
                select(Story).where(Story.id == job.story_id).with_for_update()
            )
            story = story_result.first()
            if story is None:
                raise PublicationConflict("Story not found")
            sequence_result = await session.exec(
                select(Chapter.number)
                .where(Chapter.story_id == job.story_id)
                .order_by(Chapter.number.desc())
                .limit(1)
            )
            previous_number = sequence_result.first()
            if previous_number is not None and not isinstance(previous_number, int):
                previous_number = previous_number[0]
            chapter = Chapter(
                story_id=job.story_id,
                generation_job_id=draft.generation_job_id,
                number=(previous_number or 0) + 1,
                title=draft.proposed_title.strip(),
                text=draft.current_text,
                summary=_summary_for_job(job, draft),
                universe_id=1,
                relationships=await _relationships_for_chapter(session, job, draft, previous_number),
            )
            session.add(chapter)
            await session.flush()
            if after_write:
                after_write("chapter")

            analysis = _analysis_for_job(job, draft)
            existing_entities = await _existing_entities(session, job.story_id)
            story_entity_names = {
                name for _model, name in existing_entities
            }
            entities_by_name: dict[str, Any] = {}
            # Production incident: a character's `reference` (e.g. naming
            # their faction) was validated -- publication blocked if it
            # didn't resolve to a known entity name -- but the resolved
            # relationship itself was never actually written anywhere, so
            # Character.faction_id stayed null forever no matter how many
            # chapters correctly named a character's faction. Resolution is
            # deferred to after every entity type is created/updated below,
            # since a character's faction may be proposed for the first time
            # in this same response, after the character loop below runs.
            pending_character_faction_refs: list[tuple[Any, str]] = []
            for proposed in analysis.get("proposed_characters", []):
                entity_key = (Character, _entity_key_name(proposed["name"]))
                row = existing_entities.get(entity_key)
                if row is None:
                    row = Character(
                        story_id=job.story_id,
                        name=proposed["name"],
                        role=proposed.get("role") or "side",
                        race=proposed.get("race"),
                        power_level=proposed.get("power_level"),
                        pronoun=proposed.get("pronoun"),
                        age=proposed.get("age"),
                        description=proposed.get("description"),
                    )
                    session.add(row)
                    await session.flush()
                    existing_entities[(Character, _entity_key_name(row.name))] = row
                else:
                    _apply_entity_update(
                        row,
                        {
                            "role": proposed.get("role"),
                            "race": proposed.get("race"),
                            "power_level": proposed.get("power_level"),
                            "pronoun": proposed.get("pronoun"),
                            "age": proposed.get("age"),
                            "description": proposed.get("description"),
                        },
                        chapter,
                    )
                    session.add(row)
                entities_by_name[_entity_key_name(row.name)] = row
                story_entity_names.add(_entity_key_name(row.name))
                reference = proposed.get("reference")
                if reference:
                    pending_character_faction_refs.append((row, reference))
                if row.name.casefold() in draft.current_text.casefold():
                    session.add(
                        ChapterAppearance(
                            story_id=job.story_id,
                            chapter_id=chapter.id,
                            character_id=row.id,
                            role_in_chapter=proposed.get("role") or "appears",
                        )
                    )
            for proposed in analysis.get("proposed_factions", []):
                entity_key = (Faction, _entity_key_name(proposed["name"]))
                row = existing_entities.get(entity_key)
                if row is None:
                    row = Faction(
                        story_id=job.story_id,
                        name=proposed["name"],
                        type=proposed.get("type") or "group",
                        realm=proposed.get("realm"),
                        description=proposed.get("description"),
                        meta_info=proposed.get("meta_info"),
                    )
                    session.add(row)
                    await session.flush()
                    existing_entities[(Faction, _entity_key_name(row.name))] = row
                else:
                    _apply_entity_update(
                        row,
                        {
                            "type": proposed.get("type"),
                            "realm": proposed.get("realm"),
                            "description": proposed.get("description"),
                            "meta_info": proposed.get("meta_info"),
                        },
                        chapter,
                    )
                    session.add(row)
                entities_by_name[_entity_key_name(row.name)] = row
                story_entity_names.add(_entity_key_name(row.name))
            # A location's `reference` means the parent location it belongs
            # to (the same "belongs to or is led by" semantics as a
            # character's faction reference); `ruler_reference` is a second,
            # distinct field since a location can have both a parent and a
            # ruler at once. Both are resolved after every entity type
            # exists, same as pending_character_faction_refs above.
            pending_location_parent_refs: list[tuple[Any, str]] = []
            pending_location_ruler_refs: list[tuple[Any, str]] = []
            for proposed in analysis.get("proposed_locations", []):
                entity_key = (Location, _entity_key_name(proposed["name"]))
                row = existing_entities.get(entity_key)
                if row is None:
                    row = Location(
                        story_id=job.story_id,
                        name=proposed["name"],
                        type=proposed.get("type") or "place",
                        description=proposed.get("description"),
                        meta_info=proposed.get("meta_info"),
                    )
                    session.add(row)
                    await session.flush()
                    existing_entities[(Location, _entity_key_name(row.name))] = row
                else:
                    _apply_entity_update(
                        row,
                        {
                            "type": proposed.get("type"),
                            "description": proposed.get("description"),
                            "meta_info": proposed.get("meta_info"),
                        },
                        chapter,
                    )
                    session.add(row)
                entities_by_name[_entity_key_name(row.name)] = row
                story_entity_names.add(_entity_key_name(row.name))
                parent_reference = proposed.get("reference")
                if parent_reference:
                    pending_location_parent_refs.append((row, parent_reference))
                ruler_reference = proposed.get("ruler_reference")
                if ruler_reference:
                    pending_location_ruler_refs.append((row, ruler_reference))
            for proposed in analysis.get("proposed_power_systems", []):
                entity_key = (PowerSystem, _entity_key_name(proposed["name"]))
                row = existing_entities.get(entity_key)
                if row is None:
                    row = PowerSystem(
                        story_id=job.story_id,
                        name=proposed["name"],
                        description=proposed.get("description"),
                        stage_order=proposed.get("stage_order"),
                        meta_info=proposed.get("meta_info"),
                    )
                    session.add(row)
                    await session.flush()
                    existing_entities[(PowerSystem, _entity_key_name(row.name))] = row
                else:
                    _apply_entity_update(
                        row,
                        {
                            "description": proposed.get("description"),
                            "stage_order": proposed.get("stage_order"),
                            "meta_info": proposed.get("meta_info"),
                        },
                        chapter,
                    )
                    session.add(row)
                entities_by_name[_entity_key_name(row.name)] = row
                story_entity_names.add(_entity_key_name(row.name))
            for proposed in analysis.get("proposed_species", []):
                entity_key = (Species, _entity_key_name(proposed["name"]))
                row = existing_entities.get(entity_key)
                if row is None:
                    row = Species(
                        story_id=job.story_id,
                        name=proposed["name"],
                        description=proposed.get("description"),
                        traits=proposed.get("traits"),
                        meta_info=proposed.get("meta_info"),
                    )
                    session.add(row)
                    await session.flush()
                    existing_entities[(Species, _entity_key_name(row.name))] = row
                else:
                    _apply_entity_update(
                        row,
                        {
                            "description": proposed.get("description"),
                            "traits": proposed.get("traits"),
                            "meta_info": proposed.get("meta_info"),
                        },
                        chapter,
                    )
                    session.add(row)
                entities_by_name[_entity_key_name(row.name)] = row
                story_entity_names.add(_entity_key_name(row.name))
            # Abilities are their own proposal type, not a ProposedEntity,
            # because an ability can link to *two* other entities at once
            # (the character who has it and the power system it belongs
            # to) -- something the single shared `reference` field can't
            # express. Ability was previously an entire entity type never
            # created or read anywhere in the generation pipeline.
            pending_ability_character_refs: list[tuple[Any, str]] = []
            pending_ability_power_system_refs: list[tuple[Any, str]] = []
            for proposed in analysis.get("proposed_abilities", []):
                entity_key = (Ability, _entity_key_name(proposed["name"]))
                row = existing_entities.get(entity_key)
                if row is None:
                    row = Ability(
                        story_id=job.story_id,
                        name=proposed["name"],
                        description=proposed.get("description"),
                    )
                    session.add(row)
                    await session.flush()
                    existing_entities[(Ability, _entity_key_name(row.name))] = row
                else:
                    _apply_entity_update(row, {"description": proposed.get("description")}, chapter)
                    session.add(row)
                entities_by_name[_entity_key_name(row.name)] = row
                story_entity_names.add(_entity_key_name(row.name))
                character_reference = proposed.get("character_reference")
                if character_reference:
                    pending_ability_character_refs.append((row, character_reference))
                power_system_reference = proposed.get("power_system_reference")
                if power_system_reference:
                    pending_ability_power_system_refs.append((row, power_system_reference))
            for proposed_group in (
                analysis.get("proposed_characters", []),
                analysis.get("proposed_factions", []),
                analysis.get("proposed_locations", []),
                analysis.get("proposed_power_systems", []),
                analysis.get("proposed_species", []),
            ):
                for proposed in proposed_group:
                    reference = proposed.get("reference")
                    if reference and _entity_key_name(reference) not in story_entity_names:
                        raise PublicationConflict("Proposed entity reference is unresolved")
            for proposed in analysis.get("proposed_locations", []):
                ruler_reference = proposed.get("ruler_reference")
                if ruler_reference and _entity_key_name(ruler_reference) not in story_entity_names:
                    raise PublicationConflict("Proposed location ruler_reference is unresolved")
            for proposed in analysis.get("proposed_abilities", []):
                for field in ("character_reference", "power_system_reference"):
                    value = proposed.get(field)
                    if value and _entity_key_name(value) not in story_entity_names:
                        raise PublicationConflict(f"Proposed ability {field} is unresolved")
            for character_row, reference in pending_character_faction_refs:
                faction_row = existing_entities.get((Faction, _entity_key_name(reference)))
                if faction_row is not None and character_row.faction_id != faction_row.id:
                    character_row.faction_id = faction_row.id
                    session.add(character_row)
            for location_row, reference in pending_location_parent_refs:
                parent_row = existing_entities.get((Location, _entity_key_name(reference)))
                if parent_row is not None and location_row.parent_id != parent_row.id:
                    location_row.parent_id = parent_row.id
                    session.add(location_row)
            for location_row, reference in pending_location_ruler_refs:
                ruler_row = existing_entities.get((Character, _entity_key_name(reference)))
                if ruler_row is not None and location_row.ruler_id != ruler_row.id:
                    location_row.ruler_id = ruler_row.id
                    session.add(location_row)
            for ability_row, reference in pending_ability_character_refs:
                character_row = existing_entities.get((Character, _entity_key_name(reference)))
                if character_row is not None and ability_row.character_id != character_row.id:
                    ability_row.character_id = character_row.id
                    session.add(ability_row)
            for ability_row, reference in pending_ability_power_system_refs:
                power_system_row = existing_entities.get((PowerSystem, _entity_key_name(reference)))
                if power_system_row is not None and ability_row.power_system_id != power_system_row.id:
                    ability_row.power_system_id = power_system_row.id
                    session.add(ability_row)
            if after_write:
                after_write("entities")

            for number, text in enumerate(chunk_text(draft.current_text, max_words=200)):
                session.add(
                    ChapterChunk(
                        story_id=job.story_id,
                        chapter_id=chapter.id,
                        chunk_number=number,
                        text=text,
                        universe_id=chapter.universe_id,
                    )
                )
            if after_write:
                after_write("chunks")

            draft.published_at = datetime.now(timezone.utc)
            job.status = "published"
            job.stage = "publication"
            job.finished_at = draft.published_at
            job.error_category = None
            job.error_message = None
            job.stage_progress = {
                **(job.stage_progress or {}),
                "published_chapter_id": chapter.id,
            }
            if validation_draft_id is not None:
                original_job = await session.get(
                    GenerationJob, draft.generation_job_id, with_for_update=True
                )
                if original_job is None or original_job.status != "warning_review":
                    raise PublicationConflict("Original generation job is no longer eligible")
                original_job.status = "published"
                original_job.finished_at = draft.published_at
                original_job.stage_progress = {
                    **(original_job.stage_progress or {}),
                    "published_chapter_id": chapter.id,
                }
                session.add(original_job)
            else:
                job.stage_progress = {
                    **(job.stage_progress or {}),
                    "published_chapter_id": chapter.id,
                }
            session.add(draft)
            session.add(job)
            if after_write:
                after_write("terminal")
            await session.flush()
            return chapter


def _analysis_for_job(job: GenerationJob, draft: ChapterDraft) -> dict[str, Any]:
    stage_result = (job.stage_progress or {}).get("analysis", {})
    if not isinstance(stage_result, dict):
        return {}
    return stage_result


async def _relationships_for_chapter(
    session: Any, job: GenerationJob, draft: ChapterDraft, previous_number: int | None
) -> list[dict[str, Any]]:
    """This chapter's relationship index, or the previous chapter's carried forward."""
    value = (job.stage_progress or {}).get("relationships")
    if value is None and draft.generation_job_id != job.id:
        original = await session.get(GenerationJob, draft.generation_job_id)
        value = ((original.stage_progress if original else None) or {}).get("relationships")
    if value is None and previous_number:
        result = await session.exec(
            select(Chapter).where(Chapter.story_id == job.story_id, Chapter.number == previous_number)
        )
        previous = result.first()
        value = getattr(previous, "relationships", None)
    return value if isinstance(value, list) else []


def _summary_for_job(job: GenerationJob, draft: ChapterDraft) -> str | None:
    summary = (job.stage_progress or {}).get("summary")
    if isinstance(summary, str) and summary.strip():
        return summary[:4000]
    validation_summary = (draft.validation_result or {}).get("summary")
    return validation_summary[:4000] if isinstance(validation_summary, str) else None


async def _existing_entities(session: Any, story_id: int) -> dict[tuple[type, str], Any]:
    entities: dict[tuple[type, str], Any] = {}
    for model in (Character, Faction, Location, PowerSystem, Species, Ability):
        result = await session.exec(select(model).where(model.story_id == story_id))
        for row in result.all():
            if row.name:
                entities.setdefault((model, _entity_key_name(row.name)), row)
    return entities
