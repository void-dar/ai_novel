"""Map the original embedded generation prompt into a versioned story spec."""

import ast
from pathlib import Path

from sqlmodel import select

from ..models.main import NovelSpecification, Story
from ..schemas.story import NovelSpecificationCreate, SpecificationData


SOURCE = "legacy embedded prompt"
SOURCE_FILE = "ai_novel/llm/mistra.py"
MAPPING_VERSION = 1
DEFAULT_STORY_NAME = "Existing Novel"


def _extract_prompt_source(source: str) -> str:
    """Return the prompt literal assigned within the chapter generation function."""
    module = ast.parse(source, filename=SOURCE_FILE)
    function = next(
        (
            node
            for node in module.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "generate_chapter_with_expansion"
        ),
        None,
    )
    if function is not None:
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "full_prompt"
                for target in node.targets
            ) and isinstance(node.value, ast.JoinedStr):
                segment = ast.get_source_segment(source, node.value)
                if segment is not None:
                    return segment
    raise RuntimeError(f"Could not locate legacy full_prompt in {SOURCE_FILE}")


def _source_prompt_text() -> str:
    """Return the exact prompt literal from the existing prompt implementation."""
    source_path = Path(__file__).resolve().parents[1] / "llm" / "mistra.py"
    return _extract_prompt_source(source_path.read_text(encoding="utf-8"))


def legacy_novel_spec() -> NovelSpecificationCreate:
    """Return the validated spec and source provenance for the existing novel."""
    return NovelSpecificationCreate(
        schema_version=MAPPING_VERSION,
        source=SOURCE,
        provenance={
            "source": SOURCE,
            "source_file": SOURCE_FILE,
            "mapping_version": MAPPING_VERSION,
            "source_text": _source_prompt_text(),
        },
        data=SpecificationData.model_validate({
            "genre": "dark cultivation fantasy",
            "subgenre": "cultivation fantasy",
            "themes": ["cultivation", "power", "wizards", "intersteller", "immortality", "enlightenment"],
            "tone": "Dark, gritty, morally grey, and progressively darker and more complex.",
            "atmosphere": "A dark cultivation wizard fantasy world with vivid, immersive detail.",
            "pov": "Primarily from the main character's perspective, with occasional POV switches.",
            "prose_preferences": "Immersive prose with vivid descriptions and dynamic interactions.",
            "pacing": "Natural progression, with each chapter building on the last.",
            "target_chapter_words": 4000,
            "world_requirements": (
                "Continuously expand a consistent world with abundant racial variety, "
                "including humans, elves, dwarves, orcs, goblins, demons, angels, dragons, "
                "undead, hybrids, fallen angels, machines, and mechanoids. Give new "
                "characters, factions, and locations distinct traits, motivations, and "
                "conflicts; keep power levels, factions, and locations consistent."
            ),
            "character_requirements": (
                "The main character is evil, cold, charismatic, and cunning; he is lascivious "
                "and has many romantic/sexual entanglements, doesn't share his women, "
                "and his women are loyal whether they like it or not. He can play meek or agreeable "
                "when it suits him while privately scheming. Gacha-style harem collection of "
                "distinct women (race, rank, ability, rarity) over many chapters; conquest matters "
                "more than courtship."
            ),
            "progression_requirements": (
                "The main character starts weak and grows to become the strongest. "
                "Power progression is clearly defined and escalates over time; the "
                "cultivation theme explores power, immortality, and enlightenment. "
                "The main character's power draws on dark, forbidden knowledge and abilities."
            ),
            "structure_requirements": (
                "Chapters should link and flow naturally, building on prior chapters, "
                "with unique, creative openings."
            ),
            "avoidances": [
                "Do not repeat chapter opening phrases or rely on a stock opening such as 'The story begins...'."
            ],
            "custom_instructions": "Write in English.",
        }),
    )


async def seed_legacy_story(session) -> tuple[Story, NovelSpecification, bool]:
    """Create the Existing Novel workspace/spec only when absent.

    The caller owns the transaction and commits only after both records are
    successfully written.
    """
    story_result = await session.exec(
        select(Story).where(Story.display_name == DEFAULT_STORY_NAME)
    )
    story = story_result.first()
    changed = False
    if story is None:
        story = Story(display_name=DEFAULT_STORY_NAME)
        session.add(story)
        await session.flush()
        changed = True

    specification_result = await session.exec(
        select(NovelSpecification).where(NovelSpecification.story_id == story.id)
    )
    specification = specification_result.first()
    if specification is None:
        spec_data = legacy_novel_spec()
        specification = NovelSpecification(
            story_id=story.id,
            schema_version=spec_data.schema_version,
            data=spec_data.data.model_dump(mode="json", exclude_none=True),
            source=spec_data.source,
            provenance=spec_data.provenance,
        )
        session.add(specification)
        changed = True
    elif (specification.data or {}).get("target_chapter_words") in (15000, 6000):
        specification.data = {
            **specification.data,
            "target_chapter_words": 4000,
        }
        changed = True

    return story, specification, changed
