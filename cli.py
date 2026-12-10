"""Command-line maintenance tasks for the AI novel application."""

import argparse
import asyncio
import sys
from pathlib import Path


MIGRATION_REVISION = "0001_story_foundation"


def _revision_is_applied(required_revision, current_revisions, script_directory) -> bool:
    """Return whether an applied revision descends from the required revision."""
    from alembic.util.exc import CommandError

    if not current_revisions:
        return False

    try:
        script_directory.get_revision(required_revision)
        applied = False
        for current_revision in current_revisions:
            revision = script_directory.get_revision(current_revision)
            pending = [revision]
            seen = set()
            while pending:
                revision = pending.pop()
                if revision.revision == required_revision:
                    applied = True
                    break
                if revision.revision in seen:
                    continue
                seen.add(revision.revision)
                down_revisions = revision.down_revision
                if down_revisions is None:
                    continue
                if isinstance(down_revisions, str):
                    down_revisions = (down_revisions,)
                pending.extend(
                    script_directory.get_revision(down_revision)
                    for down_revision in down_revisions
                )
    except CommandError:
        # Unknown revisions indicate an outdated or otherwise incompatible DB.
        return False
    return applied


async def _require_migration() -> None:
    """Fail before seeding when the database has not been migrated."""
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    from alembic.config import Config
    from alembic.script import ScriptDirectory

    from .db.main import engine

    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text("SELECT version_num FROM alembic_version")
            )
            revisions = result.scalars().all()
    except SQLAlchemyError as exc:
        raise RuntimeError(
            "Database unavailable or migrations not applied; run `alembic upgrade head` first."
        ) from exc

    migration_config = Config()
    migration_config.set_main_option(
        "script_location", str(Path(__file__).resolve().parent / "migrations")
    )
    script_directory = ScriptDirectory.from_config(migration_config)
    if not _revision_is_applied(
        MIGRATION_REVISION, revisions, script_directory
    ):
        raise RuntimeError(
            "The story foundation migration is not applied; run `alembic upgrade head` first."
        )


async def _seed_legacy_story() -> bool:
    from .db.main import async_session_factory, engine
    from .services.legacy_spec import seed_legacy_story

    try:
        await _require_migration()
        async with async_session_factory() as session:
            async with session.begin():
                _, _, changed = await seed_legacy_story(session)
            return changed
    finally:
        await engine.dispose()


async def _run_command(command: str) -> int:
    from sqlalchemy.exc import SQLAlchemyError

    try:
        if command == "seed-legacy-story":
            changed = await _seed_legacy_story()
            if changed:
                print("Created or updated Existing Novel workspace/specification.")
            else:
                print(
                    "Existing Novel workspace/specification already present; "
                    "no changes made."
                )
            return 0
    except (RuntimeError, SQLAlchemyError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m ai_novel.cli")
    parser.add_argument("command", choices=["seed-legacy-story"])
    args = parser.parse_args()
    return asyncio.run(_run_command(args.command))


if __name__ == "__main__":
    raise SystemExit(main())
