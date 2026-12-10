# Serial Fiction Engine Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish a new empty local PostgreSQL database, migration-managed story/specification schema, preserve the existing novel prompt as story-specific requirements, and evolve the current reader into an Ink & parchment story workspace.

**Architecture:** Keep the current FastAPI, async SQLModel, and Vue 3 reader. Add `Story` and JSON-backed, schema-versioned `NovelSpecification` as an independent layer, make chapter reads story-scoped while preserving legacy unscoped list compatibility, and use Alembic for all schema creation/evolution. Configure a dedicated local PostgreSQL database without importing or modifying `infinite`; the UI consumes the new story/specification endpoints and retains its reader.

**Tech Stack:** Python 3.13, FastAPI, SQLModel/SQLAlchemy async, PostgreSQL/asyncpg, Alembic, Pydantic v2, Vue 3 (existing CDN build), pytest-compatible tests if available; use Python `unittest` if no test runner is installed.

---

## File map

| Path | Responsibility |
|---|---|
| `ai_novel/.env` | Local-only database URL for the new application DB; preserve unrelated values and do not print credentials. |
| `ai_novel/config.py` | Required environment-backed settings and database URL validation. |
| `ai_novel/db/main.py` | Async engine/session lifecycle only; no implicit `create_all`. |
| `ai_novel/models/main.py` | Existing entities plus Story and Story/Chapter ownership links. `Story.display_name` is a workspace label; the novel's requested title lives in its specification. |
| `ai_novel/schemas/story.py` | API validation models for specification and story CRUD. |
| `ai_novel/services/legacy_spec.py` | Explicit mapping of the existing novel prompt's story preferences to data, with provenance. |
| `ai_novel/services/stories.py` | Transactional story/specification operations. |
| `ai_novel/routes/stories.py` | Story list/detail/create/update and specification HTTP boundary. |
| `ai_novel/routes/chapters.py` | Empty-safe chapter list and story-scoped reader lookups. |
| `ai_novel/main.py` | Router registration and fail-fast startup/readiness behavior. |
| `ai_novel/alembic.ini`, `ai_novel/migrations/**` | Alembic configuration, async migration environment, and initial schema migration. |
| `ai_novel/tests/**` | Unit and API contract regression tests. |
| `ai_novel/frontend/index.html` | Incrementally evolved Vue reader/workspace UI, story selection, specification form, states, and responsive Ink & parchment layout. |
| `ai_novel/docs/specs/2026-09-26-serial-fiction-foundation-design.md` | Approved design; source of truth for milestone scope. |

Do not modify unrelated top-level project directories. Do not include secret values in code, tests, or output. Do not commit changes unless separately requested.

## Task 1: Add validated application settings and establish the isolated local database

**Files:**
- Create: `ai_novel/config.py`
- Modify: `ai_novel/.env` (only `DATABASE_URL`, preserving every other variable)
- Modify: `ai_novel/db/main.py`
- Test: `ai_novel/tests/test_config.py`

- [ ] **Step 1: Add configuration tests** for missing `DATABASE_URL`, malformed/non-PostgreSQL URL, and accepting a local async PostgreSQL URL. Do not include the URL value in test failure output.
- [ ] **Step 2: Run the tests and confirm they fail** because application settings do not exist.
- [ ] **Step 3: Implement `Settings`** with `DATABASE_URL` required, PostgreSQL-only, and no secret-bearing repr/logging. Load `.env` before engine construction. In `db/main.py`, construct the engine from settings with `echo=False`; remove import-time use of an unset URL.
- [ ] **Step 4: Run the settings tests** and confirm the expected validation behavior.
- [ ] **Step 5: Inspect local PostgreSQL auth without changing the existing DB.** Verify socket/TCP behavior and whether the process can execute `sudo -n -u postgres psql`. If available, create a dedicated empty database named `ai_serial_fiction` and a least-privilege local role restricted to that database. Prefer peer-authenticated local socket access for the current OS account if pg_hba supports it; otherwise provision a dedicated password role and keep the generated credential only in ignored `.env`. Never reuse or connect to `infinite` for schema setup.
- [ ] **Step 6: Replace only `DATABASE_URL`** in the ignored app `.env` with the new database URL. Preserve existing values (do not print them); ensure a new local path/socket connection works with `psql` and asyncpg. If elevated PostgreSQL provisioning is blocked, do not weaken auth or touch another database; record the specific blocker and leave config pointing only at the intended new DB.
- [ ] **Step 7: Verify database identity and emptiness** using a read-only query returning database name, current role, and user-table count. Expected database is `ai_serial_fiction`; no story/chapter rows or imported legacy records exist.

## Task 2: Add Story and NovelSpecification domain/schema with migration baseline

**Files:**
- Modify: `ai_novel/models/main.py`
- Create: `ai_novel/schemas/story.py`
- Create: `ai_novel/alembic.ini`
- Create: `ai_novel/migrations/env.py`
- Create: `ai_novel/migrations/script.py.mako`
- Create: `ai_novel/migrations/versions/0001_story_foundation.py`
- Modify: `ai_novel/db/main.py`
- Test: `ai_novel/tests/test_story_schema.py`

- [ ] **Step 1: Write failing schema tests** for Story identity/title/timestamps, optional NovelSpecification fields, JSON round-trip, unknown/custom user instruction preservation, and schema-version validation. At minimum include a partial spec and a populated spec containing genre, tone, POV, target words, maturity/content preferences, and custom instructions.
- [ ] **Step 2: Run schema tests and verify failure** because the models/schemas do not exist.
- [ ] **Step 3: Add `Story` and `NovelSpecification`** SQLModel tables. Use `Story.display_name` for the workspace label and keep the user's intended novel title inside the specification. Use a story FK and a JSON column for optional specification data, a schema version, and source provenance; avoid one database column per optional prompt preference. Add nullable `Chapter.story_id` for future story scoping and backwards-compatible rows. Use timezone-aware UTC timestamps and a uniqueness constraint for one current specification per story.
- [ ] **Step 4: Add Pydantic request/response schemas** with optional fields and `extra="allow"` only where unknown/custom story requirements must round-trip. Validate positive chapter word targets and bounded title length; do not impose content sanitization.
- [ ] **Step 5: Run the schema tests** and confirm validation/serialization passes.
- [ ] **Step 6: Configure Alembic** to import all SQLModel metadata and use the async application URL. Remove `create_all` from normal startup; retain an explicit test-only schema helper only if needed.
- [ ] **Step 7: Generate and inspect the initial migration** against an empty `ai_serial_fiction` DB. Migration must create existing application tables plus Story/specification additions, never drop data/tables, and include PostgreSQL array support for existing `ChapterChunk.embedding`.
- [ ] **Step 8: Apply migration and verify** `alembic upgrade head`, `alembic current`, and `alembic check`/autogenerate has no uncommitted model differences. Query only the new database.

## Task 3: Preserve the legacy prompt as an explicit story specification

**Files:**
- Create: `ai_novel/services/legacy_spec.py`
- Create: `ai_novel/tests/test_legacy_spec.py`
- Create: `ai_novel/cli.py` (idempotent bootstrap command)

- [ ] **Step 1: Write mapping tests** for the existing prompt's preferences: dark cultivation fantasy genre/tone, protagonist traits, progression, broad race/world variety, MC-oriented POV with possible switches, immersive prose, natural continuity/unique openings, English, configurable 15,000-word default, and preservation of custom user instructions. Assert JSON-output/parser constraints and repetitive output bans are not treated as story preferences.
- [ ] **Step 2: Run tests and confirm failure** because there is no legacy mapping.
- [ ] **Step 3: Implement `legacy_novel_spec()`** returning a validated specification plus source metadata (`source="legacy embedded prompt"`, source file, mapping version, and unmodified source text/provenance). Keep the mapping for this existing story only. Store the legacy original prompt as provenance; do not append it to every future prompt (no model prompts are created in this milestone).
- [ ] **Step 4: Implement an idempotent `seed-legacy-story` CLI command** that transactionally creates one `Existing Novel` story and its specification only when that legacy story is absent. A repeat invocation must not duplicate or overwrite user-edited content.
- [ ] **Step 5: Run tests** and verify repeated seeding keeps one record and does not overwrite a modified spec.
- [ ] **Step 6: Run the command against the new DB** and verify one story/specification is present and zero chapters/entities were imported.

## Task 4: Add story/specification API and transactional service

**Files:**
- Create: `ai_novel/services/stories.py`
- Create: `ai_novel/routes/stories.py`
- Modify: `ai_novel/main.py`
- Test: `ai_novel/tests/test_stories_api.py`

- [ ] **Step 1: Write API contract tests** for empty story list, story creation with partial specification, retrieving story/spec, updating specification, invalid word target returning 422 without modifying stored data, and unknown story returning 404.
- [ ] **Step 2: Run tests and verify failure** because the endpoints are absent.
- [ ] **Step 3: Implement service functions** for list/get/create/update using one transaction per mutation. Return stable IDs and schema-versioned spec. Update uses validated replacement/merge semantics explicitly; preserve custom instructions and optional unknown fields rather than silently dropping them.
- [ ] **Step 4: Implement `/stories` list/create, `/stories/{story_id}` get, and `/stories/{story_id}/specification` get/put** with response schemas and precise HTTP errors. Do not add model generation, authentication, or canon side effects in this milestone.
- [ ] **Step 5: Register the router and run API contract tests** through dependency overrides; confirm all pass.

## Task 5: Scope existing chapter reader endpoints and correct empty/not-found behavior

**Files:**
- Modify: `ai_novel/routes/chapters.py`
- Modify: `ai_novel/models/main.py` if test evidence requires relationship adjustment
- Test: `ai_novel/tests/test_chapters_api.py`

- [ ] **Step 1: Write tests** for empty chapter list, story-specific list, existing unscoped compatibility list, known chapter read, and missing chapter returning 404 (not an exception/empty one-element list).
- [ ] **Step 2: Run tests and confirm the missing-chapter behavior fails** against current route behavior.
- [ ] **Step 3: Implement `/stories/{story_id}/chapters`** filtering by `Chapter.story_id`; make current generic list empty-safe and preserve compatibility for existing records where `story_id IS NULL`. Return one chapter object from detail route and 404 when absent.
- [ ] **Step 4: Run chapter API tests** and ensure no global mutable auth state remains; do not introduce auth behavior not designed in the spec.

## Task 6: Build the incremental Ink & parchment workspace shell

**Files:**
- Modify: `ai_novel/frontend/index.html`
- Test: `ai_novel/tests/test_frontend_contract.py` (lightweight static/DOM contract only if a browser test stack is absent)

- [ ] **Step 1: Record current reader behaviors** (chapter list/search, selection, prev/next, font size, dark mode) and make a regression checklist before editing.
- [ ] **Step 2: Add workspace structure around the reader**: left Story/Chapter navigation, central existing chapter reading pane, right contextual Story Specification/State panel. Default state selects the available story; user can switch stories and open a create/edit specification form. Keep content chapter-focused and offer a collapse control for both side rails.
- [ ] **Step 3: Apply Ink & parchment styling** with warm paper reading surface, literary serif chapter text, dark ink navigation, quiet brass/oxblood accents, restrained UI chrome, readable line length and spacing, visible focus styles, and responsive collapsed side panels. Do not add generic dashboard cards or content-sanitization UI.
- [ ] **Step 4: Connect story and spec CRUD** to relative API paths (no hard-coded localhost URL), preserve user-entered free text and optional values, and display field-level validation errors. Remove the unused auto-fetch/mock chapter-generation method so opening the UI cannot trigger bulk model generation.
- [ ] **Step 5: Cover first-run, loading, no-stories, empty-chapters, read, save-success, validation-error, API-unavailable, and mobile states.** Preserve keyboard chapter navigation without hijacking input typing; use semantic buttons/labels and announce form errors accessibly.
- [ ] **Step 6: Verify UI behavior** at desktop and mobile viewport sizes using the existing local app/browser if runnable; otherwise run the static contract checks and report browser verification as blocked. Confirm the chapter text remains the primary visual element and all preexisting reader behaviors still work.

## Task 7: End-to-end foundation verification and security/diff review

**Files:**
- Modify: `ai_novel/tests/**` only for regressions found during verification.
- Review: all files in this plan plus `.env` locally (never print secret values).

- [ ] **Step 1: Run all unit/API tests** with exact command `python -m unittest discover -s ai_novel/tests -v` (or `python -m pytest ai_novel/tests -v` if pytest is installed and used by the suite). Expected: every targeted test passes.
- [ ] **Step 2: Run migration verification** against the new DB: `alembic -c ai_novel/alembic.ini upgrade head`, `alembic -c ai_novel/alembic.ini current`, and inspect `alembic history`. Expected: one current head and clean schema/model parity.
- [ ] **Step 3: Run FastAPI startup and smoke tests**: health/readiness, `GET /stories`, `GET /stories/{id}/chapters`, empty chapter list, `GET /novel/chapters/{missing}` -> 404, create/update spec. Expected: no connection failure is swallowed and no old database is contacted.
- [ ] **Step 4: Inspect new DB identity and data** using SQL queries for current database, role, table names, Story count, Chapter count, and imported legacy rows. Expected: DB name `ai_serial_fiction`; one idempotently seeded story/spec; zero legacy chapters/entities; migrated table set.
- [ ] **Step 5: Run a security review of the new API/config surface** focusing on exposed DB credentials, SQL/query scope, input validation, CORS exposure, and story cross-access; report evidence-based findings and fix any material defects in scope.
- [ ] **Step 6: Inspect `git diff --check`, `git status --short`, and the full intended diff.** Confirm only `ai_novel/` intended files changed; confirm no secrets, generated artifacts, or unrelated repository changes were added. Do not commit.

## Self-review against the design

- Database separation, no import from `infinite`, and least-privilege local access: Tasks 1, 2, and 7.
- Alembic-managed schema and fresh database migration: Task 2.
- Flexible, optional, validated story-owned NovelSpecification and provenance: Tasks 2–4.
- Legacy prompt discovery/preservation and story-only defaults: Task 3.
- Global instructions/specification/story-state boundary; full state deferred: Tasks 2–3, documented in schema/service boundaries.
- Workspace, Ink & parchment direction, existing reader preservation, responsive/empty/error states: Task 6.
- Empty-safe chapter list and deliberate 404: Task 5.
- Tests, security, no secrets, no unrelated edits, no commit: Task 7.
- MiniRouter and all model-driven generation remain deferred to the next milestone.
