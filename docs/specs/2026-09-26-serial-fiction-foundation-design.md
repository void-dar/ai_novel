# Serial Fiction Engine Foundation — Design

**Status:** Proposed for implementation after user review  
**Date:** 2026-09-26  
**Scope:** Foundation milestone only; model-powered generation is the next milestone.

## 1. Goal

Evolve the existing FastAPI/SQLModel novel application into the foundation of a persistent serial-fiction engine without replacing the app wholesale. The first milestone establishes a clean, isolated PostgreSQL database, migration-managed schema, story-scoped requirements, and a first story-workspace shell built around the existing chapter reader. It does not yet claim to implement a complete generation, canon, or intelligence system.

## 2. Existing application and prompt findings

The application is a small FastAPI backend using SQLModel, async SQLAlchemy, and PostgreSQL. Existing domain tables represent chapters, chunks, characters, factions, locations, power systems, abilities, and chapter appearances. The existing browser UI is one standalone Vue 3 HTML chapter reader. The current generation code is in `llm/mistra.py` and `services/expansion.py` and performs a largely one-shot prompt → completion → persistence flow.

The novel-specific prompt in `llm/mistra.py` currently expresses: dark cultivation fantasy; a cunning, evil/charismatic protagonist; dark power progression toward supremacy; many races and world expansion; morally grey/gritty atmosphere; first-person/MC-oriented perspective with occasional POV shifts; immersive descriptive prose; natural chapter progression and unique openings; English output; and a requested JSON shape containing chapter text and newly introduced entities. It also hardcodes a 15,000-word chapter target and repeats prohibitions on extra output extensively. The useful preferences are retained as defaults for the existing story, not made universal engine rules. Chapter length becomes configurable; strict response formatting belongs to generation schemas later, not to the story specification.

## 3. Approved implementation boundaries

### In this milestone

1. Configure this application to use a **new, empty local PostgreSQL database**, leaving the existing `infinite` database and its records untouched.
2. Add migration-managed schema evolution (Alembic) for the new story foundation. Existing tables remain available and are not destructively rewritten. New tables/columns are added through migrations; do not rely on `create_all` as the production schema migration mechanism.
3. Introduce a `Story` record and a flexible, validated `NovelSpecification` associated with a story. The specification supports optional user requirements such as title, premise, genre/subgenre, tone, atmosphere, themes, POV/tense, prose/dialogue/description preferences, pacing/target chapter length, maturity/content preferences, world/character/progression/plot/structure requirements, avoidances, reference-profile identifiers, and custom instructions. Do not require every optional field.
4. Preserve the old prompt's useful preferences in an initial specification record for the existing story, with source/provenance retained so the transformation is reviewable. Do not infer that all future stories share those preferences.
5. Introduce the smallest useful global-engine/story/state boundary: global rules are application-owned and distinct from the story specification; this milestone does not add full canon/state entities.
6. Evolve the current reader incrementally into a story workspace shell: story selection/list and create/edit specification path; left navigation; central existing chapter reader; and a contextual side panel placeholder. Apply the selected **Ink & parchment** direction: warm paper reading surface, literary chapter typography, dark ink navigation, restrained brass/oxblood accents. The chapter text remains visually primary.
7. Add targeted tests for specification validation, persistence/API behavior, and reader integration where practical.

### Explicitly deferred

MiniRouter gateway/model-role setup; chapter contracts; draft/validation/revision pipeline; authoritative canon and transactional acceptance; handoffs; evolving character state and knowledge boundaries; plot threads/mysteries/foreshadowing; EPUB ingestion and NarrativeDNA; cost dashboard; full intelligence navigation; long-running simulation; and broad performance work. These are planned in later milestones after this foundation.

## 4. Database and connection behavior

The application shall be configured to a new database distinct from `infinite`, with a clear application-specific name (proposed: `ai_serial_fiction`). The new database begins empty except for its migrated schema and the initial Story/NovelSpecification records needed to preserve the existing prompt. No old Chapter, Character, or other records are copied.

The PostgreSQL service is active, but a connection check found that the current OS role `kingcodex` has no corresponding PostgreSQL role. The implementation must use a least-privilege application role and a local credential/configuration path, without embedding passwords in source control or frontend code. The existing `.env` is ignored by git and contains credentials; preserve its unrelated values, replace only this application's database URL as explicitly requested, and do not disclose credential contents. If local role/database provisioning requires elevated access unavailable to the process, stop and report the exact blocker rather than changing the old database or weakening PostgreSQL security.

Use Alembic migrations for schema changes. Database startup should not swallow connection/migration failures and report the application as healthy. The new database target must be verified before any create/drop action; never drop or repurpose `infinite`.

## 5. Domain and API design

### Story and specification

`Story` is the ownership boundary for a novel and provides a stable ID, display title, timestamps, and lifecycle metadata. `NovelSpecification` is story-owned, validated structured data, allowing nullable/omitted fields and preserving custom instructions. For the first milestone, specification persistence can use a JSON column plus a schema version and source prompt/provenance; avoid adding a relational column for every optional preference until actual query requirements justify it.

Existing chapter endpoints and the reader should remain functional against a fresh empty database (showing an empty state) and existing chapter records in a database if explicitly configured later. APIs must scope new data by story. Do not silently infer or create canon from a specification.

### Global rules vs story requirements vs actual state

- **Global engine instructions:** application-owned invariants (for example, preserve user-authored canon and separate plans from accepted facts); not user story preferences.
- **NovelSpecification:** what this particular story should be like, including the recovered legacy preferences.
- **Story state:** what has actually happened. This milestone only establishes the story boundary; full state/canon modeling is deferred.

## 6. Frontend behavior and states

The existing Vue reader is retained and embedded/evolved, not replaced with a new frontend stack. Workspace shell includes story/chapter navigation, readable center content, and a contextual right rail. Responsive behavior should keep chapter text usable on narrow screens and allow navigation/context panels to collapse.

Cover first-use/no-stories, loading, empty-chapter, successful-reading, save/validation error, and unavailable API states. Creating or editing a specification should preserve optional/unknown fields rather than silently discarding user text. Do not expose secrets or hidden model reasoning (no model reasoning UI is in this milestone).

## 7. Failure handling and data safety

Migration or database connection failures must fail startup/readiness explicitly. Invalid specification data returns field-level validation errors and must not partially overwrite a prior saved specification. Story creation and initial specification persistence should be transactional. Existing reader endpoints should return a proper not-found response for missing chapters, and empty results should be represented as empty collections rather than fabricated chapters.

No generation is introduced in this phase, so there is no canon-update path yet. Do not add generic fiction sanitization or moderation behavior.

## 8. Testing and acceptance

The foundation is acceptable when:

- the configured database name is new and distinct from `infinite`, and it contains no imported old story records;
- the new app role can connect locally with credentials kept out of tracked source;
- Alembic can create the schema from an empty database and report the current revision;
- `Story` and optional `NovelSpecification` data validate, persist, reload, and round-trip custom legacy prompt preferences;
- useful prompt preferences are represented as story-level data and do not become universal defaults for unrelated stories;
- the workspace retains chapter reading/navigation behavior while providing story selection/specification entry points and a usable empty state;
- missing chapter requests return a deliberate 404 and chapter list reads remain safe on an empty DB;
- targeted unit/API tests pass, and the diff contains no unrelated files or secret values.

## 9. Next milestone

After foundation approval and verification, add a centralized MiniRouter/OpenAI-compatible client configured with model roles (writer Qwen 3.5 9B, brain gpt-oss-120b, analysis Qwen 3.5 9B; exact IDs verified against MiniRouter catalog before requests), then implement a draft-only generation pipeline. The existing prompt's structured response shape is adapted into typed output there. No model call is made during the foundation milestone.
