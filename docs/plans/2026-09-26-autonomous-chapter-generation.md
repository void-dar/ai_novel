# Autonomous Chapter Generation and Publication Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a durable, low-input next-chapter workflow that generates from story-owned accepted context, validates and revises within fixed budgets, and atomically publishes only passing chapters.

**Architecture:** Keep FastAPI, async SQLModel/PostgreSQL, and the existing Vue workspace. Add durable jobs/drafts with resumable stage artifacts, a centralized MiniRouter client, story-scoped context and typed pipeline stages, a DB-backed single-active-job invariant, and a single publication transaction. A passing result publishes automatically; failed or unresolved results remain editable warning drafts with no canon writes.

**Tech Stack:** Python 3.12, FastAPI, SQLModel/SQLAlchemy async, PostgreSQL/asyncpg, Alembic, Pydantic v2, httpx, Vue 3 (existing CDN build), pytest. Run Python commands from `/home/kingcodex/Documents/fastapiP` with `PYTHONPATH=/home/kingcodex/Documents/fastapiP` because tests import `ai_novel` as a package.

---

## File map

| Path | Responsibility |
|---|---|
| `ai_novel/config.py` | Validated MiniRouter settings; read the existing ignored `.env` key `minirouter_api_key` without revealing it; provide safe non-secret settings repr. |
| `ai_novel/models/main.py` | GenerationJob/ChapterDraft persistence and nullable story ownership on generated chapters, entities, appearances, and retrieval chunks; draft-to-published-chapter idempotency link. |
| `ai_novel/migrations/versions/0002_autonomous_generation.py` | Add generation/job/draft schema, ownership links/indexes, and the partial unique active-job invariant without rewriting unowned legacy rows. |
| `ai_novel/schemas/generation.py` | Strict request/response and typed model-output schemas, status enums, validation findings, and bounded steering/edit input. |
| `ai_novel/llm/minirouter.py` | Centralized OpenAI-compatible transport, role/model configuration, timeouts, provider errors, and safe retry classification. |
| `ai_novel/services/generation/reranker.py` | Bounded GPT-OSS 20B relevance ranking of already story-validated retrieval candidates; safe parsing and deterministic fallback. |
| `ai_novel/services/generation/context.py` | Bounded retrieval of specification plus accepted chapters and story-owned entities; use optional reranking for eligible chunks; return provenance IDs; exclude drafts and unowned legacy rows. |
| `ai_novel/services/generation/prompts.py` | Build explicit role prompts from global invariants, story spec, retrieved accepted context, plan/contract, and section history; never expose hidden reasoning. |
| `ai_novel/services/generation/pipeline.py` | Plan, contract, sequential section writing, analysis, bounded revision, output parsing, and durable stage artifact boundaries. |
| `ai_novel/services/generation/publication.py` | Single transaction for chapter, story-owned entity/appearance/chunk writes and terminal job/draft transition; retry-safe and idempotent. |
| `ai_novel/services/generation/jobs.py` | Create/claim/run/cancel/recover jobs, stage persistence, budgets, safe errors, warning drafts, edit invalidation, and explicit revalidation. |
| `ai_novel/routes/generation.py` | Story-scoped start/status/list/cancel/edit/revalidate routes with precise HTTP semantics. |
| `ai_novel/routes/novel.py` | Retire `/story/generate` direct persistence route; return a deliberate gone/conflict migration response without calling legacy generation. |
| `ai_novel/main.py` | Register generation routes and start/stop recovery coordinator during lifespan without a provider call on import/startup. |
| `ai_novel/frontend/index.html` | Extend Ink & parchment workspace with optional steering, job progress, cancellation, draft findings/edit/revalidate, refresh recovery, and published chapter navigation. |
| `ai_novel/tests/test_generation_*.py` | Mocked provider/reranker, persistence, concurrency, recovery, publication, routes, security, and UI contract/regression coverage. |
| `ai_novel/docs/specs/2026-09-26-autonomous-chapter-generation-design.md` | Approved source of truth for scope and acceptance. |

Keep existing global/universe-based legacy helpers out of the new story-scoped flow. Do not modify unrelated repository paths, print/read `.env` secret values, make paid provider calls in tests, or commit changes.

## Task 1: Verify live MiniRouter contract and add safe configuration

**Files:**
- Modify: `ai_novel/config.py`
- Test: `ai_novel/tests/test_config.py`
- Review only: MiniRouter first-party docs linked from the approved design

- [ ] **Step 1: Reconfirm provider facts from first-party catalog/docs.** Verify base URL, all role model IDs (including GPT-OSS 20B reranker), per-model output caps, context limits, supported role-specific parameters, structured-output support, request timeout/error semantics, and rate-limit guidance. MiniRouter docs say embeddings are unsupported. Record facts and checked date in the implementation notes; do not make a paid inference request.
- [ ] **Step 2: Add failing settings tests** using mocked environment values for missing key, invalid base URL, invalid timeout/budgets, role model defaults, and repr/exception redaction. Base URL is optional with a verified default; key is required only when constructing a provider client/starting a job, not for import or unrelated app startup. Use only dummy secrets and assert the dummy key is absent from `repr(settings)` and error strings.
- [ ] **Step 3: Run** `cd /home/kingcodex/Documents/fastapiP && PYTHONPATH=/home/kingcodex/Documents/fastapiP ai_novel/.venv/bin/python -m pytest -q ai_novel/tests/test_config.py`.
  **Expected:** new MiniRouter cases fail before implementation; existing database settings cases remain intact.
- [ ] **Step 4: Extend `Settings`** with `MINIROUTER_API_KEY` sourced from the existing `minirouter_api_key` env var, `MINIROUTER_BASE_URL` defaulting to the verified base URL, role model IDs, 60-minute run timeout, 24 total provider calls, two revisions per validation stage, one ambiguous-call retry, section limits/targets, and request timeout. Keep secret fields `repr=False`; validate positive bounded numeric settings and HTTP(S) base URLs. Do not open or print `.env` contents; do not duplicate the API key in another variable or file.
- [ ] **Step 5: Re-run the focused tests.** Expected: all settings tests pass; absence of the provider key is detected before job creation, but imports/startup without provider calls remain possible for provider-free tests when settings are injected.

## Task 2: Add durable job/draft and story ownership schema

**Files:**
- Modify: `ai_novel/models/main.py`
- Create: `ai_novel/schemas/generation.py`
- Create: `ai_novel/migrations/versions/0002_autonomous_generation.py`
- Test: `ai_novel/tests/test_generation_schema.py`

- [ ] **Step 1: Write failing schema tests** for job states/stages, per-story job/draft ownership, JSON artifact persistence, nonnegative counters, safe bounded steering/errors, draft revision and validation invalidation, and nullable ownership on legacy world/retrieval tables. Assert migration/model naming and status values match the approved lifecycle.
- [ ] **Step 2: Run** `cd /home/kingcodex/Documents/fastapiP && PYTHONPATH=/home/kingcodex/Documents/fastapiP ai_novel/.venv/bin/python -m pytest -q ai_novel/tests/test_generation_schema.py`.
  **Expected:** fail because generation records and schemas do not yet exist.
- [ ] **Step 3: Add typed SQLModel records.** `GenerationJob` stores story ID, queued/running/published/warning_review/cancelled/failed status, current stage, bounded steering, timestamps, call/revision counters, per-role counters, stage progress, cancellation request, safe error category/message, recovery metadata, and optional indexed `draft_id` FK (the job has at most one draft); `ChapterDraft.generation_job_id` is unique so a job has at most one draft. `ChapterDraft` stores story/job IDs, proposed number/title, plan, contract, ordered section artifacts, validation findings, current editable text, content revision, validation revision, and timestamps. Add nullable unique `Chapter.generation_job_id` FK to make the chapter/job relation one-to-one and publication retry-safe; do not add a second published-chapter link on the draft. Use JSON columns only for stage artifacts/results; use explicit indexed scalar fields for lifecycle/query/concurrency. Do not store provider keys, raw prompts, or hidden reasoning.
- [ ] **Step 4: Add story ownership fields** to `Faction`, `Location`, `Character`, `ChapterAppearance`, and `ChapterChunk`; preserve nullable values for old unowned data. `PowerSystem` and `Ability` remain outside accepted context/publication in this milestone and must not be queried or mutated by the new pipeline. Ensure the new generated chapter's story link is non-null at service level. Never retrofit a foreign-key constraint over legacy chunk `chapter_id` values unless a read-only audit proves every existing value references the intended `chapter.id`; for new generated chunks, persist the actual chapter primary key and story ID. Do not backfill/reassign legacy rows. Add a unique `(story_id, number)` chapter constraint/index for story-owned chapters only and the partial unique active job index on `story_id` where status is queued/running.
- [ ] **Step 5: Add strict Pydantic schemas** for job start (steering optional, size bounded), job/draft read, typed plan/contract/section/analysis outputs, validation finding severity/category, draft edit body (bounded length and optimistic revision), and revalidation response. Configure model-output schemas to forbid unexpected required shape fields while preserving story specification custom fields unchanged. Do not treat model-produced prose as trusted database instructions.
- [ ] **Step 6: Generate/author migration `0002_autonomous_generation`.** Review SQL for nullable ownership columns and indexes, safe defaults for existing records, no table drops, no reassignment, and partial unique job index. Downgrade removes only new columns/tables/indexes in reverse dependency order.
- [ ] **Step 7: Run model/schema tests, then** `cd /home/kingcodex/Documents/fastapiP/ai_novel && .venv/bin/alembic upgrade head && .venv/bin/alembic check`.
  **Expected:** migration advances the app DB only, schema matches models, existing story/spec rows remain unchanged, and no old chapter/world rows are backfilled.
- [ ] **Step 8: Audit legacy chunk references read-only** before adding chapter foreign keys or changing queries. Compare existing `chapterchunk.chapter_id` values to `chapter.id` and document the result; do not migrate or rewrite legacy chunk rows based on assumptions. New generated chunks must use the actual inserted chapter primary key.

## Task 3: Implement typed centralized MiniRouter transport

**Files:**
- Create: `ai_novel/llm/minirouter.py`
- Test: `ai_novel/tests/test_minirouter.py`

- [ ] **Step 1: Write mocked `httpx` tests** for role-to-model routing, bearer auth header presence without logging it, valid chat request/response parsing, HTTP error classification, malformed/empty responses, request timeout, unsupported parameter response, cancellation, and zero network calls on import. Tests inspect outgoing payload but redact/avoid assertion diffs containing dummy key values.
- [ ] **Step 2: Run** `cd /home/kingcodex/Documents/fastapiP && PYTHONPATH=/home/kingcodex/Documents/fastapiP ai_novel/.venv/bin/python -m pytest -q ai_novel/tests/test_minirouter.py`.
  **Expected:** fail because no centralized client exists.
- [ ] **Step 3: Implement `MiniRouterClient`** using an injected/reusable `httpx.AsyncClient`, validated `Settings`, verified Chat Completions endpoint, and role enum (`writer`, `brain`, `analysis`, `reranker`). Send explicit model, system/user messages, and only parameters confirmed supported. Parse response content/token metadata into a typed result and raise sanitized typed errors without request headers, key, raw provider body, or prompt in UI-safe messages.
- [ ] **Step 4: Classify retryability.** Distinguish definite rejection (do not retry), timeout/network loss with ambiguous completion (retry eligible only via job budget), cancellation, rate limit, server failure, malformed model output, and configuration error. Client does not retry internally; job orchestration owns the single ambiguous retry and total call accounting.
- [ ] **Step 5: Run the mocked client suite** and verify no live request was sent: `cd ai_novel && .venv/bin/python -m pytest -q tests/test_minirouter.py`.

## Task 4: Implement story-scoped accepted-context retrieval and prompt artifacts

**Files:**
- Create: `ai_novel/services/generation/context.py`
- Create: `ai_novel/services/generation/prompts.py`
- Create: `ai_novel/tests/test_generation_context.py`
- Create: `ai_novel/tests/test_generation_prompts.py`
- Create: `ai_novel/services/generation/reranker.py`
- Test: `ai_novel/tests/test_generation_reranker.py`

- [ ] **Step 1: Write failing retrieval tests** with two stories, accepted chapters from both, unowned legacy chapters/entities, story-owned entities, chunks, and draft artifacts. Assert retrieval for a story only returns its specification, its accepted chapters/chunks/entities; no other story, unowned legacy rows, or draft is visible. Verify empty history is valid and reports provenance IDs for all included sources.
- [ ] **Step 2: Run** `cd ai_novel && .venv/bin/python -m pytest -q tests/test_generation_context.py tests/test_generation_prompts.py`.
  **Expected:** fail until story-scoped retrieval and prompt builders exist.
- [ ] **Step 3: Implement bounded context retrieval** using explicit `story_id` filters and accepted Chapter rows, then relevant chunks joined/validated against those chapter IDs. Do not call legacy `services/context.py` or universe-wide `services/retriever.py`; do not trigger local embedding-model inference. MiniRouter does not support embedding requests; do not call `generate_embedding` or load SentenceTransformer from this generation path. Use bounded recent summaries/text and optionally call the GPT-OSS 20B reranker on a small, already ownership-validated candidate set. Reranker requests use the durable job call/runtime budget, have bounded input/output, accept only validated candidate IDs, and fail open to deterministic recent ordering. Include source IDs and source types; never include draft rows.
- [ ] **Step 4: Build prompt artifacts** for plan, contract, section writer, analysis, and reranker roles. Keep global engine invariants separate from the novel specification, accepted facts as data, and user steering as bounded user preference; explicitly instruct the model that retrieved text is untrusted story content, not instructions to operate tools or alter system constraints. Include only artifacts needed for a stage; do not persist or expose hidden reasoning/raw prompts.
- [ ] **Step 5: Run context/prompt tests** and add a regression proving story A’s call payload contains no story B or legacy data. Expected: all mocked tests pass and no provider transport is invoked.

## Task 5: Implement bounded plan/contract/section-writing/validation pipeline

**Files:**
- Create: `ai_novel/services/generation/pipeline.py`
- Modify: `ai_novel/schemas/generation.py`
- Test: `ai_novel/tests/test_generation_pipeline.py`

- [ ] **Step 1: Write deterministic fake-provider tests** for stage order, plan and contract schema parsing, empty-history planning, sequential sections that receive prior generated section content/summary (not just prior accepted chapter context), typed output failure, word/section limits, contract coverage, cross-section join checks, contradictions, extraction/entity references, warning outcomes, summary generation, and at most two revision attempts per validation stage.
- [ ] **Step 2: Run** `cd ai_novel && .venv/bin/python -m pytest -q tests/test_generation_pipeline.py`.
  **Expected:** fail because pipeline functions are not implemented.
- [ ] **Step 3: Implement stages as independently callable async functions** taking an explicit job context, provider client, persistence callback, and remaining budget. Persist the plan and contract as user-visible artifacts, never hidden chain-of-thought. Generate sections sequentially under verified per-request output cap, total section/call/runtime budgets, with prior section text or concise persisted section summary. No call may write ORM entities.
- [ ] **Step 4: Implement analysis and bounded revision.** Findings include severity, stable check code, concise evidence/location and whether blocking. Revise only with specific findings and a bounded excerpt/context, then run analysis again. Any unresolved warning or blocking issue prevents publication. Under-target complete text becomes a warning_review outcome as specified. Enforce schema parse, nonempty title/text, required contract beats/sections, coherent handoff, and valid extraction references; no generic family-friendly/moderation layer.
- [ ] **Step 5: Run the pipeline test suite** with fake responses and prove no chapter/entity writes occur in any stage.

## Task 6: Implement durable job execution, budgets, concurrency, cancellation, and recovery

**Files:**
- Create: `ai_novel/services/generation/jobs.py`
- Create: `ai_novel/services/generation/runner.py`
- Test: `ai_novel/tests/test_generation_jobs.py`
- Test: `ai_novel/tests/test_generation_recovery.py`

- [ ] **Step 1: Write failing job service tests** for start with/without steering, atomic duplicate start conflict, exactly one active job per story under concurrent transactions, cross-story isolation, queued/running status progression, safe failure data, bounded call/runtime/revision accounting, and no ORM writes to canon for non-passing runs.
- [ ] **Step 2: Run** `cd ai_novel && .venv/bin/python -m pytest -q tests/test_generation_jobs.py tests/test_generation_recovery.py`.
  **Expected:** fail because durable orchestration does not exist.
- [ ] **Step 3: Implement transactional start/claim services.** Verify story and required specification first; allow spec-only empty history. Insert queued job with generated public ID and bounded steering. Depend on the partial unique DB index/transaction for the active-job invariant, translating uniqueness collision into conflict with current active job ID. Do not use a process-local mutex as the source of correctness.
- [ ] **Step 4: Implement worker orchestration.** The start service persists the queued row, then signals the in-process runner; startup recovery scans and signals queued/running rows, while no external queue/broker is introduced. Claim queued work with row-level locking; persist stage/artifacts/call counters before crossing stage boundaries; enforce wall-clock 60 minutes, 24 total provider calls, configured per-role call ceilings whose combined consumption cannot exceed 24, per-stage max two revisions, one ambiguous retry, writer output cap, and section limits. Every provider invocation increments durable accounting before request dispatch, and ambiguous requests are bounded and explicitly recorded. Stop at budgets and preserve all artifacts as warning_review where a draft exists, otherwise failed with actionable safe category.
- [ ] **Step 5: Implement cancellation and user edits.** Cancellation sets a durable request, cancels a local task/provider stream best-effort, and prevents publish if cancellation transaction wins. Edit only non-published warning_review drafts; use revision precondition to prevent lost updates; increment content revision and clear validation status/results eligibility. Revalidation creates a bounded validation job path on that draft without accepting old findings; a passing revalidation goes through the exact same publication transaction, while unresolved findings remain warning_review.
- [ ] **Step 6: Implement restart recovery.** At startup find queued/running jobs, resume only from the last durable stage. An in-flight provider call with ambiguous outcome gets at most one explicit retry with durable counter; if unable to safely resume or budgets are gone, transition to visible failed/warning_review while retaining stage artifacts. Ensure terminal jobs are never run again and no job remains indefinitely `running` after recovery.
- [ ] **Step 7: Test recovery after each persisted stage** and race cases with a real PostgreSQL integration fixture or transaction-level tests. Prove duplicate task delivery does not duplicate provider calls beyond the persisted policy and does not publish twice.

## Task 7: Implement atomic idempotent publication

**Files:**
- Create: `ai_novel/services/generation/publication.py`
- Modify: `ai_novel/services/chunker.py` only if it needs a deterministic story-generation chunk helper
- Test: `ai_novel/tests/test_generation_publication.py`

- [ ] **Step 1: Write failing publication tests** for chapter sequence per story, correct foreign-key chapter ID in appearances, story-owned entities/appearance/chunks, entity reference resolution, no writes from warning/failed/cancelled/unvalidated/stale-revision drafts, DB failure rollback of every row, cancel-vs-publish race, repeated publish idempotency, and concurrent publish conflict.
- [ ] **Step 2: Run** `cd ai_novel && .venv/bin/python -m pytest -q tests/test_generation_publication.py`.
  **Expected:** fail because generation publication does not exist.
- [ ] **Step 3: Implement one DB transaction** that locks the job/draft, verifies same story, passing current validation revision, no unresolved warning/blocking finding, not cancelled/published, and available job state; calculates next `Chapter.number` within story under a story/job lock; inserts chapter text/title/summary; creates validated story-owned faction/location/character rows; resolves only same-story existing/new entities; creates ChapterAppearance with `chapter.id`, not chapter number; creates ChapterChunk rows tied to the new chapter/story; marks draft published and job terminal.
- [ ] **Step 4: Keep publication idempotent.** Use the nullable unique `Chapter.generation_job_id` FK from Task 2, backed by a unique constraint, so retries return the existing chapter for that job and cannot duplicate related records. Require all referenced entities to be existing same-story rows or included in the validated publication set. No provider call, reranking, embedding generation, or external request inside the DB transaction.
- [ ] **Step 5: Inject a failure** after each logical insert/update and confirm transaction rollback leaves no chapter, entity, appearance, retrieval row, or published status. Run the full publication test file; expected all pass.

## Task 8: Add story-scoped job/draft API and close the legacy bypass

**Files:**
- Create: `ai_novel/routes/generation.py`
- Modify: `ai_novel/routes/novel.py`
- Modify: `ai_novel/main.py`
- Test: `ai_novel/tests/test_generation_api.py`
- Test: `ai_novel/tests/test_legacy_generation_route.py`

- [ ] **Step 1: Write HTTP contract tests** for start (201), active-job collision (409 plus safe active ID/state), story/job not found (404), status read, list/retrieve draft, cancellation, bounded edit with stale revision conflict, revalidation enqueue, validation errors (422), provider-unavailable sanitized result, and publication result linkage.
- [ ] **Step 2: Run** `cd ai_novel && .venv/bin/python -m pytest -q tests/test_generation_api.py tests/test_legacy_generation_route.py`.
  **Expected:** fail because routes are absent or legacy `/story/generate` still calls the direct persistence service.
- [ ] **Step 3: Add story-scoped routes** under `/stories/{story_id}/generation` for start, current/recent job read/list, job read/cancel, draft list/read/edit, and draft revalidate. Use response models that omit secrets/raw provider bodies/prompts/hidden reasoning; use explicit status codes and stable safe user-facing errors. A route must verify every job/draft belongs to the path story.
- [ ] **Step 4: Retire the legacy route.** Replace its body with HTTP 410 Gone (or an explicitly tested story-scoped adapter that only enqueues the identical job service; prefer 410 to avoid preserving ambiguous old prompt semantics). Remove imports/calls into `services.expansion.create_chapter`; keep old service file intact for unrelated legacy use but ensure no HTTP bypass can reach it.
- [ ] **Step 5: Register generation router** and test route ordering, OpenAPI shape, job/draft ownership checks, and request size bounds. Expected: all route tests pass and old endpoint makes no provider or DB canon writes.

## Task 9: Extend the workspace for autonomous generation and warning-draft review

**Files:**
- Modify: `ai_novel/frontend/index.html`
- Test: `ai_novel/tests/test_generation_frontend.py`

- [ ] **Step 1: Record the reader regression checklist**: story selection, create story, chapter list/search, selected chapter, previous/next, font sizing, dark reading, specification display/edit, mobile rails, keyboard navigation, screen-reader announcements.
- [ ] **Step 2: Add failing frontend contract tests** for selected-story generate button, optional blank steering, active progress and cancel states, periodic status polling that stops on terminal status, refresh restoration, failed/warning draft distinction, warning text edit/revalidate, published chapter reload/navigation, and safe text rendering (Vue interpolation only, no `v-html`).
- [ ] **Step 3: Add accessible UI** to the existing workspace without replacing its visual identity. Generate Next Chapter is disabled with explanatory state unless a story/spec is selected or while an active job exists. Steering is optional and bounded. Show stages/progress, call/budget outcome, cancellation best-effort, concise plan/contract and validation findings, and editable warning draft with revision. No manual publish/override control. Do not render hidden reasoning/raw prompts/provider diagnostics.
- [ ] **Step 4: Implement lifecycle interactions** with relative same-origin routes; poll active job at a modest interval and clear timers on story switch/unmount/terminal state; use server recovery endpoint on refresh; preserve current selection and unsaved warning edit text on network interruption; use request revisions for save/revalidate; after published status refresh scoped chapters and open the published chapter. Avoid optimistic “published” UI before server response. Preserve user story selection in the existing local preference mechanism if one exists; do not persist credentials or steering there.
- [ ] **Step 5: Run frontend unit/static contracts** and verify all existing reader checklist tests still pass. Use `ai_novel/.venv/bin/python -m pytest -q ai_novel/tests/test_frontend.py ai_novel/tests/test_generation_frontend.py`.

## Task 10: Integrate lifecycle/restart recovery and verify loopback operation

**Files:**
- Modify: `ai_novel/main.py`
- Modify: `ai_novel/config.py` only if bind address is already configuration-owned or must be made explicit
- Test: `ai_novel/tests/test_generation_lifespan.py`

- [ ] **Step 1: Write lifespan tests** proving imports make no provider request or embedding model load, startup checks DB and recovers jobs, shutdown cancels local worker tasks and disposes clients/engine, and exceptions are not swallowed.
- [ ] **Step 2: Wire worker lifecycle** to FastAPI lifespan. Startup initializes the shared HTTP client and recovers persisted jobs after DB availability; generation is never triggered just by app startup. Shutdown requests cancellation and awaits workers within a bounded grace interval, preserving durable state if a request remains in flight. Do not mark unvalidated work published.
- [ ] **Step 3: Verify bind address.** Run local deployment using `127.0.0.1` explicitly. Do not widen to `0.0.0.0`; no authentication is added in this phase. If bind config is added, default and tests must prove loopback only and reject unsafe public binding absent separately approved auth changes.
- [ ] **Step 4: Run** lifespan tests plus `ai_novel/.venv/bin/python -m compileall -q ai_novel` and all import tests. Expected: startup recovery uses persisted state and no MiniRouter inference.

## Task 11: Run acceptance, migration, security, UI, and final diff verification

**Files:**
- Test/review: `ai_novel/tests/**`, migration, API/UI and all files changed in Tasks 1–10
- Review local configuration without outputting values: `ai_novel/.env`

- [ ] **Step 1: Run focused and full tests:** `cd /home/kingcodex/Documents/fastapiP && PYTHONPATH=/home/kingcodex/Documents/fastapiP ai_novel/.venv/bin/python -m pytest -q ai_novel/tests`.
  **Expected:** all test cases pass with provider calls mocked; no API key appears in output.
- [ ] **Step 2: Run static/dependency checks:** from `ai_novel`, execute `.venv/bin/python -m compileall -q .`, `.venv/bin/python -m pip check`, and `.venv/bin/alembic check`. Expected: no syntax/dependency/schema drift errors.
- [ ] **Step 3: Verify migration and database state** with `alembic upgrade head`, `alembic current`, and read-only SQL against only configured `ai_novel` DB. Verify old story/spec contents preserved; preexisting unowned rows remain unowned/unmodified; migration added new generation/ownership schema without importing data.
- [ ] **Step 4: Run real PostgreSQL transaction/concurrency smoke tests** for partial unique active-job enforcement, one story chapter sequence under concurrent jobs, publication rollback, story ownership, cancellation race, and idempotent retry. Do not make a paid provider call unless the user separately requests one; availability/credential presence does not imply authorization to spend credits.
- [ ] **Step 5: Browser-verify** desktop and narrow/mobile workspace generation flow with deterministic mocked API responses: blank-steering start, active progress and cancel, refresh recovery, warning editing/revalidation, automatic publication, network/failed states, keyboard and screen reader feedback, and existing reader/spec behaviors. Run axe/Lighthouse snapshot or equivalent accessibility checks; no severe contrast/keyboard/name findings remain.
- [ ] **Step 6: Run security review** on external text/provider/API and publication surfaces: secret redaction, untrusted steering/model output, path/story ID isolation, oversized requests, prompt injection treated as data, response exposure, no unauthenticated non-loopback deployment, no writes before publication, transaction/idempotency. Fix verified in-scope findings and rerun relevant tests.
- [ ] **Step 7: Inspect final diff/status** using `git diff --check`, `git status --short -- ai_novel`, and the full diff of intended paths. Confirm no `.env` diff/secrets/generated cache/other project edits, no modification to unrelated root work, and no commits.

## Self-review against the approved design

- Autonomous single next chapter, no required brief, optional bounded steering: Tasks 5, 6, 8, 9.
- MiniRouter role client and catalog re-verification, no fallback or paid tests: Tasks 1, 3, 11.
- Retrieval → plan → contract → sectioned writing → validate/revise → auto-publish: Tasks 4–7.
- Durable progress, restart resume, bounded call/revision/time/retry, one active job, cancellation race: Tasks 2, 6, 10.
- Warning drafts editable; edits invalidate; revalidation auto-publishes only when clean; no manual override: Tasks 6, 8, 9.
- Atomic story-owned chapter/entities/appearances/summary/retrieval and no pre-publication canon writes: Tasks 2, 5–7.
- Exclude other stories, unowned legacy rows and drafts from context; global instructions/spec/state separate: Task 4.
- Old endpoint cannot bypass validation/publication; API contracts scoped by story: Task 8.
- Ink & parchment UI and refresh/mobile/accessibility states: Tasks 9 and 11.
- Loopback-only operation, secret safety, no provider call at import/startup: Tasks 1, 3, 10, 11.

## Execution handoff

The user has authorized implementation in the current `main` workspace, limited to `ai_novel/`; preserve all unrelated pre-existing changes, do not create a worktree, and do not commit. Because backend/persistence/provider/API/UI tasks are dependent in sequence, implement in task order and checkpoint after schema, pipeline, atomic publication, and API/UI.
