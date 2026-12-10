# Autonomous Chapter Generation and Publication — Design

**Status:** Approved for implementation
**Date:** 2026-09-26
**Milestone:** Next phase after Serial Fiction Engine Foundation

## 1. Goal

Add a genuinely low-input, autonomous next-chapter workflow to the existing serial-fiction workspace. A user selects a story and starts one run; the engine derives the next chapter from that story's specification and accepted history, plans and writes it, validates/revises it within configured limits, and automatically publishes it when the configured acceptance checks pass. The system—not a required chapter brief—decides what happens next. Optional steering can nudge a run without replacing the story specification or accepted continuity.

The work must preserve the principle: **the model does not remember the novel; the system remembers the novel.** User-authored canon remains authoritative; a draft is never canon; automatic publication is a deliberate, auditable transition that happens only after checks pass.

## 2. Current context

The foundation milestone is running on a dedicated local PostgreSQL database, with Story, NovelSpecification, Alembic, story-scoped reader APIs, and the Ink & parchment Vue workspace. The original `POST /story/generate` path in `routes/novel.py` calls `services/expansion.py` and writes directly to global chapter/world tables; it has no story-scoped planning/validation/acceptance boundary and must not remain a bypass to the new pipeline.

The existing prompt's useful preferences are stored for the Existing Novel story. They are not global defaults. Existing Character, Faction, Location, ChapterAppearance, and ChapterChunk tables predate per-story ownership; current queries in `services/context.py` and `services/retriever.py` are global/universe-scoped and must not be reused as-is for this story-scoped pipeline.

## 3. Scope

### In this milestone

1. Centralized MiniRouter OpenAI-compatible client with environment-backed credentials, base URL, and distinct logical `writer`, `brain`, `analysis`, and `reranker` roles.
2. Catalog-verified model IDs: `alibaba/qwen3.5-9b` for writer and analysis; `openai/gpt-oss-120b` for planning/brain; `openai/gpt-oss-20b` for bounded retrieval reranking. The same Qwen catalog model is used for both writer and analysis roles. Reconfirm IDs and supported request parameters before making provider requests.
3. One autonomous next-chapter job per user trigger, with optional steering but no required per-chapter prompt.
4. Durable job and draft persistence, bounded stage progress, resumable execution, best-effort cancellation, and one active job per story.
5. Story-scoped context retrieval from that story's accepted chapters and accepted story-owned entities only. Drafts and unowned legacy world rows are excluded. A bounded GPT-OSS 20B chat reranker may order eligible stored chunks; deterministic recent-context ordering is the fallback. MiniRouter embeddings are not supported, so no local embedding model is part of the new generation path.
6. Pipeline: retrieval → plan → chapter contract → sectioned writing → contract/continuity validation → bounded revision → automatic acceptance/publication if checks pass.
7. Because the selected writer model has a per-request output cap below the existing story's 15,000-word target, the chapter is composed from sequential contracted sections. Enforced call/runtime caps can stop early; incomplete length then remains an explicit warning.
8. Atomic publication of a passing chapter plus existing entity, appearance, summary, and retrieval records, all owned/scoped by the same story.
9. Editable warning drafts and explicit revalidation; a successful revalidation automatically publishes. No manual override for failed checks.
10. Workspace Generate Next Chapter action, optional steering, polling progress, draft/review/published states, warnings, cancellation, and recovery after refresh.
11. Retire the old direct-to-chapter generation endpoint or replace it with a story-scoped adapter into the job pipeline. No direct write path bypasses checks/publication.
12. Loopback-only service boundary for this local single-user milestone; no new authentication system is added here.

### Deferred

- Continuous multi-chapter unattended series or scheduled generation. One trigger runs one next chapter.
- Rich explicit immutable event/fact, plot-thread, mystery, handoff, character-knowledge, and evolving-state graphs. Existing structured entities and accepted chapter summaries remain the minimal memory update for this phase.
- External queue/broker and multi-worker deployment. Jobs run in-process against persisted state.
- Provider fallback or automatic model switching.
- Manual publication override for a draft that still has blocking checks/warnings.
- Cost dashboard and live provider billing integration.
- EPUB ingestion and reference-profile retrieval.

## 4. User interaction and autonomy

The primary action is **Generate next chapter**. The engine decides the next chapter's events and shape using the NovelSpecification, accepted story history, and continuity retrieval. Optional steering is available for emphasis or avoidance, but blank steering is the normal supported path. Steering is run-local and cannot silently rewrite saved story requirements or accepted facts.

One trigger creates one run and one next-chapter candidate. A run may create multiple internal sections/LLM calls, but it does not begin another chapter after publication. User interaction is limited to starting a run, optionally steering it, optionally cancelling it, and inspecting/editing/revalidating an exceptional warning draft.

## 5. Pipeline and model roles

1. **Retrieve:** gather story specification plus bounded, story-scoped accepted chapter summaries/text chunks and accepted structured entities. A GPT-OSS 20B Chat Completions reranker receives only a bounded set of ownership-validated chunk candidates and returns candidate IDs in relevance order; the server validates the IDs and applies its own text budget. Retrieval calls use the job's durable call/runtime budget. If reranking is unavailable, fails, returns invalid IDs, or there are no candidates, use deterministic recent accepted context. Record source IDs for included context. If there is no accepted history, begin from the specification without inventing prior events.
2. **Plan (brain):** derive an internally coherent next-chapter plan and intended developments from requirements and accepted context. Persist the user-facing plan artifact, not hidden chain-of-thought.
3. **Contract (brain):** convert plan into explicit chapter goals, required beats, continuity constraints, section outline, character/world changes to validate, and a target length/section plan. Persist as a user-inspectable contract, not as canon.
4. **Write (writer):** generate sequential sections constrained by the plan and contract. Pass prior section endings/summaries as context to maintain local continuity. Each output is treated as untrusted model data and parsed/validated into a typed result; the model may propose entities but may not directly write database records.
5. **Validate (analysis):** check section completeness, contract coverage, contradictions against accepted context, continuity of section joins, and extraction structure. Return concise findings/check results; do not expose hidden reasoning.
6. **Revise:** correct blocking issues within the configured per-stage revision/call budget. Revalidate after revisions.
7. **Accept/publish:** if all blocking checks pass and no unresolved warning remains, atomically write Chapter and its story-owned facts/retrieval records and close the job as published.
8. **Warning outcome:** if a blocking issue remains, generation stops, or a configured budget expires, persist an editable warning draft and all artifacts. It does not update chapters or canon. User may edit and request bounded revalidation; clean revalidation triggers the same automatic atomic publication.

No prompt tells the model to “continue” without retrieved state. Every stage receives explicit requirements/context. Optional model structured-output support may be used where the current model endpoint supports it; server-side schema validation remains authoritative.

## 6. Provider client and configuration

Use MiniRouter's OpenAI-compatible Chat Completions endpoint via a centralized client. Current catalog/documentation reviewed for design lists base URL `https://api.minirouter.sh/v1`, bearer authentication, and model IDs listed above. GPT-OSS 20B is used only for bounded reranking, not vector embeddings: MiniRouter documents that embedding requests are unsupported. Catalog values, endpoint compatibility, and parameters must be checked again before implementation/live invocation because provider catalogs can change.

Store API key, base URL, role model IDs, request timeout, per-role call/revision caps, whole-job runtime cap, per-section output cap, section target, and cancellation/recovery policy in ignored local environment configuration. Never include secret values in source, logs, API responses, browser assets, or test output. No automatic fallback is used; provider/model errors are explicit and recoverable through a new/retried bounded job.

Initial operational defaults selected for the first implementation:

- Whole-job wall-clock budget: 60 minutes.
- Total provider request cap: 24 calls across all roles.
- At most two revision attempts per validation stage (within total call budget).
- One retry maximum for an ambiguous in-flight provider call after restart/network loss.
- One active job per story.
- Writer output cap per request must not exceed the live catalog's model limit; use sequential sections to target the specification's chapter length.
- The chapter target is an aim, not a completion guarantee. If a run hits time/call/section limits below target, save a warning draft and do not claim target completion.

The final numeric output cap and section word allocation are implementation configuration choices constrained by the verified live model catalog, section context, and total runtime budget; they must be documented and tested, not silently inferred at runtime.

## 7. Durable data model and lifecycle

Add migration-managed models (names may follow repository conventions):

- **GenerationJob:** story ID, status, current stage, optional steering, creation/update/start/finish timestamps, attempt/call counters, stage progress, cancellation request, error category/message safe for UI, restart/recovery metadata, and final draft link.
- **ChapterDraft:** story/job IDs, proposed chapter number/title, plan, chapter contract, section artifacts or assembled text, validation results/warnings, current editable text, revision number, and draft lifecycle timestamps.
- **Story ownership:** nullable `story_id` for new Character, Faction, Location, and any other entity/appearance/retrieval record required for accepted story context. Existing rows are not reassigned or deleted; unowned legacy records are not imported into story context.
- **Accepted chapter memory/retrieval:** each new chapter is linked to its story. Chunk/retrieval records must be associated with story/chapter ownership and are only queried through that story's accepted chapters.

Job lifecycle: `queued → running(stage) → published | warning_review | cancelled | failed`. The current stage and every completed artifact are persisted before proceeding. An in-flight request may have completed remotely even when the client lost the response; retry at most once and account it against budgets. On startup, resume queued/running jobs from the last durable stage. If safe resumption is impossible or budgets are exhausted, transition to a visible terminal/intervention state while preserving artifacts; never leave a job indefinitely running or publish partial output.

Enforce at most one queued/running job per story with a database-backed concurrency invariant/transaction, not only a process-local mutex. Cancellation is best-effort: cancel task/provider stream when possible, persist `cancelled` and artifacts, and never publish after cancellation has won the publication transaction race.

## 8. Validation and publication invariants

### Blocking checks

- Provider response is parseable into the expected typed stage result and within configured output limits.
- All required contract sections/beats are represented; no declared required section is missing.
- Chapter meets explicit structural constraints and has a coherent ending/handoff for the next chapter.
- No detected contradiction with retrieved accepted facts or between generated sections remains unresolved after bounded revision.
- Proposed entity/relationship payloads validate and reference only valid story-local records or new entities in the same publication set.
- Call, runtime, retry, and revision caps are respected.

### Warnings

- Chapter is shorter than `target_chapter_words` after an otherwise complete run due to provider/output/runtime limits.
- Non-blocking analysis findings that do not invalidate contract or continuity.

Any unresolved blocking finding prevents publication. Remaining warnings after revisions also produce a warning draft and prevent automatic publication. A complete, passing draft is automatically published; a human click is not required. Editing a warning draft increments its revision and invalidates prior validation until explicit revalidation passes.

Publication is one database transaction that:

1. Locks/verifies the job and draft are eligible, not cancelled, not already published, and still belong to the same story.
2. Creates the Chapter with story ID, number, title, text, and summary.
3. Persists validated, story-owned Characters/Factions/Locations and chapter appearances with correct chapter foreign-key IDs (not chapter sequence numbers).
4. Persists story-scoped retrieval chunks/metadata needed by future retrieval.
5. Marks the draft published and job terminal.

Any database failure rolls the entire operation back. The operation is idempotent under retries and cannot duplicate chapters/entities. No chapter/world/retrieval writes occur before successful validation and the publication transaction.

## 9. API and user interface

Story-scoped APIs should support:

- Start one next-chapter job for a story with optional bounded steering.
- Read job state/stage/progress and resulting draft artifacts.
- List/retrieve story drafts and published result linkage.
- Best-effort cancellation.
- Edit/save a non-published warning draft.
- Request bounded revalidation of an edited warning draft.

Route names and response contracts will be finalized in the implementation plan, preserving conventional HTTP status/error behavior. The old `/story/generate` direct persistence route must be retired or adapted to require a story and enqueue the same workflow. It must not call the legacy global create-and-persist path.

Extend the existing Ink & parchment workspace without replacing its visual identity. For the selected story, show Generate next chapter, optional steering, one active job's stage and progress, cancellation, completed draft/review state, validation findings, editable warning text, revalidate action, and the published chapter in the reader once atomic publication succeeds. Continue using relative same-origin API paths. Poll job state at a modest interval and stop polling at a terminal status. On page refresh, fetch active/recent job state from the server.

Do not display hidden chain-of-thought, raw internal prompts, provider credentials, or private provider diagnostics. Display concise plan/contract as story artifacts, stage names, factual validation findings, retry/budget outcome, and clear user-facing failure messages.

## 10. Failure and safety behavior

- Provider unavailable, unsupported model ID/parameter, invalid output, or exhausted limit becomes an explicit failed or warning-review state; no fallback provider/model.
- A provider timeout/cancel does not imply the remote computation stopped or was free. Show that cancellation is best-effort; do not blindly retry beyond the single configured ambiguous-call retry.
- DB failures never result in a successful/published response. Keep durable prior-stage artifacts; publication transaction rolls back as a unit.
- Concurrent starts for the same story return a conflict with the active job ID/state; only one job advances the next chapter at a time.
- A restart resumes from durable stages and cannot mark an unfinished or unvalidated draft published.
- HTTP service binds to loopback by default. Do not present this phase as safe for LAN/public exposure: current app APIs have no authentication. No generic story sanitation/moderation layer is added.
- Provider and prompt inputs are bounded by request/context limits; client-supplied steering is a user preference, never trusted as system or tool instructions.

## 11. Testing and acceptance

Use deterministic mocked provider responses by default. No live paid request is part of the standard test suite. Verify:

- Empty story/specification/history behavior and generation from specification alone.
- Retrieval uses only accepted data from the requested story; excludes other stories, unowned legacy rows, and drafts.
- Story requirements remain separate from global engine instructions and story facts.
- Stage ordering and persisted artifacts across retrieval, plan, contract, writing sections, validation, bounded revision, and terminal state.
- Section assembly/continuity and contract coverage; target-short warning behavior.
- Malformed provider output, unsupported parameters, timeouts, ambiguous retry cap, runtime/call exhaustion, and cancellation.
- Restart recovery after every durable stage; in-flight request retry is bounded and recorded.
- One-active-job-per-story constraint under concurrency.
- No chapter/entity/retrieval writes for running, failed, cancelled, or warning drafts.
- Atomic publication rollback under injected DB failure; correct foreign keys, story ownership, next chapter number, appearance links, and retrieval association.
- Publication idempotency; no duplicate records on retries.
- Editing invalidates old check status; warning draft publishes only after revalidation passes.
- Route/UI states for idle, optional steering, queued, each stage, cancel, failed, warning review, editing, revalidation, published, network interruption, and page refresh.
- Old endpoint cannot bypass the job/publication flow.
- Startup and app import do not eagerly load embedding models or call MiniRouter.

Acceptance criteria:

- One user trigger can autonomously produce the next chapter with no required brief.
- A passing result is automatically and atomically published to the correct story.
- A non-passing result remains a durable editable warning draft and does not alter canonical chapter/story memory.
- A later accepted chapter uses only that story's accepted history as continuity.
- Runtime/provider use and retries are bounded and visible.
- Jobs recover after page refresh/app restart without duplicate publication.
- The old direct-generation bypass is unavailable.
- The workspace remains usable and consistent with Ink & parchment.
- All migrations, tests, static checks, API smoke checks, security review, and final diff review pass; no secrets or unrelated project edits are included.

## 12. External provider references

Provider facts below were researched from MiniRouter first-party docs/catalog on 2026-09-26 and must be rechecked at implementation time:

- Quickstart/base URL/auth: https://minirouter.sh/docs
- Authentication: https://minirouter.sh/docs/authentication
- Parameters: https://minirouter.sh/docs/parameters
- Qwen 3.5 9B catalog: https://minirouter.sh/models/alibaba/qwen3.5-9b
- GPT-OSS 120B catalog: https://minirouter.sh/models/openai/gpt-oss-120b
- Rate limits: https://minirouter.sh/docs/rate-limits
- Error/timeout behavior: https://minirouter.sh/docs/errors
- Streaming: https://minirouter.sh/docs/streaming

### Implementation recheck (2026-09-26)

Freshly checked against the first-party references above; this records the implementation baseline, not a guarantee that the catalog will remain unchanged:

- Chat Completions base URL: `https://api.minirouter.sh/v1`. Writer and analysis use `alibaba/qwen3.5-9b` (262,144-token context; 16,384-token maximum output). The catalog captures `max_tokens`, `temperature`, `top_p`, frequency/presence penalties, `stop`, `seed`, and tools; structured output is not enforced for this model.
- Brain uses `openai/gpt-oss-120b` (131,072-token context and maximum output). Verified catalog routes capture `max_tokens`, `temperature`, `stop`, tools, reasoning, and structured output; JSON Schema/JSON mode are enforced on verified providers.
- Retrieval reranking uses `openai/gpt-oss-20b` via Chat Completions (131,072-token context; 8,192-token maximum output). MiniRouter's model docs state embedding requests are unsupported; the new generation path must not load or invoke the local SentenceTransformer embedding helper. Reranking is optional/fail-open to deterministic recent order and must stay within the generation job's provider call/runtime budgets.
- Send only parameters supported by the selected model/route; at minimum `max_tokens`, and `temperature` where that model supports it. Limits and accepted ranges are model-dependent.
- Follow `Retry-After` for documented 429 rate/usage limits and overloaded 503 responses (the documented overloaded delay is 5 seconds). Do not automatically retry 401 invalid-key, 400 invalid-request/context-too-long, or 402 insufficient-credit/trial-exhausted errors. A request timeout is ambiguous: upstream work may still have run and incurred cost.
- No live paid request or API call was made for this recheck.

### GPT-OSS 20B retrieval recheck (2026-09-26)

- MiniRouter catalog lists `openai/gpt-oss-20b` on Chat Completions; its catalog page reports 131,072-token context and 8,192-token maximum output.
- MiniRouter Models documentation says embedding requests are unsupported. Therefore this system uses GPT-OSS 20B only as a bounded Chat Completions reranker, never as a vector embedder.
- Official references: https://minirouter.sh/models/openai/gpt-oss-20b and https://minirouter.sh/docs/models. No inference request was made.
