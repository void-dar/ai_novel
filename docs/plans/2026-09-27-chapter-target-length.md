# Chapter Target Length Defaults and Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use subagent-driven-development (recommended) or executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Set the existing novel's chapter target to 6,000 words, default omitted targets in new/replaced specifications to 6,000, and make chapter generation plan and allocate sections against each story's saved target.

**Architecture:** Keep `target_chapter_words` in the existing JSON specification. Apply the default at the specification schema boundary while preserving explicit values, and update only the designated seeded existing novel when it still has the prior 15,000-word value. Pass the resolved story target into plan/contract prompts and derive deterministic per-section target allocations from the validated contract section count; leave existing provider/call budgets and length-warning semantics intact.

**Tech Stack:** Python 3.12, Pydantic, FastAPI, SQLModel, existing asynchronous generation pipeline, pytest/unittest.

---

## File map

- Modify `schemas/story.py` — define the 6,000-word default for omitted targets in specification input/output data.
- Modify `services/stories.py` — set only an omitted `target_chapter_words` to 6,000 before storing JSON, retaining the existing omission behavior of unrelated optional fields and all custom fields.
- Modify `services/legacy_spec.py` — change the seed value to 6,000 and safely update only the existing novel's old 15,000 target without overwriting user-edited specification fields.
- Modify `services/generation/prompts.py` — include the specification's target in plan and contract instructions/artifacts.
- Modify `services/generation/pipeline.py` — derive requested words per section from the saved target (6,000 when an older stored specification omits it) and number of contract sections; make the authoritative contract target match that value; use allocated per-section target for writer prompt/output checks.
- Add `_allocate_section_targets(target_word_count, section_count)` in `services/generation/pipeline.py` so integer allocation and boundary conditions can be tested independently.
- Modify `tests/test_story_schema.py`, `tests/test_stories_api.py`, `tests/test_legacy_spec.py`, `tests/test_generation_prompts.py`, and `tests/test_generation_pipeline.py` — cover default, explicit values, safe legacy update, target propagation/allocation, and length warning behavior.
- No migration, UI, or provider-budget changes are planned.

### Task 1: Default specification targets to 6,000 words

**Files:**
- Modify: `ai_novel/schemas/story.py:21-49`
- Modify: `ai_novel/services/stories.py:73-85`
- Test: `ai_novel/tests/test_story_schema.py`
- Test: `ai_novel/tests/test_stories_api.py`

- [ ] **Step 1: Add schema tests for default and explicit targets**

In `test_partial_specification_is_valid`, add:

```python
specification = NovelSpecificationCreate(data={"title": "Novel"})
assert specification.data.target_chapter_words == 6000
```

In `test_populated_specification_validates_positive_target_words`, retain an explicit non-default value (for example `900`) and assert it remains unchanged. Add API assertions for both POST story-with-specification and PUT specification without a target; separately assert POST story without any specification continues to have no specification.

- [ ] **Step 2: Run the focused tests and confirm the default test fails**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_story_schema.py tests/test_stories_api.py`

Expected before implementation: the new omitted-target assertions fail because `target_chapter_words` is `None`; explicit-target, invalid-target, and no-specification assertions continue passing.

- [ ] **Step 3: Implement the schema default and persist it**

Set `SpecificationData.target_chapter_words` default to `6000`. In `_specification_values`, keep the existing `exclude_unset=True` behavior and add only the target default:

```python
data = specification.data.model_dump(mode="json", exclude_unset=True)
data.setdefault("target_chapter_words", 6000)
return {
    "schema_version": specification.schema_version,
    "data": data,
    "source": specification.source,
    "provenance": specification.provenance,
}
```

This preserves omission of unrelated optional fields and retains custom fields/explicit targets.

- [ ] **Step 4: Re-run the focused tests**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_story_schema.py tests/test_stories_api.py`

Expected: all tests pass; omitted targets persist as 6000, explicit targets remain explicit, unrelated omitted fields remain omitted, and a story without a supplied specification remains specification-free.

### Task 2: Update the existing novel's target without overwriting user edits

**Files:**
- Modify: `ai_novel/services/legacy_spec.py:48-68,99-132`
- Test: `ai_novel/tests/test_legacy_spec.py`

- [ ] **Step 1: Add regression tests for the seed target and safe upgrade**

Assert `legacy_novel_spec().data.target_chapter_words == 6000`. Add a seed test starting from an existing `Existing Novel` specification with `target_chapter_words: 15000` plus a user-edited field; after `seed_legacy_story`, assert:

```python
assert specification.data["target_chapter_words"] == 6000
assert specification.data["custom_note"] == "keep this"
assert specification.source == original_source
assert specification.provenance == original_provenance
```

Also cover an existing specification whose target is not 15000 and assert it is left unchanged.

- [ ] **Step 2: Run the focused legacy specification tests**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_legacy_spec.py`

Expected before implementation: the expected 6,000 seed value fails; the existing user-edited target-preservation coverage identifies any unsafe upgrade behavior.

- [ ] **Step 3: Update the seed and narrowly migrate the old target**

Set the template's `target_chapter_words` to 6000. In `seed_legacy_story`, only when the designated existing novel's target is exactly 15000, copy and update the data mapping:

```python
data = dict(specification.data or {})
if data.get("target_chapter_words") == 15000:
    data["target_chapter_words"] = 6000
    specification.data = data
    session.add(specification)
    created = True
```

Preserve every other data field, source, and provenance. Do not create or overwrite a specification when one already exists. Verify the lifespan invokes this idempotent seed path; no migration is required.

- [ ] **Step 4: Re-run legacy specification tests**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_legacy_spec.py`

Expected: all seed/template/upgrade-preservation tests pass.

### Task 3: Make plan and contract prompts use the saved target

**Files:**
- Modify: `ai_novel/services/generation/prompts.py:43-68`
- Modify: `ai_novel/services/generation/pipeline.py:73-90`
- Modify: `ai_novel/services/generation/runner.py:95-105`
- Test: `ai_novel/tests/test_generation_prompts.py`
- Test: `ai_novel/tests/test_generation_pipeline.py`

- [ ] **Step 1: Add prompt and pipeline tests for authoritative target**

Assert the plan and contract prompts expose the resolved target from `context.specification`. Update the fake brain transport to return a target conflicting with the specification and assert the resulting authoritative contract uses the saved target rather than the model's conflicting value. Keep malformed-plan parsing behavior covered.

- [ ] **Step 2: Run focused generation tests and confirm failure**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_generation_prompts.py tests/test_generation_pipeline.py`

Expected before implementation: prompt target assertions fail because current prompts do not explicitly bind the target; a conflicting model contract remains authoritative instead of the saved target.

- [ ] **Step 3: Add target context and enforce it on the contract**

Add the target to the plan and contract prompt artifacts/instructions. Resolve a missing/null target to 6000, while rejecting invalid non-null values:

```python
target_word_count = context.specification.get("target_chapter_words")
if target_word_count is None:
    target_word_count = 6000
if not isinstance(target_word_count, int) or isinstance(target_word_count, bool) or target_word_count < 1:
    raise ValueError("invalid story chapter target")
```

After validating either a resumed or newly returned `ChapterContract`, make this resolved target authoritative. Move contract persistence after normalization so both new and resumed artifacts use the saved target:

```python
contract = contract.model_copy(update={"target_word_count": target_word_count})
await persist("contract", contract.model_dump(mode="json"))
```

Persist/resume the normalized contract so the model cannot independently alter the saved target, and no extra provider call is needed for a numeric mismatch. Keep runner call budgets and configured output-token limits unchanged.

- [ ] **Step 4: Re-run focused prompt and pipeline tests**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_generation_prompts.py tests/test_generation_pipeline.py`

Expected: prompt assertions, target normalization, durable contract behavior, and existing stage-order/warning tests pass.

### Task 4: Allocate section targets against the contract total

**Files:**
- Modify: `ai_novel/services/generation/pipeline.py:91-129,153-199`
- Test: `ai_novel/tests/test_generation_pipeline.py`

- [ ] **Step 1: Add deterministic allocation and warning tests**

Test the pure allocation helper with a non-divisible target:

```python
assert _allocate_section_targets(1001, 3) == [334, 334, 333]
assert sum(_allocate_section_targets(6000, 12)) == 6000
with self.assertRaises(ValueError):
    _allocate_section_targets(2, 3)
```

Capture each writer prompt's section target in the async pipeline test and assert it matches the helper output in contract order. Retain/extend a short-output case asserting a below-target chapter has `length.below_target` and returns `warning_review`.

- [ ] **Step 2: Run pipeline tests and confirm failure**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_generation_pipeline.py`

Expected before implementation: section allocation assertions fail because all sections currently receive the same global `section_target_words` setting.

- [ ] **Step 3: Allocate the saved total across sections**

Add this pure helper and use it in the pipeline for contract section count `n > 0` and target `t >= n`:

```python
def _allocate_section_targets(target_word_count: int, section_count: int) -> list[int]:
    if target_word_count < 1 or section_count < 1 or target_word_count < section_count:
        raise ValueError("chapter target must provide at least one word per section")
    base, remainder = divmod(target_word_count, section_count)
    return [base + (1 if order < remainder else 0) for order in range(section_count)]
```

Reject a contract with more sections than target words because it cannot assign a positive whole-word target to every section. Use the same allocation for each section's writer prompt and per-section maximum-length check (keep existing ceiling formula relative to that section's target). Preserve resumed sections by indexing the allocation with their contract order. Do not claim the aggregate target is guaranteed by provider output.

- [ ] **Step 4: Re-run pipeline tests**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_generation_pipeline.py`

Expected: allocation sum/order and short chapter warning assertions pass, as do resume/order/validation cases.

### Task 5: Run focused regression suite and inspect final changes

**Files:**
- Verify: all files listed above; no migration expected.

- [ ] **Step 1: Run the relevant regression tests**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m pytest -q tests/test_story_schema.py tests/test_stories_api.py tests/test_legacy_spec.py tests/test_generation_prompts.py tests/test_generation_pipeline.py tests/test_generation_jobs.py tests/test_generation_recovery.py tests/test_generation_lifespan.py`

Expected: all selected tests pass. The suite exercises defaults, preservation of explicit targets and legacy edits, target propagation, deterministic allocation, warning outcomes, persistence/resume behavior, and startup seeding.

- [ ] **Step 2: Run static checks and inspect diff**

Run: `PYTHONPATH=/home/kingcodex/Documents/fastapiP .venv/bin/python -m compileall -q . && git diff --check -- ai_novel/docs/specs/2026-09-27-chapter-target-length-design.md ai_novel/docs/plans/2026-09-27-chapter-target-length.md`

Expected: commands exit zero. Check `git status --short -- ai_novel` and inspect each planned file directly; this app directory is currently untracked in the parent repository, so ordinary `git diff` does not show its contents. Ensure no migration or generated artifacts are included.

- [ ] **Step 3: Verify the target in the configured local database only when explicitly authorized**

After implementation, the lifespan's existing idempotent seed path will update the dedicated local `ai_novel` database on app startup. Before starting the app, verify configuration identifies that database (without displaying credentials); then read back `Existing Novel` and confirm only its target changed from 15000 to 6000, with all other specification JSON fields, source, and provenance preserved. Never touch the separate `infinite` database. Unit tests must not write to a configured real database.

## Execution Notes

- Existing explicit per-story targets other than the designated 15,000-word legacy target remain unchanged.
- A missing story specification remains missing; defaulting applies to a specification object, not to the `Story` record itself.
- A 6,000-word target is an aim, not a guarantee; configured request-token and call/runtime budgets remain unchanged.
- No provider calls are needed for these tests. Do not use a real generation run to validate prompt behavior until the deterministic tests pass and a bounded live call is separately authorized.
- Do not stage or commit unless the user explicitly requests it.
