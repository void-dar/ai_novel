# Chapter Target Length Defaults and Alignment

**Status:** Proposed for user review  
**Date:** 2026-09-27

## Goal

Set the existing novel's target chapter length to 6,000 words, use 6,000 words as the default for new story specifications, and make autonomous generation consistently follow each story's saved target.

## Behavior

- Change the existing novel's saved `target_chapter_words` from 15,000 to 6,000 without modifying its other specification fields or provenance.
- A new story specification that omits `target_chapter_words` receives a default of 6,000 words. The default applies when creating a specification, including one supplied while creating a story.
- A caller-supplied positive target remains authoritative. Updating a specification without a target uses the default, consistent with full specification replacement semantics.
- A story created without any specification remains without one; applying a target does not synthesize other story requirements or an empty specification.
- Planning and chapter-contract prompts explicitly use the saved target. The resulting contract must match that target rather than choosing an independent length.
- Allocate requested section words across the contract's sections so their total equals the saved target (distribute any remainder deterministically). Per-section output ceilings, provider token limits, and overall job budgets still apply; 6,000 words remains a target, not a guarantee.
- Keep current validation/publication behavior: a completed chapter below its target retains the length warning and is not treated as passing solely because writing ended.

## Scope and compatibility

This is a behavioral/configuration change within the existing story specification and generation flow. It does not require a database schema migration. Existing explicit per-story targets other than the designated existing novel's target remain unchanged. Existing APIs continue to accept explicit targets; omitted targets on newly created or replaced specifications become 6,000.

## Verification expectations

- Schema/service tests confirm the 6,000 default is applied when omitted and explicit values are preserved.
- Existing novel specification tests confirm its target is 6,000 and unrelated fields/provenance are preserved when updating it.
- Prompt/pipeline tests verify contract prompts contain the target, sections are allocated to sum to it, and a below-target chapter still receives a length warning.
- No migration is generated or applied for this change.

## Out of scope

- Guaranteeing generated chapters contain exactly 6,000 words despite provider output limits.
- Changing call, runtime, model-output-token, or retry budgets beyond what is needed to distribute the target over sections.
- Retrofitting 6,000 onto unrelated existing story specifications that already have an explicit target.
