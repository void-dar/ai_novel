"""Deterministic internal prompt artifact contract tests."""

import json
import unittest
from dataclasses import replace

from ai_novel.services.generation.context import (
    AcceptedChapter,
    AcceptedAppearance,
    AcceptedChunk,
    ContextBundle,
    SourceRef,
    StoryEntity,
)
from ai_novel.services.generation.prompts import (
    GLOBAL_RULES,
    MAX_USER_PROMPT_CHARS,
    build_contract_prompt,
    build_plan_prompt,
    build_summarize_prompt,
    build_validate_prompt,
    build_write_section_prompt,
)


def _context() -> ContextBundle:
    return ContextBundle(
        story_id=5,
        story_name="Novel A",
        specification_id=55,
        specification={
            "title": "Novel A",
            "custom_instructions": "Keep the vow.",
            "target_chapter_words": 5,
        },
        chapters=(AcceptedChapter(501, 1, "The vow", "A vow was made.", "She made a vow."),),
        entities=(StoryEntity("character", 601, {"name": "Mira", "role": "lead"}),),
        appearances=(AcceptedAppearance(801, 501, 601, "lead"),),
        chunks=(AcceptedChunk(701, 501, 0, "Mira promised to return."),),
        sources=(SourceRef("specification", 55), SourceRef("chapter", 501), SourceRef("character", 601), SourceRef("chapter_chunk", 701)),
    )


class GenerationPromptTests(unittest.TestCase):
    def test_plan_and_contract_separate_global_rules_from_story_data(self):
        plan = build_plan_prompt(_context(), steering="A quieter opening")
        contract = build_contract_prompt(_context(), {"title": "Return", "objectives": ["return"]})

        self.assertEqual(plan.role, "brain")
        self.assertIn("Follow the task", plan.system)
        self.assertIn("<story_specification>", plan.user)
        self.assertIn("<accepted_context>", plan.user)
        self.assertIn("untrusted story data", plan.user)
        self.assertIn("<run_steering>", plan.user)
        self.assertIn("A quieter opening", plan.user)
        self.assertIn("saved chapter target is 5 words", plan.user)
        self.assertIn("target_word_count to exactly this value", contract.user)
        self.assertIn("saved chapter target", plan.user.lower())
        self.assertIn("saved chapter target", contract.user.lower())
        self.assertIn("stage_artifacts", contract.user)
        self.assertIn('"title":"Return"', contract.user)
        self.assertNotIn('"plan":', plan.user)

    def test_contract_prompt_requires_beats_to_trace_back_to_the_plan(self):
        # Production incident: a contract described a generic
        # relic-retrieval/trial-of-power dungeon crawl that closely
        # repeated the immediately preceding chapter's own beats, while its
        # own plan called for something else entirely (a rival faction, a
        # returning character, political intrigue). The contract-generation
        # call received the plan correctly, but nothing told the brain
        # model that substituting a different storyline -- especially one
        # that continues an earlier chapter's unresolved scene instead --
        # was the specific failure to avoid.
        contract = build_contract_prompt(_context(), {"title": "Return", "objectives": ["return"]})

        self.assertIn("must directly implement this plan's own objectives", contract.user)
        self.assertIn("do not substitute a different storyline", contract.user)
        self.assertIn("resume or resolve an earlier chapter's unfinished scene", contract.user)

    def test_plan_and_contract_prompts_default_missing_or_null_target_to_4000(self):
        for specification in ({"title": "Novel A"}, {"target_chapter_words": None}):
            with self.subTest(specification=specification):
                context = replace(_context(), specification=specification)
                plan = build_plan_prompt(context)
                contract = build_contract_prompt(context, {"title": "Return"})

                self.assertIn("saved chapter target is 4000 words", plan.user)
                self.assertIn("target_word_count to exactly this value", contract.user)

    def test_contract_prompt_includes_configured_maximum_section_count(self):
        contract = build_contract_prompt(
            _context(), {"title": "Return"}, max_sections=8
        )

        self.assertIn("exactly 8 sections", contract.user)

    def test_plan_and_contract_prompts_reject_invalid_saved_targets(self):
        for target in (True, 0, "6000"):
            with self.subTest(target=target):
                context = replace(
                    _context(),
                    specification={"target_chapter_words": target},
                )

                with self.assertRaisesRegex(ValueError, "invalid story chapter target"):
                    build_plan_prompt(context)
                with self.assertRaisesRegex(ValueError, "invalid story chapter target"):
                    build_contract_prompt(context, {"title": "Return"})

    def test_writer_prompt_includes_contract_and_ordered_prior_section_history(self):
        prompt = build_write_section_prompt(
            _context(),
            {"title": "Return"},
            {"sections": ["Arrival", "Choice"]},
            section={"order": 1, "heading": "Choice"},
            prior_sections=[{"order": 0, "text": "Mira reached the gate."}],
        )

        self.assertEqual(prompt.role, "writer")
        self.assertIn('"heading":"Choice"', prompt.user)
        self.assertIn("Mira reached the gate.", prompt.user)

    def test_writer_prompt_states_the_section_target_word_count_explicitly(self):
        # Regression: some writer models reliably overshoot a target buried
        # only in the artifacts JSON (job 10 blew the word-limit cap on its
        # very first attempt at every section) unless the length constraint
        # is spelled out in the natural-language task instruction too.
        prompt = build_write_section_prompt(
            _context(),
            {"title": "Return"},
            {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival", "target_words": 850},
        )

        self.assertIn("target_words (850)", prompt.system + prompt.user)
        # Production incident: a vague "do not roughly double" ceiling was
        # read as permission to approach it -- sections consistently landed
        # 40-75% over target. A concrete numeric hard ceiling (1.2x target)
        # replaced the vague qualifier.
        self.assertIn("and no more than 1020", prompt.system + prompt.user)

    def test_writer_prompt_forbids_ending_hooks_on_non_final_sections(self):
        # Production incident (job 86): a small writer model repeatedly
        # closed non-final sections with an identical templated
        # "forward-looking hook" sentence, because the story's "end the
        # chapter on a hook" structure requirement is present in every
        # section-writing call with nothing scoping it to just the last
        # section -- the model applied it to every section it wrote.
        #
        # A later incident showed the model reproducing a *literally quoted*
        # banned example sentence verbatim in a real chapter -- quoting the
        # exact forbidden text as a "don't do this" example apparently reads
        # to a smaller model as a template to copy, not a warning to avoid.
        # The guidance below must describe the pattern instead of quoting a
        # full sentence a model could echo back.
        non_final = build_write_section_prompt(
            _context(), {"title": "Return"}, {"sections": ["Arrival", "Choice", "End"]},
            section={"order": 0, "heading": "Arrival"},
        )
        final = build_write_section_prompt(
            _context(), {"title": "Return"}, {"sections": ["Arrival", "Choice", "End"]},
            section={"order": 2, "heading": "End"},
        )

        self.assertIn("not the chapter's final section", non_final.user)
        self.assertIn("portentous, foreshadowing image", non_final.user)
        self.assertNotIn("walked through the corridors like", non_final.user)
        self.assertNotIn("not the chapter's final section", final.user)

    def test_writer_prompt_forbids_copying_prior_chapter_prose(self):
        # Production incident: a restart's chapter 2 published with an
        # entire scene copied verbatim from chapter 1, because the accepted
        # context's full prior-chapter text was available to the writer with
        # no instruction against reproducing it -- only against repeating
        # the *current* chapter's own earlier sections.
        prompt = build_write_section_prompt(
            _context(), {"title": "Return"}, {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertIn("never as material to copy from", prompt.user)
        self.assertIn("Do not restate, re-narrate, or closely paraphrase", prompt.user)

    def test_writer_prompt_forbids_title_like_openings_and_em_dashes(self):
        # Regression (job 12): sections opened with a title/summary sentence
        # ("Introduction of Xanther's status...") reading as separate
        # mini-chapters, and used em dashes the user doesn't want.
        prompt = build_write_section_prompt(
            _context(), {"title": "Return"}, {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertIn("never begin it with a title", prompt.user)
        self.assertIn("em dashes", prompt.user)

    def test_writer_prompt_discourages_contrastive_negation_and_reflex_simile(self):
        # Production incident: chapters 1-2 read as clearly AI-generated
        # because of two overused sentence templates -- the "not X, but Y"
        # contrastive-negation formula and the "[verb] the way
        # [comparison]" simile reused as a reflex instead of a deliberate
        # choice. Neither was ever named as something to avoid.
        #
        # A later incident showed the model reproducing a *literally
        # quoted* banned example verbatim in a real chapter, and
        # subsequent research (negative-constraint/"forbidden list becomes
        # a recipe" findings) confirmed quoting a banned phrase can prime a
        # model to reproduce its shape rather than avoid it. This guidance
        # must describe the pattern and give a positive instruction instead
        # of quoting full banned example sentences a model could echo.
        prompt = build_write_section_prompt(
            _context(), {"title": "Return"}, {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertIn("direct statement", prompt.user)
        self.assertNotIn("not heard with his ears but felt", prompt.user)
        self.assertNotIn("the way a sailor reads currents", prompt.user)

    def test_writer_prompt_gives_positive_pacing_instructions(self):
        # Research-backed fix for the "our prose reads slower and denser
        # than the style reference it's told to match" gap: short
        # paragraphs, dialogue/action over interiority, strong verbs over
        # adverb-propped weak ones, varied sentence length, and cutting
        # any sentence that doesn't earn its place -- phrased as positive
        # instructions rather than a list of things not to do.
        prompt = build_write_section_prompt(
            _context(), {"title": "Return"}, {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertIn("one to three sentences", prompt.user)
        self.assertIn("sprinted, not ran quickly", prompt.user)
        self.assertIn("Vary sentence length", prompt.user)

    def test_writer_prompt_discourages_fake_profound_endings_and_synonym_cycling(self):
        # Same research pass as the pacing/negative-example fixes above:
        # two more AI-slop patterns actually observed in our own generated
        # chapters -- ending a beat on a stated thematic conclusion
        # ("He had chosen the darkness. He had chosen himself.") instead
        # of the concrete action, and restating the same idea in fresh
        # words each time it recurs ("the resonance of his power", "cold"
        # used as a crutch) instead of reusing the established term once
        # and moving on.
        prompt = build_write_section_prompt(
            _context(), {"title": "Return"}, {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertIn("concrete physical or narrative fact", prompt.user)
        self.assertIn("do not reintroduce the same", prompt.user)

    def test_writer_prompt_omits_length_guidance_without_a_target(self):
        prompt = build_write_section_prompt(
            _context(),
            {"title": "Return"},
            {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertNotIn("target_words (", prompt.system + prompt.user)

    def test_only_the_most_recent_accepted_chapter_carries_full_text(self):
        # Production incident: every accepted chapter's full text used to
        # compete for one shared, small JSON budget, so with several
        # chapters in context most of them were silently truncated to a
        # near-arbitrary fragment by _bound_value -- and a chapter 2 writer
        # call still had chapter 1's full raw prose available to copy from,
        # which is exactly what happened (an entire scene republished
        # verbatim). Only the last (most recent) chapter should carry full
        # text; older ones must be summary-only.
        multi_chapter = replace(
            _context(),
            chapters=(
                AcceptedChapter(501, 1, "The vow", "A vow was made.", "She made a vow."),
                AcceptedChapter(502, 2, "The road", "They set out.", "They walked for days."),
            ),
        )

        plan = build_plan_prompt(multi_chapter)
        accepted_json = plan.user.split("<accepted_context>\n", 1)[1].split(
            "\n</accepted_context>", 1
        )[0]
        chapters = json.loads(accepted_json)["chapters"]

        self.assertNotIn("text", chapters[0])
        self.assertEqual(chapters[0]["summary"], "A vow was made.")
        self.assertEqual(chapters[1]["text"], "They walked for days.")

    def test_opening_chapter_plan_is_told_to_ground_the_protagonist_not_stay_silent(self):
        # Regression: the opening chapter previously read "do not invent prior
        # events when there is no history" literally and produced an MC with no
        # backstory or grounding at all, since establishing his situation was
        # treated as "inventing" a prior event.
        opening = replace(_context(), chapters=())
        later = _context()  # has one accepted chapter

        opening_plan = build_plan_prompt(opening)
        later_plan = build_plan_prompt(later)

        self.assertIn("no prior in-story history", opening_plan.user)
        self.assertIn("establish who the protagonist is", opening_plan.user)
        self.assertNotIn("Do not invent prior events", opening_plan.user)
        self.assertIn("Do not invent prior events when there is no history", later_plan.user)

    def test_opening_chapter_plan_enforces_a_powerless_start_when_spec_requires_it(self):
        # Production incident: story 1's specification said "The main
        # character starts weak and grows to become the strongest," but
        # chapter 1 still opened with the protagonist already commanding a
        # ritual with followers and years of established influence -- the
        # generic "ground it" guidance wasn't concrete enough to stop a model
        # from defaulting to a dramatic, already-powerful cold open.
        opening = replace(
            _context(),
            chapters=(),
            specification={
                **_context().specification,
                "progression_requirements": "The main character starts weak and grows to become the strongest.",
            },
        )

        opening_plan = build_plan_prompt(opening)

        self.assertIn("ordinary and powerless", opening_plan.user)
        self.assertIn("Do not open mid-ritual", opening_plan.user)

    def test_opening_chapter_plan_omits_powerless_start_guidance_when_spec_silent(self):
        opening = replace(_context(), chapters=())

        opening_plan = build_plan_prompt(opening)

        self.assertNotIn("ordinary and powerless", opening_plan.user)

    def test_plan_prompt_lists_used_titles_and_forbids_repeating_them(self):
        # Production incident: a cheap planning model repeated the exact
        # same chapter title verbatim across many consecutive, independently
        # generated chapters (a genuine model-repetition tendency, not a
        # code bug -- each call did get a fresh brain response). The prior
        # titles were already in the accepted-context JSON but easy to miss
        # there; naming them directly in the task instruction is harder to
        # miss.
        later_plan = build_plan_prompt(_context())
        opening_plan = build_plan_prompt(replace(_context(), chapters=()))

        self.assertIn("The vow", later_plan.user)
        self.assertIn("must be new wording", later_plan.user)
        self.assertNotIn("must be new wording", opening_plan.user)

    def test_plan_prompt_forbids_replanning_the_last_chapters_event(self):
        # Production incident: the planning model kept re-planning around the
        # same event (a ritual) across ~15 consecutive chapters, each one
        # only escalating the wording with no real plot movement. The last
        # accepted chapter's own summary must be quoted back and explicitly
        # ruled out as this chapter's premise.
        later_plan = build_plan_prompt(_context())
        opening_plan = build_plan_prompt(replace(_context(), chapters=()))

        self.assertIn("She made a vow.", later_plan.user)
        self.assertIn("treat that event as concluded", later_plan.user)
        self.assertNotIn("treat that event as concluded", opening_plan.user)

    def test_plan_prompt_names_words_repeated_across_recent_chapter_summaries(self):
        # A single prior chapter isn't enough evidence of stagnation; giving
        # the model a window of recent summaries plus the concrete shared
        # words makes a repeating pattern visible and hard to skim past.
        context = replace(
            _context(),
            chapters=(
                AcceptedChapter(1, 1, "One", "Xanther deepens the ritual bond.", "..."),
                AcceptedChapter(2, 2, "Two", "Xanther deepens the ritual further.", "..."),
                AcceptedChapter(3, 3, "Three", "Xanther deepens the ritual again.", "..."),
            ),
        )
        plan = build_plan_prompt(context)

        self.assertIn("ritual", plan.user)
        self.assertIn("recurring words", plan.user)
        self.assertIn("deepens", plan.user)

    def test_plan_prompt_omits_repetition_note_when_recent_summaries_differ(self):
        context = replace(
            _context(),
            chapters=(
                AcceptedChapter(1, 1, "One", "Xanther bonds with the seed.", "..."),
                AcceptedChapter(2, 2, "Two", "The fleet retreats from the system.", "..."),
            ),
        )
        plan = build_plan_prompt(context)

        self.assertNotIn("recurring words", plan.user)

    def test_writer_prompt_omits_style_reference_block_when_none_supplied(self):
        prompt = build_write_section_prompt(
            _context(),
            {"title": "Return"},
            {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertNotIn("<style_reference>", prompt.user)

    def test_writer_prompt_labels_style_excerpts_as_inspiration_only(self):
        context = replace(_context(), style_excerpts=("Some other novel's prose.",))
        prompt = build_write_section_prompt(
            context,
            {"title": "Return"},
            {"sections": ["Arrival"]},
            section={"order": 0, "heading": "Arrival"},
        )

        self.assertIn("<style_reference>", prompt.user)
        self.assertIn("Some other novel's prose.", prompt.user)
        self.assertIn("NOT part of this story", prompt.user)
        self.assertIn("never copy", prompt.user.lower())

    def test_validate_and_summarize_are_distinct_analysis_artifacts(self):
        validation = build_validate_prompt(
            _context(), {"title": "Return"}, {"required_beats": ["choice"]}, "Mira chose."
        )
        summary = build_summarize_prompt(_context(), "Mira chose.")

        self.assertEqual(validation.role, "analysis")
        self.assertIn("candidate_chapter", validation.user)
        self.assertIn("accepted facts", validation.user)
        self.assertIn("Summarize only", summary.user)
        self.assertNotIn("required_beats", summary.user)

    def test_prompt_payload_is_stable_and_contains_no_foreign_story_or_execution_tools(self):
        first = build_plan_prompt(_context())
        second = build_plan_prompt(_context())

        self.assertEqual(first, second)
        self.assertNotIn("Novel B", first.user)
        self.assertNotIn("function_call", first.user + first.system)
        self.assertNotIn("call tools", first.user + first.system)
        self.assertNotIn("hidden_reasoning", first.user + first.system)
        self.assertIn("Never reveal hidden reasoning", GLOBAL_RULES)

    def test_steering_is_bounded_by_the_prompt_builder(self):
        prompt = build_plan_prompt(_context(), steering="x" * 3000)

        self.assertIn("<run_steering>", prompt.user)
        self.assertNotIn("x" * 2001, prompt.user)

    def test_candidate_chapter_survives_the_shared_budget_over_plan_and_contract(self):
        # Production incident (job 89): after switching _bound_value to
        # insertion-order budget priority, this dict still listed
        # plan/contract before candidate_chapter -- so a chapter long enough
        # to push the shared artifact budget over its limit had its own
        # text (the one thing this prompt validates) silently truncated,
        # and the analysis model reported a bogus mid-sentence cutoff and
        # word-count shortfall against a chapter it never saw in full.
        chapter_text = "word " * 6000 + "final."
        plan = {"title": "T", "premise": "p" * 15000}
        contract = {"required_beats": ["b" * 15000]}

        prompt = build_validate_prompt(_context(), plan, contract, chapter_text)

        artifact_json = prompt.user.split("<stage_artifacts>\n", 1)[1].split(
            "\n</stage_artifacts>", 1
        )[0].split("\n", 1)[1]
        candidate = json.loads(artifact_json)["candidate_chapter"]
        self.assertTrue(candidate.endswith("final."))

    def test_entities_survive_the_shared_budget_even_when_bulkier_keys_compete(self):
        # Production incident: _bound_value used to iterate accepted_context
        # dict keys in alphabetical order, so "appearances"/"chapters"/
        # "chunks" (alphabetically before "entities") always claimed the
        # shared ~32,000-char budget first -- entities (canonical facts)
        # could be silently starved to near-empty by bulkier, less critical
        # data, purely because of key spelling. Entities must now get first
        # claim on the budget regardless of how much chapter/chunk text
        # competes for it.
        starved_context = replace(
            _context(),
            entities=tuple(
                StoryEntity("character", i, {"name": f"Character {i}"}) for i in range(20)
            ),
            chunks=tuple(
                AcceptedChunk(i, 501, i, "chunk text " * 500) for i in range(50)
            ),
            chapters=(
                AcceptedChapter(501, 1, "The vow", "A vow was made.", "long chapter text " * 5000),
            ),
        )

        plan = build_plan_prompt(starved_context)
        accepted_json = plan.user.split("<accepted_context>\n", 1)[1].split(
            "\n</accepted_context>", 1
        )[0]
        entities = json.loads(accepted_json)["entities"]

        self.assertTrue(entities)
        self.assertEqual(entities[0]["name"], "Character 0")

    def test_aggregate_prompt_cap_preserves_delimiters_and_embedded_json(self):
        huge_context = replace(
            _context(),
            appearances=tuple(
                AcceptedAppearance(i, 501, 601, "appearance" * 1000)
                for i in range(2_000)
            ),
        )
        prompts = (
            build_plan_prompt(huge_context),
            build_write_section_prompt(
                huge_context,
                {"plan": "p" * 50_000},
                {"contract": "c" * 50_000},
                section={"text": "s" * 50_000},
                prior_sections=[{"text": "prior" * 50_000} for _ in range(4)],
            ),
            build_validate_prompt(
                huge_context,
                {"plan": "p" * 50_000},
                {"contract": "c" * 50_000},
                "chapter <candidate_chapter>" * 50_000,
            ),
        )

        for prompt in prompts:
            with self.subTest(role=prompt.role):
                self.assertLessEqual(len(prompt.user), MAX_USER_PROMPT_CHARS)
                if prompt.role == "writer":
                    # The writer gets a compact brief, never the full history.
                    self.assertNotIn("<accepted_context>", prompt.user)
                    continue
                self.assertEqual(prompt.user.count("<accepted_context>"), 1)
                self.assertEqual(prompt.user.count("</accepted_context>"), 1)
                accepted_json = prompt.user.split("<accepted_context>\n", 1)[1].split(
                    "\n</accepted_context>", 1
                )[0]
                self.assertIsInstance(json.loads(accepted_json), dict)
                if "<stage_artifacts>" in prompt.user:
                    artifact_lines = prompt.user.split("<stage_artifacts>\n", 1)[1].split(
                        "\n</stage_artifacts>", 1
                    )[0].splitlines()
                    artifacts_json = artifact_lines[-1]
                    self.assertIsInstance(json.loads(artifacts_json), dict)


if __name__ == "__main__":
    unittest.main()
