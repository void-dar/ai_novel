"""Deterministic pipeline tests with an in-memory completion transport."""

import json
import re
import unittest
from dataclasses import replace

from ai_novel.services.generation.context import AcceptedChapter, ContextBundle
from ai_novel.schemas.generation import FindingCategory, FindingSeverity, ValidationFinding
from ai_novel.services.generation.pipeline import (
    _HARD_BLOCKING_CODES,
    _allocate_section_targets,
    _duplicated_passage_findings,
    _em_dash_finding,
    _ensure_single_length_finding,
    _incomplete_ending_finding,
    _length_overshoot_finding,
    _local_findings,
    _missing_dialogue_quotes_finding,
    _normalize_analysis_findings,
    _parse_section_response,
    _revision_targets,
    _sanitize_banned_punctuation,
    _strip_replayed,
    _strip_copied_reference,
    _strip_stray_section_delimiters,
    _strip_non_latin_script,
    _revision_hook_guidance,
    _sections_from_candidate,
    _section_word_cap,
    _trim_oversized_section_text,
    run_generation_pipeline,
)
from ai_novel.services.generation.prompts import section_beats, section_outline
from ai_novel.schemas.generation import ChapterAnalysis, ChapterContract, SectionArtifact


class _Transport:
    def __init__(self, contract_target=20, contract_sections=None):
        self.roles = []
        self.analysis_calls = 0
        self.contract_target = contract_target
        self.contract_sections = contract_sections or ["Crossing"]
        self.plan_prompt = None
        self.contract_prompt = None
        self.writer_prompts = []

    async def complete(self, role, *, system_prompt, user_prompt, max_tokens=None):
        self.roles.append(role)
        if role == "brain" and "chapter contract" not in user_prompt.lower():
            self.plan_prompt = user_prompt
            return _Result({
                "title": "The Crossing",
                "premise": "The travelers cross the pass.",
                "objectives": ["Reach the pass"],
                "developments": [],
            })
        if role == "brain":
            self.contract_prompt = user_prompt
            return _Result({
                "target_word_count": self.contract_target,
                "required_beats": ["reach the pass"],
                "sections": self.contract_sections,
                "continuity_constraints": [],
            })
        if role == "writer":
            self.writer_prompts.append(user_prompt)
            section = _section_from_prompt(user_prompt)
            # Body text alone (headings are no longer prepended into the
            # published chapter text) must meet the 5-word chapter target.
            return _SectionResult(section["order"], section["heading"], "They reach the distant pass.")
        if role == "analysis":
            self.analysis_calls += 1
            if self.analysis_calls == 1:
                return _Result({"findings": [], "summary": "The travelers reached the pass."})
        if role == "analysis":
            return _Result({"summary": "The travelers reached the pass."})


class _Result:
    def __init__(self, data):
        self.text = json.dumps(data)


class _SectionResult:
    """Build a writer/revision reply in the delimited plain-text section format."""

    def __init__(self, order, heading, text, summary="Summary."):
        self.text = (
            f"ORDER: {order}\n"
            f"HEADING: {heading}\n"
            f"SUMMARY: {summary}\n"
            "===BEGIN SECTION TEXT===\n"
            f"{text}\n"
            "===END SECTION TEXT==="
        )


def _context():
    return ContextBundle(
        story_id=3,
        story_name="Test story",
        specification_id=4,
        specification={"target_chapter_words": 5},
        chapters=(),
        entities=(),
        appearances=(),
        chunks=(),
        sources=(),
    )


class GenerationPipelineTests(unittest.IsolatedAsyncioTestCase):
    def test_analysis_synonym_severity_and_category_are_coerced_to_schema(self):
        raw = {
            "findings": [
                {
                    "severity": "critical",
                    "category": "structural_completeness",
                    "code": "x.1",
                    "message": "issue",
                },
                {
                    "severity": "minor",
                    "category": "unknown_bucket",
                    "code": "x.2",
                    "message": "issue",
                    "blocking": True,
                },
            ],
            "summary": "ok",
        }
        normalized = _normalize_analysis_findings(raw)
        first, second = normalized["findings"]
        self.assertEqual(first["severity"], "blocking")
        self.assertEqual(first["category"], "structure")
        self.assertTrue(first["blocking"])
        self.assertEqual(second["severity"], "info")
        self.assertEqual(second["category"], "structure")
        self.assertTrue(second["blocking"])  # explicit model-supplied flag is preserved

    def test_incomplete_ending_message_is_coerced_to_hard_blocking_code_regardless_of_model_labels(self):
        # Production incident: a model correctly described an abrupt cutoff in
        # prose but filed it as severity "info", category "extraction", code
        # "truncation" -- none of which the hard-blocking set recognized, so
        # a chapter with an unresolved final beat was waved through.
        raw = {
            "findings": [
                {
                    "severity": "info",
                    "category": "extraction",
                    "code": "truncation",
                    "message": "Candidate text ends abruptly in the middle of a sentence: 'The machine drank'",
                    "blocking": False,
                },
                {
                    "severity": "warning",
                    "category": "output",
                    "code": "unrelated",
                    "message": "Minor grammar nit, nothing to do with endings.",
                },
            ],
            "summary": "ok",
        }
        normalized = _normalize_analysis_findings(raw)
        coerced, untouched = normalized["findings"]
        self.assertEqual(coerced["severity"], "blocking")
        self.assertEqual(coerced["category"], "structure")
        self.assertEqual(coerced["code"], "structure.incomplete_ending")
        self.assertTrue(coerced["blocking"])
        self.assertEqual(untouched["code"], "unrelated")
        self.assertEqual(untouched["severity"], "warning")

    def test_section_response_survives_unescaped_quotes_that_would_break_json(self):
        # This is the exact failure mode that motivated the delimited format:
        # a model embedding raw dialogue quotes always breaks strict JSON.
        dialogue = 'He said, "You dare threaten us after offering a "hand"?" and smiled.'
        reply = _SectionResult(0, "Crossing", dialogue, summary="A tense exchange.")
        data = _parse_section_response(reply, "section")
        self.assertEqual(data["order"], 0)
        self.assertEqual(data["heading"], "Crossing")
        self.assertEqual(data["text"], dialogue)
        self.assertEqual(data["summary"], "A tense exchange.")

    def test_section_response_em_dashes_are_sanitized_not_left_for_revision_to_catch(self):
        # Production incident: PROSE_STYLE_RULES bans em dashes/double
        # hyphens and the analysis stage hard-blocks them, but a real
        # chapter still had one after 4 full revision rounds spent trying
        # to get the writer model to comply. Replacing this deterministic,
        # zero-ambiguity punctuation issue at parse time is strictly safer
        # and cheaper than gambling more revision budget on it.
        reply = _SectionResult(0, "Crossing", "He turned—and slipped. Then--with a grind--it gave.")
        data = _parse_section_response(reply, "section")
        self.assertNotIn("—", data["text"])
        self.assertNotIn("--", data["text"])
        self.assertEqual(data["text"], "He turned, and slipped. Then, with a grind, it gave.")

    def test_paragraphs_copied_from_an_inspiration_book_are_removed(self):
        excerpt = "Well, Katara, looks like it's just you and me, he said with a chuckle."
        text = '"Well, Katara, looks like it\'s just you and me," he said.\n\nKaelen walked on.'
        self.assertEqual(_strip_copied_reference(text, (excerpt,)), "Kaelen walked on.")
        self.assertEqual(_strip_copied_reference(text, ()), text)

    def test_beats_follow_the_section_headings_that_describe_them(self):
        headings = ["Servant cleans storage rooms", "He discovers the forbidden text",
                    "Lyra the elven cultivator confronts him", "He performs the ritual"]
        beats = ["A servant cleans the storage rooms", "He discovers a sealed text", "He studies the text",
                 "He meets Lyra, an elven cultivator", "Lyra becomes an ally", "He performs a forbidden ritual"]
        split = [section_beats(beats, 4, order, headings) for order in range(4)]
        self.assertEqual(split, [beats[0:1], beats[1:3], beats[3:5], beats[5:]])

    def test_a_malformed_section_outline_is_ignored(self):
        base = {"target_word_count": 100, "required_beats": ["a"], "sections": ["b"]}
        self.assertEqual(ChapterContract(**base, section_outlines="nonsense").section_outlines, [])
        outlines = ChapterContract(**base, section_outlines=[{"end": "she leaves"}, "x"]).section_outlines
        self.assertEqual(section_outline(outlines, 0), {"end": "she leaves"})
        self.assertEqual(section_outline(outlines, 1), {})

    def test_a_replayed_paragraph_is_removed_even_when_slightly_reworded(self):
        first = '"These runes will amplify your connection to the dark energies," Lyra explained, her voice soft.'
        again = '"These runes will amplify your connection to dark energies," Lyra explained, her voice soft.'
        fresh = "Kaelen walked down the long stair and did not look back at the tower behind him."
        self.assertEqual(_strip_replayed(f"{again}\n\n{fresh}", [first]), fresh)

    def test_echoed_json_escapes_become_plain_text(self):
        echoed = 'She nodded.\\n\\n\\"Show me.\\"\\n\\nHe did.'
        self.assertEqual(_strip_stray_section_delimiters(echoed), 'She nodded.\n\n"Show me."\n\nHe did.')
        self.assertEqual(_strip_stray_section_delimiters('A path: C\\new.'), 'A path: C\\new.')

    def test_sanitize_banned_punctuation_keeps_cut_off_speech_and_stutters(self):
        self.assertEqual(
            _sanitize_banned_punctuation('"I didn\'t mean to—" He stopped. "I—I know."'),
            '"I didn\'t mean to..." He stopped. "I... I know."',
        )

    def test_sanitize_banned_punctuation_handles_leading_and_trailing_dashes(self):
        self.assertEqual(_sanitize_banned_punctuation("—and so it began"), "and so it began")
        self.assertEqual(_sanitize_banned_punctuation("and it ended—"), "and it ended")
        self.assertEqual(_sanitize_banned_punctuation("Plain text, no dashes."), "Plain text, no dashes.")

    def test_section_response_strips_a_stray_non_latin_script_glitch(self):
        # Production incident: a chapter's prose read "a third-order老家伙
        # with a stutter" -- a token-generation glitch inserting literal
        # Chinese characters mid-word into otherwise-English prose, with
        # nothing catching it.
        reply = _SectionResult(0, "Crossing", "He was a third-order老家伙 with a stutter.")
        data = _parse_section_response(reply, "section")
        self.assertEqual(data["text"], "He was a third-order with a stutter.")

    def test_strip_non_latin_script_handles_hiragana_and_hangul_too(self):
        self.assertEqual(_strip_non_latin_script("plain あいう text"), "plain text")
        self.assertEqual(_strip_non_latin_script("plain 가각 text"), "plain text")
        self.assertEqual(_strip_non_latin_script("Plain text, unaffected."), "Plain text, unaffected.")

    def test_section_response_strips_a_nested_leaked_response_template(self):
        # Production incident: a section's stored text began with a second,
        # nested copy of the response-format wrapper itself -- "ORDER: 4\n
        # HEADING: ...\nSUMMARY: ...\n===\nBEGIN SECTION TEXT===" -- literally
        # published mid-chapter, because the model echoed the template it
        # was told to wrap its own answer in a second time before actually
        # writing the prose.
        leaked = (
            "ORDER: 4\n"
            "HEADING: The consequences of Xanther's actions\n"
            "SUMMARY: Xanther ascends the Arbor Level.\n"
            "===\n"
            "BEGIN SECTION TEXT===\n"
            "The transport didn't dock gently."
        )
        reply = _SectionResult(0, "Crossing", leaked)
        data = _parse_section_response(reply, "section")
        self.assertEqual(data["text"], "The transport didn't dock gently.")
        self.assertNotIn("ORDER:", data["text"])
        self.assertNotIn("HEADING:", data["text"])

    def test_section_response_strips_leaked_header_with_no_begin_marker(self):
        # A second incident showed the same ORDER/HEADING/SUMMARY header
        # leaking with no "===BEGIN SECTION TEXT===" marker at all, straight
        # into a new paragraph -- the first fix required that marker, so it
        # missed this variant entirely and it published mid-chapter too.
        leaked = (
            "He bought a bowl of hot chaff-wine.\n\n"
            "ORDER: 3\n"
            "HEADING: The concept of cultivation and its implications\n"
            "SUMMARY: At dawn, Xanther watches Cereval collect tithes.\n\n"
            "The chaff-wine went down warm and sour."
        )
        reply = _SectionResult(0, "Crossing", leaked)
        data = _parse_section_response(reply, "section")
        self.assertNotIn("ORDER:", data["text"])
        self.assertNotIn("HEADING:", data["text"])
        self.assertNotIn("SUMMARY:", data["text"])
        self.assertEqual(
            data["text"],
            "He bought a bowl of hot chaff-wine.\n\nThe chaff-wine went down warm and sour.",
        )

    def test_section_response_rejects_text_missing_the_delimiters(self):
        with self.assertRaisesRegex(ValueError, "invalid section output"):
            _parse_section_response(_Result({"order": 0, "heading": "X", "text": "Y"}), "section")

    def test_missing_delimiters_are_salvaged_using_the_known_expected_slot(self):
        # Production incident: the model sometimes drops the ORDER/HEADING
        # preamble and replies with bare narrative prose, as if it treated
        # the metadata as private reasoning rather than part of the visible
        # answer. We already know deterministically which section this call
        # was for, so a substantial bare-prose reply should be salvaged
        # rather than failing the whole job.
        bare_prose = " ".join(f"word{i}" for i in range(30))
        result = _parse_section_response(
            type("RawResult", (), {"text": bare_prose})(),
            "section",
            fallback_order=4,
            fallback_heading="Ominous Portents",
        )

        self.assertEqual(result["order"], 4)
        self.assertEqual(result["heading"], "Ominous Portents")
        self.assertEqual(result["text"], bare_prose)

    def test_stray_echoed_delimiter_is_stripped_from_bare_prose_salvage(self):
        # Production incident: chapters 4 and 7 of story 1 published with a
        # literal "===END SECTION TEXT===" mid-sentence -- the writer model
        # echoed the prompt's own template delimiter into its narrative prose,
        # and the bare-prose salvage path (no ORDER/HEADING preamble at all)
        # used that raw text verbatim with no delimiter stripping.
        bare_prose = (
            " ".join(f"word{i}" for i in range(15))
            + " and the door creaked.\n\n===END SECTION TEXT===\n\n"
            + " ".join(f"more{i}" for i in range(15))
        )
        result = _parse_section_response(
            type("RawResult", (), {"text": bare_prose})(),
            "section",
            fallback_order=4,
            fallback_heading="Ominous Portents",
        )
        self.assertNotIn("SECTION TEXT", result["text"])
        self.assertIn("word0", result["text"])
        self.assertIn("more0", result["text"])

    def test_stray_echoed_delimiter_is_stripped_from_the_matched_section_body(self):
        dialogue = "He paused. ===END SECTION TEXT=== Then he kept walking anyway."
        reply = _SectionResult(0, "Crossing", dialogue, summary="ok")
        data = _parse_section_response(reply, "section")
        self.assertNotIn("SECTION TEXT", data["text"])

    def test_missing_delimiters_without_fallback_or_too_short_still_reject(self):
        bare_prose = " ".join(f"word{i}" for i in range(30))
        with self.assertRaisesRegex(ValueError, "invalid section output"):
            _parse_section_response(type("RawResult", (), {"text": bare_prose})(), "section")
        with self.assertRaisesRegex(ValueError, "invalid section output"):
            _parse_section_response(
                type("RawResult", (), {"text": "too short"})(),
                "section", fallback_order=0, fallback_heading="X",
            )

    def test_duplicated_long_passage_across_sections_is_flagged(self):
        repeated = "The obsidian gate groaned open as shadows curled around his boots like living smoke."
        sections = [
            SectionArtifact(order=0, heading="First", text=f"He paused at the threshold. {repeated} Then he stepped inside."),
            SectionArtifact(order=1, heading="Second", text=f"Hours later he returned. {repeated} Nothing had changed."),
        ]
        findings = _duplicated_passage_findings(sections)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "structure.duplicated_passage")
        self.assertEqual(findings[0].location, "Second")
        # Production incident: this was previously non-blocking, so chapters
        # published with a whole paragraph re-narrated verbatim in a later
        # section. It must force a revision like any other structural defect.
        self.assertTrue(findings[0].blocking)
        self.assertEqual(findings[0].severity, FindingSeverity.BLOCKING)

    def test_short_repeated_phrases_are_not_flagged(self):
        sections = [
            SectionArtifact(order=0, heading="First", text="Xanther smiled. He walked on."),
            SectionArtifact(order=1, heading="Second", text="Xanther smiled. The road was long."),
        ]
        self.assertEqual(_duplicated_passage_findings(sections), [])

    def test_duplicated_long_passage_within_the_same_section_is_flagged(self):
        # Production incident: the previous check only compared a sentence's
        # first-seen section against the current one, so two occurrences
        # inside the very same section never matched (first-seen == current)
        # and slipped through unflagged.
        repeated = "The obsidian gate groaned open as shadows curled around his boots like living smoke."
        sections = [
            SectionArtifact(
                order=0, heading="First",
                text=f"He paused at the threshold. {repeated} Then, later, he returned. {repeated} And he finally stepped inside.",
            ),
        ]
        findings = _duplicated_passage_findings(sections)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "structure.duplicated_passage")
        self.assertTrue(findings[0].blocking)

    def test_passage_duplicated_from_an_earlier_published_chapter_is_flagged(self):
        # Production incident: a restart's chapter 2 published with an entire
        # scene (the same dialogue, verbatim) copied from chapter 1, because
        # this check never compared new sections against already-published
        # chapter text at all -- only against sections within the same draft.
        repeated = "The obsidian gate groaned open as shadows curled around his boots like living smoke."
        prior_chapter = AcceptedChapter(1, 1, "Chapter One", "A summary.", f"Some setup happened. {repeated} The end.")
        sections = [
            SectionArtifact(order=0, heading="First", text=f"Much later, he stood there. {repeated} Nothing felt the same."),
        ]

        findings = _duplicated_passage_findings(sections, (prior_chapter,))

        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "structure.duplicated_passage")
        self.assertIn("chapter 1", findings[0].message)
        self.assertTrue(findings[0].blocking)

    def test_section_targets_split_evenly_with_remainder_assigned_earlier(self):
        self.assertEqual(_allocate_section_targets(1001, 3), [334, 334, 333])
        self.assertEqual(_allocate_section_targets(3, 3), [1, 1, 1])
        targets = _allocate_section_targets(6000, 12)
        self.assertEqual(sum(targets), 6000)
        self.assertEqual(targets, [500] * 12)

    def test_section_target_allocation_rejects_invalid_inputs(self):
        for target_word_count, section_count in (
            (0, 1), (-1, 1), (1, 0), (1, -1), (2, 3), (True, 1), (3, False),
            (3.5, 1), ("3", 1), (3, 1.5),
        ):
            with self.subTest(target_word_count=target_word_count, section_count=section_count):
                with self.assertRaises(ValueError):
                    _allocate_section_targets(target_word_count, section_count)

    def test_length_finding_is_canonical_and_emitted_once(self):
        findings = [
            ValidationFinding(
                severity=FindingSeverity.WARNING,
                category=FindingCategory.LENGTH,
                code="length.too_short",
                message="Model-provided alternate warning",
                location="somewhere else",
                blocking=False,
            )
        ]

        result = _ensure_single_length_finding(findings, [], "short chapter", 6000)

        self.assertEqual([item.code for item in result].count("length.below_target"), 1)
        self.assertEqual(
            next(item for item in result if item.code == "length.below_target").message,
            "The complete chapter is shorter than its target word count.",
        )

    def test_oversized_prose_is_trimmed_at_a_sentence_boundary_not_rejected(self):
        # Production incident (job 14): even with explicit target_words
        # guidance, the writer model still overshoots the cap often enough
        # to exhaust retries and fail the whole job over otherwise-good
        # prose. Real sentences (unlike the punctuation-free fixtures used
        # to test the hard-reject path) should be salvaged by trimming.
        cap = _section_word_cap(100)
        sentences = [f"Sentence number {i} has exactly seven words." for i in range(1, 60)]
        oversized_text = " ".join(sentences)
        self.assertGreater(len(oversized_text.split()), cap)

        trimmed = _trim_oversized_section_text({"text": oversized_text}, 100)

        self.assertLessEqual(len(trimmed["text"].split()), cap)
        self.assertTrue(trimmed["text"].endswith("."))
        self.assertIn("Sentence number 1 has exactly seven words.", trimmed["text"])

    def test_revision_hook_guidance_forbids_ending_hooks_on_non_final_sections(self):
        # Production incident (job 86): a revision loop spent its full,
        # just-doubled budget unable to clear a duplicated-passage finding
        # because the writer model kept closing non-final sections with the
        # identical templated "forward-looking hook" sentence -- revising
        # away one occurrence just let the tic recur in whichever section
        # got revised next.
        guidance = _revision_hook_guidance(0, 3)
        self.assertIn("not the chapter's final section", guidance)
        self.assertIn("walked through it like a shadow with a plan", guidance)

    def test_revision_hook_guidance_is_empty_for_the_actual_final_section(self):
        self.assertEqual(_revision_hook_guidance(2, 3), "")

    def test_trim_preserves_paragraph_breaks_instead_of_collapsing_to_one_line(self):
        # Production incident: splitting on sentence boundaries and
        # rejoining with " ".join also matches (and collapses) blank-line
        # paragraph breaks, since \s+ matches \n\n too -- a salvaged section
        # was published as one run-on paragraph regardless of how many
        # paragraphs the model actually wrote.
        cap = _section_word_cap(100)
        para_one = " ".join(f"One sentence {i} has five words." for i in range(1, 40))
        para_two = " ".join(f"Two sentence {i} has five words." for i in range(1, 40))
        para_three = " ".join(f"Three sentence {i} has five words." for i in range(1, 40))
        oversized_text = "\n\n".join([para_one, para_two, para_three])
        self.assertGreater(len(oversized_text.split()), cap)

        trimmed = _trim_oversized_section_text({"text": oversized_text}, 100)

        self.assertLessEqual(len(trimmed["text"].split()), cap)
        self.assertIn("\n\n", trimmed["text"])
        self.assertTrue(trimmed["text"].startswith(para_one))

    def test_trim_is_a_noop_when_already_within_the_cap(self):
        data = {"text": "A short section that easily fits."}

        self.assertEqual(_trim_oversized_section_text(data, 100), data)

    def test_moderate_overshoot_is_not_flagged_so_validation_does_not_overdo_it(self):
        # 20% over target is ordinary creative variance, not a defect worth
        # blocking on -- only a clear runaway overshoot should trigger this.
        sections = [SectionArtifact(order=0, heading="Only", text="word " * 1200)]

        self.assertIsNone(_length_overshoot_finding(sections, "word " * 1200, 1000))

    def test_significant_overshoot_is_blocking_and_targets_the_longest_section(self):
        sections = [
            SectionArtifact(order=0, heading="Short", text="word " * 400),
            SectionArtifact(order=1, heading="Long", text="word " * 1200),
        ]
        text = "word " * 1600

        finding = _length_overshoot_finding(sections, text, 1000)

        self.assertIsNotNone(finding)
        self.assertTrue(finding.blocking)
        self.assertEqual(finding.location, "Long")

    def test_length_findings_are_removed_when_candidate_meets_target(self):
        finding = ValidationFinding(
            severity=FindingSeverity.WARNING,
            category=FindingCategory.LENGTH,
            code="length.too_short",
            message="Model-provided inaccurate warning",
            blocking=False,
        )

        result = _ensure_single_length_finding([finding], [], "one two three", 3)

        self.assertEqual(result, [])

    def test_revalidation_sections_are_rebuilt_from_edited_candidate_text(self):
        contract = type("Contract", (), {"sections": ["Opening", "Decision"]})()
        sections = _sections_from_candidate(
            contract,
            "Opening\nThe opening changed.\n\nDecision\nThey chose the eastern road.",
        )
        self.assertEqual([section.text for section in sections], [
            "The opening changed.",
            "They chose the eastern road.",
        ])
        missing = _sections_from_candidate(contract, "Opening\nA new opening.")
        self.assertIn("missing", missing[1].text)

    async def test_proofread_suggestion_is_merged_as_non_blocking_info_finding(self):
        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing", "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"], "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 4, "required_beats": ["reach the pass"],
                    "sections": ["Crossing"], "continuity_constraints": [],
                })
            if role == "writer":
                return _SectionResult(0, "Crossing", "They reach the pass.")
            if role == "proofreader":
                return _Result({"issues": [{"message": "Repeated word: 'the the'.", "location": "Crossing"}]})
            if role == "analysis":
                return _Result({"findings": [], "summary": "The travelers reached the pass."})

        async def persist(name, value):
            pass

        result = await run_generation_pipeline(
            _context(), invoke=invoke, persist=persist,
            max_sections=4, section_target_words=100, writer_output_tokens=256,
        )

        proofread = [f for f in result.validation.findings if f.code == "proofread.suggestion"]
        self.assertEqual(len(proofread), 1)
        self.assertEqual(proofread[0].severity, FindingSeverity.INFO)
        self.assertFalse(proofread[0].blocking)
        self.assertTrue(result.validation.passed)  # an info-only finding never blocks publication

    async def test_proofreader_failure_does_not_fail_the_job(self):
        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing", "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"], "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 4, "required_beats": ["reach the pass"],
                    "sections": ["Crossing"], "continuity_constraints": [],
                })
            if role == "writer":
                return _SectionResult(0, "Crossing", "They reach the pass.")
            if role == "proofreader":
                raise RuntimeError("provider unavailable")
            if role == "analysis":
                return _Result({"findings": [], "summary": "The travelers reached the pass."})

        async def persist(name, value):
            pass

        result = await run_generation_pipeline(
            _context(), invoke=invoke, persist=persist,
            max_sections=4, section_target_words=100, writer_output_tokens=256,
        )

        self.assertTrue(result.validation.passed)
        self.assertEqual(
            [f for f in result.validation.findings if f.code == "proofread.suggestion"], []
        )

    async def test_malformed_summarize_response_falls_back_instead_of_losing_the_chapter(self):
        # Production incident: the summarize stage's own JSON-parse call had
        # no retry at all, unlike every other stage's _stage() call -- one
        # malformed response destroyed an entire chapter that had already
        # passed validation and spent its revision budget getting there.
        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing", "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"], "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 4, "required_beats": ["reach the pass"],
                    "sections": ["Crossing"], "continuity_constraints": [],
                })
            if role == "writer":
                return _SectionResult(0, "Crossing", "They reach the pass.")
            if role == "analysis" and "summarize only" in user_prompt.lower():
                # Malformed on every attempt: an extra field the strict
                # ChapterSummary schema forbids.
                return _Result({"summary": "irrelevant", "extra_field": "not allowed"})
            if role == "analysis":
                return _Result({"findings": [], "summary": "The travelers reached the pass."})

        async def persist(name, value):
            pass

        result = await run_generation_pipeline(
            _context(), invoke=invoke, persist=persist,
            max_sections=4, section_target_words=100, writer_output_tokens=256,
        )

        self.assertTrue(result.validation.passed)
        self.assertEqual(result.summary, "The travelers reached the pass.")

    async def test_empty_history_plan_contract_sections_and_validation_are_ordered(self):
        transport = _Transport(contract_target=20)
        saved = []
        saved_artifacts = {}

        async def persist(name, value):
            saved.append(name)
            saved_artifacts[name] = value

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            return await transport.complete(
                role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )

        result = await run_generation_pipeline(
            _context(),
            invoke=invoke,
            persist=persist,
            max_sections=4,
            section_target_words=100,
            writer_output_tokens=256,
        )

        self.assertEqual(transport.roles, ["brain", "brain", "writer", "analysis", "analysis", "proofreader", "analysis", "analysis"])
        self.assertEqual(saved[:3], ["plan", "contract", "sections"])
        self.assertIn("saved chapter target is 5 words", transport.plan_prompt or "")
        self.assertIn("target_word_count to exactly this value", transport.contract_prompt or "")
        self.assertIn("exactly 4 sections", transport.contract_prompt or "")
        self.assertEqual(result.contract.target_word_count, 5)
        self.assertEqual(saved_artifacts["contract"]["target_word_count"], 5)
        self.assertEqual(result.status, "published")
        self.assertFalse(result.validation.findings)
        self.assertIn("They reach the distant pass.", result.current_text)
        # Regression: section headings were being prepended into the
        # reader-facing chapter text at every section boundary (e.g. a
        # contract heading like "Crossing" showing up as a stray line of
        # prose). Headings are internal bookkeeping only; readers must
        # never see them.
        self.assertNotIn("Crossing", result.current_text)

    async def test_writer_prompts_use_contract_target_allocation(self):
        transport = _Transport(contract_target=1001, contract_sections=["First", "Second", "Third"])

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            return await transport.complete(
                role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )

        result = await run_generation_pipeline(
            replace(_context(), specification={"target_chapter_words": 1001}),
            invoke=invoke,
            persist=lambda *_: _noop(),
            max_sections=4,
            section_target_words=77,
            writer_output_tokens=256,
        )

        self.assertEqual(
            [_section_target_from_prompt(prompt) for prompt in transport.writer_prompts],
            [334, 334, 333],
        )
        self.assertIn(
            "length.below_target",
            [item.code for item in (result.validation.findings or [])],
        )
        self.assertEqual(
            [item.code for item in (result.validation.findings or [])].count("length.below_target"),
            1,
        )
        # A below-target chapter is a soft finding, not a hard blocker (see
        # pipeline._HARD_BLOCKING_CODES): it's recorded but no longer
        # prevents publication once the bounded revision budget is done.
        self.assertEqual(result.status, "published")

    async def test_resumed_sections_keep_contract_allocation_by_original_order(self):
        transport = _Transport(contract_target=1001, contract_sections=["First", "Second", "Third"])

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            return await transport.complete(
                role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )

        await run_generation_pipeline(
            replace(_context(), specification={"target_chapter_words": 1001}),
            invoke=invoke,
            persist=lambda *_: _noop(),
            max_sections=4,
            section_target_words=77,
            writer_output_tokens=256,
            resume_artifacts={
                "plan": {
                    "title": "The Crossing",
                    "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"],
                    "developments": [],
                },
                "contract": {
                    "target_word_count": 1001,
                    "required_beats": ["reach the pass"],
                    "sections": ["First", "Second", "Third"],
                    "continuity_constraints": [],
                },
                "sections": [{"order": 0, "heading": "First", "text": "Already written."}],
            },
        )

        self.assertEqual(
            [_section_target_from_prompt(prompt) for prompt in transport.writer_prompts],
            [334, 333],
        )

    async def test_oversized_resumed_section_fails_before_acceptance(self):
        oversized_text = "reach the pass " + "word " * 250

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            return await _Transport().complete(
                role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )

        saved_sections = []

        async def persist(name, value):
            if name == "sections":
                saved_sections.append(value)

        with self.assertRaisesRegex(ValueError, "section word limit exceeded") as error:
            await run_generation_pipeline(
                replace(_context(), specification={"target_chapter_words": 1}),
                invoke=invoke,
                persist=persist,
                max_sections=4,
                section_target_words=100,
                writer_output_tokens=256,
                resume_artifacts={
                    "plan": {
                        "title": "The Crossing",
                        "premise": "The travelers cross the pass.",
                        "objectives": ["Reach the pass"],
                        "developments": [],
                    },
                    "contract": {
                        "target_word_count": 1,
                        "required_beats": ["reach the pass"],
                        "sections": ["Crossing"],
                        "continuity_constraints": [],
                    },
                    "sections": [{
                        "order": 0,
                        "heading": "Crossing",
                        "text": oversized_text,
                    }],
                },
            )

        self.assertNotIn(oversized_text, str(error.exception))
        self.assertEqual(saved_sections, [])

    def test_incomplete_ending_is_flagged_only_when_text_lacks_terminal_punctuation(self):
        self.assertIsNone(_incomplete_ending_finding("A complete sentence."))
        self.assertIsNone(_incomplete_ending_finding('He said, "stop!"'))
        finding = _incomplete_ending_finding("It trailed off mid")
        self.assertIsNotNone(finding)
        self.assertTrue(finding.blocking)
        self.assertEqual(finding.code, "structure.incomplete_ending")

    def test_incomplete_ending_finding_targets_the_last_section_not_the_first(self):
        # Production incident: this finding never carried a location, so
        # _revision_targets fell back to sections[0] -- every revision
        # round aimed at an incomplete ending edited the chapter's FIRST
        # section instead of the actual last one where the cutoff lives,
        # and the real defect survived all 4 rounds untouched.
        contract = ChapterContract(target_word_count=10, required_beats=["A beat"], sections=["First", "Last"])
        sections = [
            SectionArtifact(order=0, heading="First", text="A complete sentence."),
            SectionArtifact(order=1, heading="Last", text="It trailed off mid"),
        ]
        analysis = ChapterAnalysis(findings=[], summary="ok")

        findings = _local_findings(
            _context(), contract, sections, "A complete sentence.\n\nIt trailed off mid", analysis
        )

        matches = [f for f in findings if f.code == "structure.incomplete_ending"]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].location, "Last")
        targets = _revision_targets(sections, matches)
        self.assertEqual([s.heading for s in targets], ["Last"])

    def test_revision_targets_defaults_incomplete_ending_to_last_section_even_unlocated(self):
        # Defense in depth: the model's own free-form report of the same
        # defect might not set a location (or might set one that doesn't
        # match any section heading) -- either way, an incomplete ending
        # is unambiguously about the chapter's last section, never the
        # generic sections[0] fallback used for a purely chapter-wide issue.
        sections = [
            SectionArtifact(order=0, heading="First", text="Text one."),
            SectionArtifact(order=1, heading="Last", text="Text two."),
        ]
        unlocated = ValidationFinding(
            severity=FindingSeverity.BLOCKING,
            category=FindingCategory.STRUCTURE,
            code="structure.incomplete_ending",
            message="The chapter text ends without a complete sentence.",
            blocking=True,
        )
        self.assertEqual([s.heading for s in _revision_targets(sections, [unlocated])], ["Last"])

    def test_em_dash_is_flagged_regardless_of_model_compliance(self):
        # Production incident: PROSE_STYLE_RULES explicitly bans em dashes
        # and double hyphens, but that's pure instruction-following with no
        # mechanical backstop, and a real chapter used one anyway.
        self.assertIsNone(_em_dash_finding("A plain sentence, with commas."))
        finding = _em_dash_finding("He turned—and slipped.")
        self.assertIsNotNone(finding)
        self.assertTrue(finding.blocking)
        self.assertEqual(finding.code, "output.em_dash_punctuation")
        finding = _em_dash_finding("Then--with a grind--it gave.")
        self.assertIsNotNone(finding)
        self.assertEqual(finding.code, "output.em_dash_punctuation")

    def test_missing_dialogue_quotes_is_flagged_only_when_clearly_a_defect(self):
        # Production incident: a full chapter had zero quotation marks
        # despite being written almost entirely in dialogue, rendering
        # every spoken line indistinguishable from narration.
        dialogue_heavy = (
            (
                "Xanther said hello to the guard. The guard asked what he wanted. "
                "Xanther replied that he wanted passage. The guard shouted for backup. "
            )
            * 25
        )
        self.assertGreaterEqual(len(dialogue_heavy), 3000)
        finding = _missing_dialogue_quotes_finding(dialogue_heavy)
        self.assertIsNotNone(finding)
        self.assertTrue(finding.blocking)
        self.assertEqual(finding.code, "output.missing_dialogue_quotes")
        # A short chapter never triggers it, regardless of content.
        self.assertIsNone(_missing_dialogue_quotes_finding("Xanther said hello."))
        # A long chapter that actually has quotes is never flagged.
        quoted = dialogue_heavy.replace("hello", '"hello"')
        self.assertIsNone(_missing_dialogue_quotes_finding(quoted))
        # A long chapter with little to no dialogue attribution (pure
        # description) is never flagged even without quotes.
        self.assertIsNone(_missing_dialogue_quotes_finding("word " * 1000))

    def test_missing_quotes_is_checked_per_section_not_whole_chapter(self):
        # Production incident: one section of a real chapter had no
        # quotation marks while the chapter's other sections did, so a
        # whole-text check (the chapter as a whole still contains quote
        # characters) would never have caught it.
        unquoted_dialogue = (
            (
                "Xanther said hello to the guard. The guard asked what he wanted. "
                "Xanther replied that he wanted passage. The guard shouted for backup. "
            )
            * 25
        )
        contract = ChapterContract(
            target_word_count=10,
            required_beats=["A beat"],
            sections=["Quoted", "Unquoted"],
        )
        sections = [
            SectionArtifact(order=0, heading="Quoted", text='Xanther said, "Hello there." ' * 5),
            SectionArtifact(order=1, heading="Unquoted", text=unquoted_dialogue),
        ]
        analysis = ChapterAnalysis(findings=[], summary="ok")

        findings = _local_findings(_context(), contract, sections, "\n\n".join(s.text for s in sections), analysis)

        matches = [f for f in findings if f.code == "output.missing_dialogue_quotes"]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].location, "Unquoted")

    def test_hard_blocking_codes_cover_only_genuine_dealbreakers(self):
        # The user's own bar: readable and enjoyable, not perfect. Only a
        # deterministic, code-controlled dealbreaker stays blocking once the
        # bounded revision budget is spent; everything else -- a missed
        # beat, an over-length chapter, the model's own subjective severity
        # calls -- is let through rather than stalling an unattended run.
        self.assertEqual(
            _HARD_BLOCKING_CODES,
            {
                "output.empty_chapter",
                "output.em_dash_punctuation",
                "structure.empty_section",
                "structure.incomplete_ending",
                "structure.duplicated_passage",
                "extraction.unresolved_reference",
            },
        )
        self.assertNotIn("length.significantly_over_target", _HARD_BLOCKING_CODES)
        self.assertNotIn("length.below_target", _HARD_BLOCKING_CODES)
        self.assertNotIn("contract.beat_missing_1", _HARD_BLOCKING_CODES)

    def test_abstractly_phrased_beat_shown_not_told_is_not_flagged_missing(self):
        # Production incident (job 68): a contract's beat described its own
        # narrative intent in abstract, literary vocabulary ("humble
        # beginnings", "initial insignificance", "naive routines"), and the
        # section that dramatized exactly that idea -- a starving scavenger
        # counting coins in a condemned storage unit -- shared almost none
        # of those literal words with it, because good "show don't tell"
        # prose depicts a feeling instead of naming it. At the old 0.6
        # word-overlap threshold this was blocked as a missing beat on
        # every revision round, for a beat that was never actually missing.
        contract = ChapterContract(
            target_word_count=100,
            required_beats=[
                "Xanther's humble beginnings: his initial insignificance and "
                "naive routines in a bleak, isolated setting."
            ],
            sections=["Humble Beginnings"],
        )
        sections = [
            SectionArtifact(
                order=0,
                heading="Humble Beginnings",
                text=(
                    "Xanther sat on the floor of a condemned storage unit, counting "
                    "coins. He had not eaten in two days. No one on the station "
                    "ever looked at him twice."
                ),
            )
        ]
        analysis = ChapterAnalysis(findings=[], summary="ok")

        findings = _local_findings(_context(), contract, sections, sections[0].text, analysis)

        codes = [item.code for item in findings]
        self.assertNotIn("contract.beat_missing_1", codes)

    async def test_a_missed_beat_and_overlength_no_longer_block_after_revision_is_exhausted(self):
        # Both rounds of revision are used up without resolving either
        # issue (the mock never changes anything); the chapter should still
        # be allowed through since neither is a hard dealbreaker.
        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing", "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"], "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 6, "required_beats": ["a beat that never appears"],
                    "sections": ["Crossing"], "continuity_constraints": [],
                })
            if role == "reviser" and "Revise only" in system_prompt:
                return _SectionResult(0, "Crossing", "word " * 20 + "done.")
            if role == "writer":
                return _SectionResult(0, "Crossing", "word " * 20 + "done.")
            if role == "analysis" and "Validate contract coverage" in user_prompt:
                return _Result({"findings": [], "summary": "Looks fine to the model."})
            if role == "analysis":
                return _Result({"summary": "Chapter summary."})

        result = await run_generation_pipeline(
            replace(_context(), specification={"target_chapter_words": 6}),
            invoke=invoke,
            persist=lambda *_: _noop(),
            max_sections=4,
            section_target_words=100,
            writer_output_tokens=256,
            max_revisions_per_stage=2,
        )

        codes = [item.code for item in result.validation.findings]
        self.assertIn("contract.beat_missing_1", codes)
        self.assertIn("length.significantly_over_target", codes)
        self.assertTrue(result.validation.passed)
        self.assertEqual(result.status, "published")

    async def test_revision_budget_above_two_is_not_silently_clamped_back_down(self):
        # Production incident: run_generation_pipeline hardcoded
        # `min(max(max_revisions_per_stage, 0), 2)` from before
        # OPENROUTER_MAX_REVISIONS_PER_STAGE's default was raised from 2 to
        # 4, silently capping every job back down to 2 revision rounds no
        # matter what the caller (or config) actually requested.
        revise_attempts = 0

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            nonlocal revise_attempts
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing", "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"], "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 6, "required_beats": ["a beat that never appears"],
                    "sections": ["Crossing"], "continuity_constraints": [],
                })
            if role == "reviser" and "Revise only" in system_prompt:
                revise_attempts += 1
                return _SectionResult(0, "Crossing", "word " * 20 + "done.")
            if role == "writer":
                return _SectionResult(0, "Crossing", "word " * 20 + "done.")
            if role == "analysis" and "Validate contract coverage" in user_prompt:
                return _Result({"findings": [], "summary": "Looks fine to the model."})
            if role == "analysis":
                return _Result({"summary": "Chapter summary."})

        await run_generation_pipeline(
            replace(_context(), specification={"target_chapter_words": 6}),
            invoke=invoke,
            persist=lambda *_: _noop(),
            max_sections=4,
            section_target_words=100,
            writer_output_tokens=256,
            max_revisions_per_stage=4,
        )

        self.assertEqual(revise_attempts, 4)

    async def test_one_revision_round_fixes_every_blocked_section_not_just_one(self):
        # The bounded revision budget (max_revisions_per_stage rounds) should
        # be spent covering as many distinct blocking findings as possible
        # per round, not resolving only the first match while a second
        # section with its own blocker sits untouched until (or past) the
        # next round.
        analysis_calls = 0
        revised_orders: list[int] = []

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            nonlocal analysis_calls
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing",
                    "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"],
                    "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 40,
                    "required_beats": ["reach the pass"],
                    "sections": ["First", "Second"],
                    "continuity_constraints": [],
                })
            if role == "reviser" and "Revise only" in system_prompt:
                payload = json.loads(user_prompt.split("<section_text_to_revise>")[0])
                self.assertIn("<section_text_to_revise>", user_prompt)
                order = payload["section"]["order"]
                heading = payload["section"]["heading"]
                revised_orders.append(order)
                return _SectionResult(order, heading, "Fixed text: reach the pass at last.")
            if role == "writer":
                payload = _section_from_prompt(user_prompt)
                return _SectionResult(payload["order"], payload["heading"], "Original text here.")
            if role == "analysis" and "Validate contract coverage" in user_prompt:
                analysis_calls += 1
                if analysis_calls == 1:
                    return _Result({
                        "findings": [
                            {
                                "severity": "blocking", "category": "continuity",
                                "code": "continuity.first_issue", "message": "First needs a fix.",
                                "location": "First", "blocking": True,
                            },
                            {
                                "severity": "blocking", "category": "continuity",
                                "code": "continuity.second_issue", "message": "Second needs a fix.",
                                "location": "Second", "blocking": True,
                            },
                        ],
                        "summary": "Two issues found.",
                    })
                return _Result({"findings": [], "summary": "Both issues resolved."})
            if role == "analysis":
                return _Result({"summary": "Chapter summary."})

        async def persist(name, value):
            pass

        result = await run_generation_pipeline(
            replace(_context(), specification={"target_chapter_words": 40}),
            invoke=invoke,
            persist=persist,
            max_sections=4,
            section_target_words=100,
            writer_output_tokens=256,
            max_revisions_per_stage=2,
        )

        self.assertEqual(analysis_calls, 2)
        self.assertEqual(sorted(revised_orders), [0, 1])
        self.assertEqual(result.sections[0].text, "Fixed text: reach the pass at last.")
        self.assertEqual(result.sections[1].text, "Fixed text: reach the pass at last.")

    async def test_oversized_revised_section_fails_before_replacing_or_persisting(self):
        oversized_text = "private revised story text " * 84
        persisted_sections = []
        revision_calls = 0

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            nonlocal revision_calls
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing",
                    "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"],
                    "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 1,
                    "required_beats": ["reach the pass"],
                    "sections": ["Crossing"],
                    "continuity_constraints": [],
                })
            if role == "reviser" and "Revise only" in system_prompt:
                revision_calls += 1
                return _SectionResult(0, "Crossing", oversized_text)
            if role == "writer":
                return _SectionResult(0, "Crossing", "They reach the pass.")
            if role == "analysis":
                return _Result({
                    "findings": [{
                        "severity": "blocking",
                        "category": "continuity",
                        "code": "continuity.test_blocker",
                        "message": "A factual issue needs revision.",
                        "location": "Crossing",
                        "blocking": True,
                    }],
                    "summary": "A factual issue needs revision.",
                })

        async def persist(name, value):
            if name == "sections":
                persisted_sections.append(value)

        with self.assertRaisesRegex(ValueError, "section word limit exceeded") as error:
            await run_generation_pipeline(
                replace(_context(), specification={"target_chapter_words": 1}),
                invoke=invoke,
                persist=persist,
                max_sections=4,
                section_target_words=100,
                writer_output_tokens=256,
            )

        self.assertNotIn(oversized_text, str(error.exception))
        self.assertEqual(revision_calls, 2)  # one retry on validation failure before giving up
        self.assertEqual(len(persisted_sections), 1)
        self.assertEqual(persisted_sections[0][0]["text"], "They reach the pass.")

    async def test_section_with_wrong_order_but_matching_heading_is_corrected_without_retry(self):
        # Production incident (jobs 3-5): the writer model reliably echoed the
        # right heading/prose but mislabeled ORDER, and repeated the identical
        # mistake on every retry since the prompt never changes between
        # attempts -- burning the whole writer budget on an unrecoverable
        # retry loop. A matching heading is corroborating evidence the order
        # label was just a slip, so it should be corrected in place instead.
        write_attempts = 0

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            nonlocal write_attempts
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing",
                    "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"],
                    "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 4,
                    "required_beats": ["reach the pass"],
                    "sections": ["Crossing"],
                    "continuity_constraints": [],
                })
            if role == "writer":
                write_attempts += 1
                # The model miscounts its own position but gets the heading right.
                return _SectionResult(1, "Crossing", "They reach the pass.")
            if role == "analysis":
                return _Result({"findings": [], "summary": "The travelers reached the pass."})

        async def persist(name, value):
            pass

        result = await run_generation_pipeline(
            replace(_context(), specification={"target_chapter_words": 4}),
            invoke=invoke,
            persist=persist,
            max_sections=4,
            section_target_words=100,
            writer_output_tokens=256,
        )

        self.assertEqual(write_attempts, 1)
        self.assertEqual(result.sections[0].order, 0)

    async def test_section_with_wrong_order_and_mismatched_heading_still_fails(self):
        # Without a matching heading to corroborate it, a wrong order is a
        # genuine structural problem (e.g. stale/hallucinated content) and
        # must still be rejected rather than silently accepted.
        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            if role == "brain" and "chapter contract" not in user_prompt.lower():
                return _Result({
                    "title": "The Crossing",
                    "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"],
                    "developments": [],
                })
            if role == "brain":
                return _Result({
                    "target_word_count": 4,
                    "required_beats": ["reach the pass"],
                    "sections": ["Crossing"],
                    "continuity_constraints": [],
                })
            if role == "writer":
                return _SectionResult(1, "A Different Heading", "They reach the pass.")
            if role == "analysis":
                return _Result({"findings": [], "summary": "The travelers reached the pass."})

        async def persist(name, value):
            pass

        with self.assertRaises(ValueError):
            await run_generation_pipeline(
                replace(_context(), specification={"target_chapter_words": 4}),
                invoke=invoke,
                persist=persist,
                max_sections=4,
                section_target_words=100,
                writer_output_tokens=256,
            )

    async def test_section_output_limit_uses_allocated_target_not_global_setting(self):
        transport = _Transport(contract_target=1001, contract_sections=["First", "Second", "Third"])

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            if role == "writer":
                return _SectionResult(0, "First", "word " * 700)
            return await transport.complete(
                role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )

        with self.assertRaisesRegex(ValueError, "section word limit exceeded"):
            await run_generation_pipeline(
                replace(_context(), specification={"target_chapter_words": 1001}),
                invoke=invoke,
                persist=lambda *_: _noop(),
                max_sections=4,
                section_target_words=1000,
                writer_output_tokens=256,
            )

    async def test_resumed_contract_is_normalized_and_persisted_without_brain_call(self):
        transport = _Transport(contract_target=20)
        saved_artifacts = {}

        async def persist(name, value):
            saved_artifacts[name] = value

        async def invoke(role, *, system_prompt, user_prompt, max_tokens):
            return await transport.complete(
                role,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
            )

        result = await run_generation_pipeline(
            replace(_context(), specification={"target_chapter_words": None}),
            invoke=invoke,
            persist=persist,
            max_sections=4,
            section_target_words=100,
            writer_output_tokens=256,
            resume_artifacts={
                "plan": {
                    "title": "The Crossing",
                    "premise": "The travelers cross the pass.",
                    "objectives": ["Reach the pass"],
                    "developments": [],
                },
                "contract": {
                    "target_word_count": 20,
                    "required_beats": ["reach the pass"],
                    "sections": ["Crossing"],
                    "continuity_constraints": [],
                    "changes_to_validate": [],
                },
            },
        )

        self.assertEqual(result.contract.target_word_count, 4000)
        self.assertEqual(saved_artifacts["contract"]["target_word_count"], 4000)
        self.assertNotIn("brain", transport.roles)

    async def test_malformed_stage_output_raises_a_typed_safe_error(self):
        async def invalid(*_args, **_kwargs):
            return _Result({"hidden_reasoning": "not an accepted plan"})

        with self.assertRaisesRegex(ValueError, "invalid plan output"):
            await run_generation_pipeline(
                _context(),
                invoke=invalid,
                persist=lambda *_: _noop(),
                max_sections=4,
                section_target_words=100,
                writer_output_tokens=256,
            )


async def _noop():
    return None


def _section_target_from_prompt(prompt):
    match = re.search(r'"target_words":(\d+)', prompt)
    if match is None:
        raise AssertionError("writer prompt did not contain a section target")
    return int(match.group(1))


def _section_from_prompt(prompt):
    match = re.search(r"<stage_artifacts>\n(.*?)\n</stage_artifacts>", prompt, re.DOTALL)
    if match is None:
        raise AssertionError("writer prompt did not contain stage artifacts")
    return json.loads(match.group(1).splitlines()[-1])["section"]


if __name__ == "__main__":
    unittest.main()
