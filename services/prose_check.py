"""Free, local checks for repetitive or generic prose (after Writingway's text analysis)."""

from __future__ import annotations

from collections import Counter
import re

_STOCK_PHRASES = (
    "a testament to", "sent shivers", "shiver down", "breath hitched", "breath caught",
    "barely above a whisper", "a mix of", "a mixture of", "couldn't help but",
    "could not help but", "little did", "the air was thick", "hung in the air",
    "a dance of", "tapestry", "palpable", "ministrations", "a wicked grin",
    "eyes widened", "heart pounded", "let out a breath", "knuckles turned white",
    "something else entirely", "for what felt like", "heart pounding", "pounding in his chest",
    "pounding in her chest", "despite the turmoil", "only the beginning", "mind racing",
    "mind reeling", "blood running cold", "weighed his options", "butterflies in",
)
_COMMON = frozenset(
    "the and but for with his her their its she they that this into from was were are "
    "been has have had not than then now still more who which while when over through "
    "just only even also back down out about like would could there them him you your "
    "what said one all off before after again".split()
)
_LONG_SENTENCE_WORDS = 35


def check_prose(text: str) -> dict:
    flat = text.replace("’", "'")
    lowered = flat.casefold()
    words = re.findall(r"[a-z']+", lowered)
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])[\"”']?\s+", flat) if part.strip()]
    openers = Counter(
        " ".join(sentence.lstrip("\"“'").split()[:2]).casefold()
        for sentence in sentences
        if len(sentence.split()) > 2
    )
    frequent = Counter(word for word in words if len(word) > 3 and word not in _COMMON)
    threshold = max(4, len(words) // 200)
    return {
        "words": len(words),
        "average_sentence_words": round(len(words) / len(sentences), 1) if sentences else 0,
        "stock_phrases": {phrase: lowered.count(phrase) for phrase in _STOCK_PHRASES if phrase in lowered},
        "overused_words": {word: count for word, count in frequent.most_common(8) if count >= threshold},
        "repeated_openers": {opener: count for opener, count in openers.most_common(5) if count >= 3},
        "long_sentences": [s for s in sentences if len(s.split()) > _LONG_SENTENCE_WORDS][:5],
        "ly_adverbs_per_1000_words": round(
            1000 * sum(w.endswith("ly") and len(w) > 4 for w in words) / len(words), 1
        ) if words else 0,
        "em_dashes": text.count("—"),
    }
