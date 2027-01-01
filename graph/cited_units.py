"""Cut a section into cited units: the text each citation marker vouches for.

CONCEPT: capped-revise-loop, decision 1 (D-77). P-04 ends every factual
sentence with a marker naming its finding, [Q2-F1], so the markers are
reliable places to cut, where full stops are not ("Inc.", "$1.2", "U.S.").
The text up to and including a marker is one cited unit: numbered within its
section, with the marker removed and its finding ids kept beside it. The
model that splits units into claims (P-07) sees only the numbers and the
text; code alone knows which finding each unit cites (rule G-5).

Text after the last marker, or a section with no marker, is uncited: it is
split into sentences, and each becomes a claim with no finding, failed as
"no citation" without a model call (FR-VER-04). An uncited sentence sitting
between two cited ones is part of the next unit, so it is checked against
that unit's passage and fails there if the passage does not state it.

Pure code: no model, no I/O.
"""

import re
from dataclasses import dataclass, field

from graph.nodes.writer import MARKER_PATTERN

# Punctuation written after a marker ("... revenue [Q2-F1].") still ends the
# unit's sentence, so it moves into the unit when the marker is removed.
TRAILING_PUNCTUATION = re.compile(r"[.!?;:]+")
# Where uncited text is split into sentences: after ., !, or ? and a space.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# A piece of text with no letter or digit (a stray full stop) is not a claim.
HAS_WORDS = re.compile(r"[^\W_]")
# Pure gap disclosure requested by P-06 when gathered findings lack an item (F-7).
GAP_DISCLOSURE_PATTERN = re.compile(r"^the research did not find [^.;!\n]+[.!]?$", re.IGNORECASE)
GAP_DISCLOSURE_CONTINUATION = re.compile(
    r"(?:,\s*(?:and|but|or|so|yet|while|though|although|however)\b"
    r"|\b(?:but|however|although|while|yet|whereas)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CitedUnit:
    """One stretch of a section and the findings its marker cites."""

    number: int  # from 1, within its section; the number P-07 gives back
    text: str  # the text with its marker removed
    finding_ids: tuple[str, ...]  # one id, or two when the marker cites two (D-78)
    # Where the unit ends in the section text: after its marker and any
    # punctuation after it. The brief puts a claim's "unverified" label here
    # (D-86). Not compared: two units are the same unit whatever the offset.
    end: int = field(default=0, compare=False)


@dataclass(frozen=True)
class CutSection:
    """A section cut at its markers: its cited units, then its uncited sentences."""

    units: list[CitedUnit]
    uncited_sentences: list[str]


def ids_in_marker(marker_body: str) -> tuple[str, ...]:
    """The finding ids in one marker's brackets, in order, each once."""
    return tuple(dict.fromkeys(part.strip() for part in marker_body.split(",") if part.strip()))


def is_pure_gap_disclosure(sentence: str) -> bool:
    """True only for standalone gap disclosures, never sentences adding a joined claim."""
    return bool(GAP_DISCLOSURE_PATTERN.match(sentence)) and not bool(
        GAP_DISCLOSURE_CONTINUATION.search(sentence)
    )


def uncited_sentences_in(text: str) -> list[str]:
    """The sentences of uncited text, leaving out stray punctuation and pure gap disclosures."""
    return [
        sentence.strip()
        for sentence in SENTENCE_END.split(text.strip())
        if HAS_WORDS.search(sentence) and not is_pure_gap_disclosure(sentence.strip())
    ]


def cut_into_units(section_text: str) -> CutSection:
    """The section's cited units, numbered from 1, and the sentences after the last marker.

    A marker with no text before it (two markers side by side) adds its ids
    to the unit before it, so no citation is lost; one at the very start of
    a section, with no unit before it, cites nothing and is dropped.
    """
    unit_texts: list[str] = []
    unit_finding_ids: list[tuple[str, ...]] = []
    unit_ends: list[int] = []
    position = 0
    for marker_match in MARKER_PATTERN.finditer(section_text):
        unit_text = section_text[position : marker_match.start()]
        position = marker_match.end()
        trailing_punctuation = ""
        punctuation_match = TRAILING_PUNCTUATION.match(section_text, position)
        if punctuation_match:
            trailing_punctuation = punctuation_match.group()
            position = punctuation_match.end()
        finding_ids = ids_in_marker(marker_match.group(1))
        if HAS_WORDS.search(unit_text):
            unit_texts.append(unit_text.strip() + trailing_punctuation)
            unit_finding_ids.append(finding_ids)
            unit_ends.append(position)
        elif unit_texts:
            # A second marker straight after the first: same unit, and the
            # punctuation after it still ends that unit's sentence.
            unit_texts[-1] += trailing_punctuation
            unit_finding_ids[-1] = tuple(dict.fromkeys(unit_finding_ids[-1] + finding_ids))
            unit_ends[-1] = position

    units = [
        CitedUnit(number=unit_number, text=unit_text, finding_ids=finding_ids, end=unit_end)
        for unit_number, (unit_text, finding_ids, unit_end) in enumerate(
            zip(unit_texts, unit_finding_ids, unit_ends, strict=True), start=1
        )
    ]
    return CutSection(units=units, uncited_sentences=uncited_sentences_in(section_text[position:]))
