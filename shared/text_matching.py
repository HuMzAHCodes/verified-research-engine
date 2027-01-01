"""The copy check: is a passage a word-for-word copy of whole words of a text?

CONCEPT: claim-verification, decision 5 (D-74). Moved here from
graph/extraction.py, unchanged, so P-02's copy check, Self-RAG's quote check,
and citation-checker-mcp's quote check use one rule; the graph and the server
both import it, and neither imports the other.

CONCEPT: verbatim-extraction, D-35, D-61, D-62. Both texts are normalised the
same way (Unicode composed forms, styled quotes, dashes, and spaces made
plain, whitespace collapsed); letters, digits, and case must match exactly,
and a copy must start and end on whole words and whole figures, so "$1.2" is
never a copy of "$1.25 billion". find_copy returns the span of the original
text, styled characters and all.
"""

import re
import unicodedata

# CONCEPT: verbatim-extraction, D-35 and D-61. Characters that differ from
# their plain form only in style. Pages use the styled forms, models usually
# type the plain ones, and swapping one for the other never changes what a
# sentence says. Letters, digits, and case are never changed; the ligatures
# below are the same letters printed joined, as PDFs often store them. Full
# compatibility folding (NFKC) is not used: it also turns "10²" into "102".
STYLE_TO_PLAIN = str.maketrans(
    {
        "ﬀ": "ff",  # PDF ligatures
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "\u00ad": "",  # soft hyphen: a place a word may break, not a character
        "‘": "'",  # left single quote
        "’": "'",  # right single quote and curly apostrophe
        "‚": "'",  # low single quote
        "‛": "'",  # reversed single quote
        "′": "'",  # prime
        "“": '"',  # left double quote
        "”": '"',  # right double quote
        "„": '"',  # low double quote
        "″": '"',  # double prime
        "‐": "-",  # hyphen
        "‑": "-",  # non-breaking hyphen
        "‒": "-",  # figure dash
        "–": "-",  # en dash
        "—": "-",  # em dash
        "−": "-",  # minus sign
        "…": "...",  # ellipsis character
        " ": " ",  # non-breaking space
        " ": " ",  # narrow non-breaking space
        "​": "",  # zero-width space
    }
)


def normalised_with_positions(text: str) -> tuple[str, list[int], list[int]]:
    """The matching form of the text, and where each of its characters came from.

    Composed and decomposed accents become one form (NFC), styled characters
    become plain, runs of whitespace become one space, and the ends are
    trimmed. For each character of the result, starts[i] and ends[i] give the
    span of the original text it came from, so a match found in the matching
    form can be cut from the original text exactly.
    """
    characters: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    position = 0
    while position < len(text):
        # A base character and the accents that follow it are composed together.
        cluster_end = position + 1
        while cluster_end < len(text) and unicodedata.combining(text[cluster_end]):
            cluster_end += 1
        cluster = unicodedata.normalize("NFC", text[position:cluster_end])
        for plain_character in cluster.translate(STYLE_TO_PLAIN):
            if plain_character.isspace():
                if not characters or characters[-1] == " ":
                    continue  # a leading space, or one more in a run
                plain_character = " "
            characters.append(plain_character)
            starts.append(position)
            ends.append(cluster_end)
        position = cluster_end
    if characters and characters[-1] == " ":
        characters.pop()
        starts.pop()
        ends.pop()
    return "".join(characters), starts, ends


def normalise_for_matching(text: str) -> str:
    """The same form for page and passage: plain quotes and dashes, single spaces."""
    return normalised_with_positions(text)[0]


def neutralise_tags(text: str, *tag_names: str) -> str:
    """Turn XML-like tag openings for named tags (any case or spacing) into inert text."""
    if not tag_names:
        return text
    joined = "|".join(re.escape(name) for name in tag_names)
    return re.sub(rf"<\s*(/?\s*(?:{joined}))", r"&lt;\1", text, flags=re.IGNORECASE)


def continues_the_word(text: str, inside: int, outside: int) -> bool:
    """True if text[outside] carries on the word or figure ending at text[inside].

    "unprofitable" carries on "profitable"; "non-profitable", "can't", "5%",
    "1.25", "1,250", "-5", and ".5" carry on their word or figure.
    """
    if not 0 <= outside < len(text):
        return False
    if text[inside].isalnum() and text[outside].isalnum():
        return True
    step = outside - inside
    # A leading sign or decimal point before a digit, or '%' after a digit (F-2, F-5).
    if step == -1 and text[inside].isdigit() and text[outside] in "-+.":
        return True
    if step == 1 and text[inside].isdigit() and text[outside] == "%":
        return True
    after_separator = outside + step
    # Hyphens and apostrophes inside compound words/contractions join across the boundary (F-5).
    if (
        text[inside].isalnum()
        and text[outside] in ("-", "'")
        and 0 <= after_separator < len(text)
        and text[after_separator].isalnum()
    ):
        return True
    # A decimal point or thousands separator between digits keeps a figure going.
    return (
        text[inside].isdigit()
        and text[outside] in ".,"
        and 0 <= after_separator < len(text)
        and text[after_separator].isdigit()
    )


def find_copy(passage: str, page_text: str) -> tuple[int, int] | None:
    """Where the passage is copied word for word in the page, as a span of the page.

    The copy must start and end on whole words and whole figures (D-61), and
    the span is of the page's own text, styled characters and all (D-62).
    """
    plain_passage = normalise_for_matching(passage)
    if not plain_passage:
        return None
    plain_page, starts, ends = normalised_with_positions(page_text)
    match_start = plain_page.find(plain_passage)
    while match_start != -1:
        match_end = match_start + len(plain_passage)  # exclusive
        cut_at_start = continues_the_word(plain_page, match_start, match_start - 1)
        cut_at_end = continues_the_word(plain_page, match_end - 1, match_end)
        if not cut_at_start and not cut_at_end:
            return starts[match_start], ends[match_end - 1]
        match_start = plain_page.find(plain_passage, match_start + 1)
    return None


def occurs_in(passage: str, page_text: str) -> bool:
    """True if the passage is a word-for-word copy of whole words of the page (D-35, D-61)."""
    return find_copy(passage, page_text) is not None


MIN_SUBSTANTIVE_QUOTE_WORDS = 2


def quote_is_substantive(quote: str, min_words: int = MIN_SUBSTANTIVE_QUOTE_WORDS) -> bool:
    """True when a quote has enough words to support a claim rather than one stopword."""
    words = re.findall(r"[^\W_]+", normalise_for_matching(quote))
    return len(words) >= min_words
