"""Cutting a section into cited units (D-77).

CONCEPT: capped-revise-loop, decision 1. Pure code, so every case is exact:
the text each marker vouches for becomes one numbered unit with its marker
removed and its finding ids kept; text after the last marker becomes
uncited sentences (FR-VER-04, TC-VER-04); two ids in one marker stay
together (D-78). TC-VER-01.
"""

from graph.cited_units import CitedUnit, cut_into_units


def test_each_marker_closes_one_unit_and_the_tail_is_uncited():
    cut = cut_into_units(
        "Walmart is the largest customer [Q1-F1]. It accounted for 85% of revenue "
        "[Q1-F2]. The outlook is bright."
    )

    assert cut.units == [
        CitedUnit(number=1, text="Walmart is the largest customer.", finding_ids=("Q1-F1",)),
        CitedUnit(number=2, text="It accounted for 85% of revenue.", finding_ids=("Q1-F2",)),
    ]
    assert cut.uncited_sentences == ["The outlook is bright."]


def test_a_marker_after_the_full_stop_works_the_same():
    cut = cut_into_units("Revenue grew 55%. [Q2-F1] Margins improved. [Q2-F2]")

    assert [unit.text for unit in cut.units] == ["Revenue grew 55%.", "Margins improved."]
    assert cut.uncited_sentences == []


def test_a_marker_citing_two_findings_keeps_both_ids():
    cut = cut_into_units("Backlog was $22.4 billion [Q3-F1, Q3-D2].")

    assert cut.units[0].finding_ids == ("Q3-F1", "Q3-D2")
    assert cut.units[0].text == "Backlog was $22.4 billion."


def test_full_stops_inside_a_sentence_do_not_cut_it():
    cut = cut_into_units("Symbotic Inc. reported $1.2 billion in the U.S. market [Q1-F1].")

    assert len(cut.units) == 1
    assert cut.units[0].text == "Symbotic Inc. reported $1.2 billion in the U.S. market."


def test_an_uncited_sentence_between_markers_joins_the_next_unit():
    # D-77's known cost: it is checked against that unit's passage.
    cut = cut_into_units("A fact [Q1-F1]. A transition. Another fact [Q1-F2].")

    assert cut.units[1].text == "A transition. Another fact."
    assert cut.units[1].finding_ids == ("Q1-F2",)


def test_a_section_with_no_marker_is_all_uncited_sentences():
    cut = cut_into_units("Revenue grew. Margins fell! Will it last? ")

    assert cut.units == []
    assert cut.uncited_sentences == ["Revenue grew.", "Margins fell!", "Will it last?"]


def test_two_markers_side_by_side_cite_the_same_unit():
    cut = cut_into_units("Net loss was $91.0 million [Q4-F1] [Q4-D1].")

    assert cut.units == [
        CitedUnit(number=1, text="Net loss was $91.0 million.", finding_ids=("Q4-F1", "Q4-D1"))
    ]


def test_a_marker_at_the_very_start_cites_nothing_and_is_dropped():
    cut = cut_into_units("[Q1-F1] Revenue grew.")

    assert cut.units == []
    assert cut.uncited_sentences == ["Revenue grew."]


def test_a_repeated_id_is_kept_once():
    cut = cut_into_units("Revenue grew [Q1-F1, Q1-F1].")

    assert cut.units[0].finding_ids == ("Q1-F1",)


def test_pieces_without_words_are_not_sentences():
    cut = cut_into_units("Revenue grew [Q1-F1]. . ")

    assert cut.uncited_sentences == []


def test_an_empty_section_has_nothing_to_check():
    cut = cut_into_units("")

    assert (cut.units, cut.uncited_sentences) == ([], [])
