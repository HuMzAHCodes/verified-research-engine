"""The critic's output schemas: P-07 v2 (ClaimList) and P-09 (ConflictList).

CONCEPT: capped-revise-loop, decisions 1 and 9 (D-77, D-85). A schema is the
contract for one prompt and is sent to the model as a tool definition. These
tests pin what the critic relies on: a claim names its unit by number and has
no way to give a finding id (rule G-5), the claim's text comes before its
number, unit numbers start at 1, and a reply with no conflicts is valid.
"""

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from graph.schemas import Claim, ClaimList, ConflictItem, ConflictList


def test_a_claim_list_reads_text_and_unit_number():
    claim_list = ClaimList.model_validate(
        {
            "claims": [
                {"text": "Walmart is Symbotic's largest customer.", "unit_number": 1},
                {"text": "Walmart accounted for 85% of revenue.", "unit_number": 1},
                {"text": "Symbotic had a net loss.", "unit_number": 2},
            ]
        }
    )

    assert [claim.unit_number for claim in claim_list.claims] == [1, 1, 2]


def test_a_claim_has_no_finding_id_field_so_the_model_cannot_write_one():
    # D-77: the finding ids come from the cited units, in code.
    assert set(Claim.model_fields) == {"text", "unit_number"}
    tool_parameters = convert_to_openai_tool(ClaimList)["function"]["parameters"]
    assert "finding_id" not in str(tool_parameters)


def test_the_claim_text_comes_before_its_unit_number():
    # Field order is the order the model writes them in (schemas.py).
    assert list(Claim.model_fields) == ["text", "unit_number"]


@pytest.mark.parametrize("unit_number", [0, -1])
def test_unit_numbers_start_at_one(unit_number):
    with pytest.raises(ValidationError):
        Claim(text="A claim.", unit_number=unit_number)


def test_a_claim_without_a_unit_number_is_refused():
    with pytest.raises(ValidationError):
        ClaimList.model_validate({"claims": [{"text": "A claim."}]})


def test_the_descriptions_sent_to_the_model_say_what_each_field_holds():
    claim_tool = convert_to_openai_tool(ClaimList)["function"]
    conflict_tool = convert_to_openai_tool(ConflictList)["function"]

    assert "one fact each" in claim_tool["description"]
    assert "Empty if none" in conflict_tool["description"]
    assert "exactly as given" in ConflictItem.model_fields["document_finding_id"].description


def test_a_conflict_list_reads_both_ids_and_the_note():
    conflict_list = ConflictList.model_validate(
        {
            "conflicts": [
                {
                    "document_finding_id": "Q2-D1",
                    "web_finding_id": "Q2-F3",
                    "note": "The report gives 85% of revenue; the article gives 87%.",
                }
            ]
        }
    )

    assert conflict_list.conflicts[0].web_finding_id == "Q2-F3"


def test_no_conflicts_is_a_valid_reply_with_or_without_the_list():
    assert ConflictList.model_validate({"conflicts": []}).conflicts == []
    assert ConflictList.model_validate({}).conflicts == []


def test_a_conflict_without_its_note_is_refused():
    with pytest.raises(ValidationError):
        ConflictItem(document_finding_id="Q2-D1", web_finding_id="Q2-F3")
