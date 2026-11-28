"""The shared package: one copy of each rule, and no way back into the graph.

CONCEPT: claim-verification, decision 5 (D-74). The copy check and the
reading of vendor errors moved to shared/, unchanged; their own tests still
run against graph.extraction and graph.llm, which import them back. These
tests check the two things the move is for: there is one copy of each rule,
and importing shared/ loads neither the graph nor settings.py, so a server
that uses it still runs alone with only its own settings (D-31).
"""

import subprocess
import sys

import graph.extraction
import graph.llm
import graph.self_rag.nodes
import shared.schema_repair
import shared.text_matching
import shared.vendor_errors


def test_the_graph_uses_the_one_shared_copy_of_each_rule():
    assert graph.extraction.find_copy is shared.text_matching.find_copy
    assert graph.extraction.occurs_in is shared.text_matching.occurs_in
    assert graph.self_rag.nodes.occurs_in is shared.text_matching.occurs_in
    assert graph.llm.is_transient_error is shared.vendor_errors.is_transient_error
    assert graph.llm.daily_quota_used_up is shared.vendor_errors.daily_quota_used_up
    assert graph.llm.repair_instruction is shared.schema_repair.repair_instruction


def test_importing_shared_loads_neither_the_graph_nor_settings():
    # A fresh interpreter, so modules this test session already loaded do not count.
    check = (
        "import sys; "
        "import shared.text_matching, shared.vendor_errors, shared.schema_repair; "
        "loaded = [name for name in sys.modules "
        "if name == 'settings' or name.split('.')[0] in ('graph', 'app', 'mcp_servers')]; "
        "print(','.join(sorted(loaded)))"
    )

    completed = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, check=True
    )

    assert completed.stdout.strip() == ""
