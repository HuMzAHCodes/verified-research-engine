"""Load long-term preferences once at the start of a research run (D-112).

CONCEPT: long-term-memory. Running before the planner snapshots the stored
preferences into RunState["preferences"] so planner (P-01), web_researcher
(blocked/trusted domains), and writer (P-03) read a consistent snapshot that
is unaffected if preferences are updated mid-run (TC-MEM-02, TC-MEM-04).
"""

from collections.abc import Mapping
from typing import Any

from graph.preferences import PreferenceStore
from graph.state import Preferences


async def load_preferences_node(
    state: Mapping[str, Any],
    *,
    preference_store: PreferenceStore | None = None,
) -> dict[str, Preferences]:
    """Load preferences from store, defaulting to empty Preferences when no store is given."""
    del state
    preferences = await preference_store.load() if preference_store is not None else Preferences()
    return {"preferences": preferences}
