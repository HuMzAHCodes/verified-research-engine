"""ClaimCheck: what citation-checker-mcp returns for one claim.

CONCEPT: claim-verification (D-70, D-74). The schema is the contract between
the server, which asks the model for it (P-08), and the graph's MCP client,
which reads it back; it lives in shared/ so both use one definition and
neither imports the other. Defined in PROMPTS.md, P-08.
"""

from typing import Literal

from pydantic import BaseModel, Field

# The only verdict that passes; partially_supported fails like unsupported,
# with its reason (PROMPTS.md, P-08).
PASSING_VERDICT = "supported"


class ClaimCheck(BaseModel):
    verdict: Literal["supported", "partially_supported", "unsupported"]
    quote: str = Field(
        default="", description="Words copied from the passage that support the claim."
    )
    reason: str = Field(description="One sentence explaining the verdict.")
