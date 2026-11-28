"""Code the graph and the MCP servers both use, so neither imports the other.

CONCEPT: claim-verification, decision 5 (D-74). Nothing here imports graph/,
app/, mcp_servers/, or settings.py: a server that imports shared/ still runs
alone, with only its own settings (D-31).
"""
