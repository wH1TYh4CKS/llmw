"""Agent package: a tool-calling loop over the local vLLM data plane.

Built in stages. Stage 0 is `llm.py` — the vending machine: one request in,
one completion out, no memory, no tools.
"""
