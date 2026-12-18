"""MosaicRec: Benchmarking Cross-Source Information Integration for Recommendation Agents.

Core modules:

- ``mosaicrec.schema``: ConstraintSpec, task/groundtruth schema, source taxonomy.
- ``mosaicrec.constraints``: machine-checkable validators (item-level + set-level).
- ``mosaicrec.solver``: deterministic constrained set solver (feasibility oracle).
- ``mosaicrec.tools``: agent tool suite (paginated history, metadata, search, filter, check).
- ``mosaicrec.tool_schemas``: OpenAI function-calling schemas + tiered dispatch.
- ``mosaicrec.llm_agent``: LLM tool-use agent + hybrid solver agent.
- ``mosaicrec.eval``: CSR + per-family + integration metrics + behavioral alignment.
- ``mosaicrec.diagnostics``: evidence coverage + failure-stage decomposition.
- ``mosaicrec.spec_eval``: parser evaluation (strict + intent-level match).
- ``mosaicrec.query_gen``: NL query generation (phrasing bank + mode sampling).
- ``mosaicrec.rule_parser``: deterministic regex-based parser baseline.
- ``mosaicrec.itemmeta``: source-aware item record normalization.
"""

__all__ = [
    "schema",
    "constraints",
    "solver",
    "tools",
    "tool_schemas",
    "llm_agent",
    "eval",
    "diagnostics",
    "spec_eval",
    "query_gen",
    "rule_parser",
    "itemmeta",
]
