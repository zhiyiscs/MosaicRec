"""Shared captions for the paper generators and offline refresh."""

EVIDENCE = (
    r"""Complementary evidence measurements. Source reached: coverage of required source categories; entities resolved: history-item metadata coverage; operationalized: fraction of derivable gold facts written into history-derived list predicates; Specification safe: task-level safety rate. Denominators differ and retrieval covers the full rollout, so column differences are not stage losses. Rule-parser specifications are outside the semantic-check runs."""
)
HANDOFF = (
    r"""Same-specification solver replay. Each cached end-to-end specification is executed by CP-SAT, which sees only the specification and metadata, and compared with the model's original answer. $n_S/n_U$: safe and unsafe specifications, including infeasible ones; $\Delta_{\rm all}$: direct minus solver CSR over 900 tasks. Table~\ref{tab:handoff-tests} gives discordant counts and paired tests."""
)
PROBES = (
    r"""Construction probes. Reference splits contain 900 tasks; each stress split contains \ProbeTasks{}. Density: median over 25 task files, each estimated from 20{,}000 random $k$-subsets of item-valid candidates. Search-500: local search with 500 swap proposals. Checks: mean verifier calls per task. The scarce-pool, enlarged-set, and numeric probes raise the completion cap from 4{,}000 to 8{,}000 tokens; verifier removal is tested only on the enlarged-pool split."""
)
CALIBRATION = (
    r"""Construction baselines with gold constraints. The item oracle ranks by popularity with a greedy author cap and no global planning. Budget counts repair rounds (greedy repair), swap proposals (local search), or model-response steps (LLMs); the units are not comparable. At 12 proposals local search reaches \CalibSearchMatched{}, versus \CsrSolGoldSpecLLM{} for the strongest model."""
)
REPLICATION = (
    r"""Failure attribution on books and on an independently built products catalog. CSR is end-to-end; $F_{\rm ground}$ and $F_{\rm construct}$ are shares of all tasks assigned to grounding and construction by the priority rule."""
)
