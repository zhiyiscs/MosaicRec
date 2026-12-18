"""Stage 2: split agent failure into grounding, construction and interaction.

Comparing an end-to-end agent against a solver says only that the solver wins. It
does not say whether the agent lost because it misread the request or because it
could not assemble a set that satisfies what it did read. Crossing the two
choices separates them:

- **spec**: the gold constraint spec, or the one the agent predicted from the
  natural-language query;
- **constructor**: the deterministic solver, or the LLM itself.

That gives four cells, and the differences between them are interpretable::

    Grounding    = CSR(gold + solver)     - CSR(predicted + solver)
    Construction = CSR(gold + solver)     - CSR(gold + llm)
    Residual     = CSR(gold + solver)     - CSR(predicted + llm)
                   - Grounding - Construction

Holding the constructor fixed at the solver isolates the cost of an imperfect
spec; holding the spec fixed at gold isolates the cost of an imperfect
constructor. The residual is what neither explains on its own: the extra loss
from having to ground *and* construct in the same pass. A large residual is
independent evidence for the interaction effect that Stage 1 measures directly,
arrived at without any independent-error null model.

Confidence intervals are paired: every cell is evaluated on the same tasks, so
the bootstrap resamples tasks and recomputes all four cells together.

Usage::

    python scripts/analyze_error_decomposition.py \
        --suite-dir results/error_decomposition \
        --out reports/error_decomposition.md
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

# Cell name -> (spec source, constructor). Run names in the suite config follow
# the "<spec>-spec__<constructor>" convention.
CELLS = {
    "gold-spec__solver": ("gold", "solver"),
    "gold-spec__llm": ("gold", "llm"),
    "predicted-spec__solver": ("predicted", "solver"),
    "predicted-spec__llm": ("predicted", "llm"),
    "rule-spec__solver": ("rule", "solver"),
}


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def load_cells(suite_dir: Path) -> Dict[str, Dict[str, float]]:
    """cell name -> {task_id: 1.0 if the set satisfied every constraint}"""
    cells: Dict[str, Dict[str, float]] = {}
    for path in sorted(suite_dir.glob("*.json")):
        if path.name.endswith(".preds.json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        cells[path.stem] = {
            row["task_id"]: 1.0 if row["constraint_overall_pass"] else 0.0
            for row in data.get("per_task") or []
        }
    return cells


def paired_bootstrap(
    task_ids: Sequence[str],
    statistic: Callable[[Sequence[str]], Optional[float]],
    n: int = 10000,
    alpha: float = 0.05,
    seed: int = 20240727,
) -> Dict[str, float]:
    if len(task_ids) < 2:
        return {"lo": float("nan"), "hi": float("nan")}
    rng = random.Random(seed)
    size = len(task_ids)
    draws: List[float] = []
    for _ in range(n):
        sample = [task_ids[rng.randrange(size)] for _ in range(size)]
        value = statistic(sample)
        if value is not None:
            draws.append(value)
    if not draws:
        return {"lo": float("nan"), "hi": float("nan")}
    draws.sort()
    m = len(draws)
    return {
        "lo": draws[max(0, int((alpha / 2) * m) - 1)],
        "hi": draws[min(m - 1, int((1 - alpha / 2) * m))],
    }


def decompose(
    cells: Dict[str, Dict[str, float]], bootstrap: int, seed: int
) -> Dict[str, Any]:
    required = ["gold-spec__solver", "predicted-spec__solver", "gold-spec__llm", "predicted-spec__llm"]
    missing = [c for c in required if c not in cells]

    shared = None
    for name in cells:
        ids = set(cells[name])
        shared = ids if shared is None else (shared & ids)
    task_ids = sorted(shared or [])

    csr = {name: _mean([vals[t] for t in task_ids]) for name, vals in cells.items()}

    result: Dict[str, Any] = {
        "num_tasks": len(task_ids),
        "csr": csr,
        "missing_cells": missing,
        "terms": {},
    }
    if missing:
        return result

    def term(name: str) -> Callable[[Sequence[str]], Optional[float]]:
        def stat(sample: Sequence[str]) -> Optional[float]:
            if not sample:
                return None
            m = {k: _mean([cells[k][t] for t in sample]) for k in required}
            grounding = m["gold-spec__solver"] - m["predicted-spec__solver"]
            construction = m["gold-spec__solver"] - m["gold-spec__llm"]
            total = m["gold-spec__solver"] - m["predicted-spec__llm"]
            return {
                "grounding": grounding,
                "construction": construction,
                "total": total,
                "residual": total - grounding - construction,
            }[name]

        return stat

    for name in ("total", "grounding", "construction", "residual"):
        stat = term(name)
        result["terms"][name] = {
            "value": stat(task_ids),
            "ci": paired_bootstrap(task_ids, stat, n=bootstrap, seed=seed),
        }
    return result


def format_report(res: Dict[str, Any], suite: str) -> str:
    lines: List[str] = []
    lines.append("# Stage 2: Grounding vs Construction Error Decomposition")
    lines.append("")
    lines.append(
        f"Suite `{suite}`, {res['num_tasks']} tasks shared by every cell. "
        "Crossing the spec source with the constructor separates misreading the "
        "request from failing to assemble a valid set."
    )
    lines.append("")

    lines.append("## Cell constraint-satisfaction rates")
    lines.append("")
    for name, value in sorted(res["csr"].items()):
        spec, constructor = CELLS.get(name, ("?", "?"))
        lines.append(f"- `{name}` ({spec} spec, {constructor} constructor): {value:.4f}")
    lines.append("")

    if res["missing_cells"]:
        lines.append("## Decomposition")
        lines.append("")
        lines.append(
            "Not computed. The following cells are missing from the suite: "
            + ", ".join(f"`{c}`" for c in res["missing_cells"])
            + ". These require an LLM run; export the API key named in the suite "
            "config and re-run it."
        )
        lines.append("")
        return "\n".join(lines)

    terms = res["terms"]
    lines.append("## Decomposition")
    lines.append("")
    labels = {
        "total": "Total error (gold+solver minus predicted+llm)",
        "grounding": "Grounding error (cost of an imperfect spec, constructor fixed)",
        "construction": "Construction error (cost of an LLM constructor, spec fixed)",
        "residual": "Residual interaction (what neither explains alone)",
    }
    for name in ("total", "grounding", "construction", "residual"):
        t = terms[name]
        lines.append(
            f"- **{labels[name]}**: {t['value']:+.4f} "
            f"(95% CI [{t['ci']['lo']:+.4f}, {t['ci']['hi']:+.4f}])"
        )
    lines.append("")
    lines.append(
        "A residual clearly above zero means grounding and construction are not "
        "additive: the agent loses more doing both at once than the two isolated "
        "costs predict. That is the same interaction Stage 1 measures, reached "
        "here without assuming an independent-error null."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    cells = load_cells(args.suite_dir)
    if not cells:
        raise SystemExit(f"No run outputs in {args.suite_dir}")

    res = decompose(cells, args.bootstrap, args.seed)
    report = format_report(res, args.suite_dir.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for name, value in sorted(res["csr"].items()):
        print(f"{name:<28} CSR={value:.4f}")
    if res["missing_cells"]:
        print(f"\nDecomposition pending, missing: {', '.join(res['missing_cells'])}")
    else:
        for name, t in res["terms"].items():
            print(f"{name:<14} {t['value']:+.4f} [{t['ci']['lo']:+.4f}, {t['ci']['hi']:+.4f}]")
    print(f"\nWrote {args.out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--suite-dir", type=Path, default=REPO_ROOT / "results" / "error_decomposition"
    )
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20240727)
    p.add_argument(
        "--out", type=Path, default=REPO_ROOT / "reports" / "error_decomposition.md"
    )
    return p.parse_args()


if __name__ == "__main__":
    main()
