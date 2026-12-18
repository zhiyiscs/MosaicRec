<div align="center">

# MosaicRec

### Diagnosing Specification Grounding and Set Construction in Recommendation Agents

**ICLR 2027**

Zhiyi Shi<sup>1,2</sup>, Xi Zhu<sup>3</sup>, Kwan Kin Chan<sup>4</sup>, Weijing Cheng<sup>2</sup>, Ze Chen<sup>2</sup>, Colin Zhuge-Mao<sup>4</sup>, Bingxuan Li<sup>2</sup>, Yuyang Ye<sup>4</sup>, Shichao Zhu<sup>4</sup>, Jimeng Sun<sup>2</sup>, Quanzheng Li<sup>1</sup>

<sup>1</sup>Harvard University &nbsp; <sup>2</sup>University of Illinois at Urbana-Champaign &nbsp; <sup>3</sup>Rutgers University &nbsp; <sup>4</sup>TikTok Inc.

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](requirements.txt)

</div>

> **TL;DR.** When a recommendation agent gets a request wrong, did it misunderstand the request, or understand it and fail to build a valid set? MosaicRec answers that question exactly, with a solver-certified benchmark that separates **specification grounding** from **set construction**.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="Overview of MosaicRec">
</p>

## Why MosaicRec?

Recommendation agents can read user histories, browse catalogs, and call tools. A request such as *"four recent books with the tag I read most, by authors I haven't read, at least three of them lesser known, each from a different genre"* asks for more than a ranking. The agent has to:

1. **Ground the specification.** Turn the request into executable constraints. Some values never appear in the request and must be derived by joining the user's history with catalog metadata, such as *the authors this user has already read*.
2. **Construct the set.** Choose items that satisfy every constraint **jointly**. Each item can pass its own checks while the set as a whole still breaks an author quota, a genre cap, or a long-tail requirement.

End-to-end success alone cannot tell these two failures apart. MosaicRec can.

## Benchmark at a glance

| | |
|---|---|
| **Catalogs** | Goodreads books and Amazon products, built independently |
| **Tasks** | 1,000 per catalog: 100 development + 900 held-out test |
| **Per task** | a natural-language request, 60 candidates, a target set of 3–8 items |
| **Constraints** | 8 families of item-level and set-level predicates, including cross-source predicates that join history with catalog |
| **Guarantee** | every task is certified feasible by an exact solver, so a failure is always the agent's |
| **Metric** | constraint satisfaction rate (CSR): all-or-nothing per task, no LLM judge |

## Diagnostic protocol

MosaicRec crosses **two specifications** (the agent's predicted one and the hidden gold one) with **two constructors** (the language model and an exact solver):

| | Language-model constructor | Solver constructor |
|---|---|---|
| **Predicted specification** | **E2E**: the deployed agent | **Pred+Solver**: what the written specification alone supports |
| **Gold specification** | **Gold+LLM**: construction ability, free of grounding errors | Gold+Solver: feasibility oracle (1.000) |

The predicted specification is also checked directly. **CP-SAT counterexample search** decides whether it is *safe*, meaning no set satisfies it while violating the gold specification. That splits every failure into two kinds:

- **Grounding failure**: the written specification is unsafe.
- **Construction failure**: the specification is safe, but the returned set is still invalid.

**Paired solver replay** then executes each model's own cached specification with the solver. This tests whether exact execution helps or hurts.

## Key findings

We evaluate **Qwen3-32B, Gemma 4 31B, GPT-4o-mini, GPT-4o, and GPT-5.6-sol** on all 900 test tasks in each catalog.

**1. Construction reliability differs sharply between similar-sized models.** Given the *same* gold specifications, Gemma 4 31B builds a valid set on **97.6%** of tasks and Qwen3-32B on **67.7%**, a 29.9-point gap. The weakness lies in joint requirements such as long-tail and diversity constraints.

<p align="center">
  <img src="assets/diagnosis.png" width="90%" alt="Failure attribution across catalogs">
  <br><em>Each bar splits the 900 test tasks into solved, failed with an unsafe specification (grounding), and failed under a safe specification (construction).</em>
</p>

**2. Exact execution is not uniformly better.** Handing the model's written specification to a solver helps models with weaker construction (+0.32 CSR for GPT-4o) but **hurts** the strongest constructor, GPT-5.6-sol (−0.06). A model constructor keeps the original request and tools, so it can still return a valid set when its own written specification is unsafe. The solver cannot.

<p align="center">
  <img src="assets/handoff.png" width="70%" alt="Pred+Solver minus E2E CSR">
  <br><em>Pred+Solver CSR minus E2E CSR on Goodreads.</em>
</p>

**3. Saturated construction is not an artifact of easy tasks.** Across five stress splits spanning more than three orders of magnitude of solution density, GPT-5.6-sol stays at **100%** with gold specifications. A verifier-guided local search with 500 swaps falls to 3.3% on the hardest split.

<p align="center">
  <img src="assets/probes.png" width="75%" alt="Construction stress splits">
</p>

## Main results

CSR on the 900 Goodreads test tasks. *Safe* and *Equiv* evaluate the end-to-end agent's written specification: a safe specification admits only gold-valid sets, and an equivalent one also preserves every gold-valid answer. Amazon results, confidence intervals, and per-family breakdowns are in the paper.

| Model | Pred+Solver | Gold+LLM | E2E | Safe | Equiv |
|---|:-:|:-:|:-:|:-:|:-:|
| Qwen3-32B | 0.704 | 0.677 | 0.503 | 0.593 | 0.531 |
| Gemma 4 31B | 0.791 | 0.976 | 0.792 | 0.709 | 0.639 |
| GPT-4o-mini | 0.569 | 0.383 | 0.258 | 0.338 | 0.302 |
| GPT-4o | 0.753 | 0.572 | 0.429 | 0.656 | 0.511 |
| GPT-5.6-sol | **0.812** | **1.000** | **0.874** | **0.777** | **0.706** |

## Quick start

The frozen splits and the item metadata they reference are checked in, so evaluation works from a fresh clone.

```bash
git clone https://github.com/zhiyiscs/MosaicRec.git
cd MosaicRec
pip install -r requirements.txt

# Deterministic baselines and the solver oracle (no API key needed; the oracle must reach CSR 1.000)
python -m mosaicrec.experiments.run_suite --config configs/deterministic_test900.json

# An LLM agent on the E2E, Pred+Solver, and Gold+LLM cells
export OPENAI_API_KEY="your-api-key"
python -m mosaicrec.experiments.run_suite --config configs/main_test900.json
```

Results are written to `results/<suite>/<run>.json`. Configs for every model and catalog in the paper are in [`configs/`](configs). Any OpenAI-compatible endpoint works, including a local vLLM server for open-weight models.

For the frozen splits, rebuilding them from scratch, serving the open-weight models, and regenerating every table and figure in the paper, see **[docs/REPRODUCING.md](docs/REPRODUCING.md)**.

## Repository layout

```
mosaicrec/    benchmark core: constraints, solver, tools, LLM agent, evaluator
configs/      experiment configurations for every model and catalog in the paper
data/         frozen splits (goodreads/, amazon/) and construction stress splits (probe_*/)
scripts/      split construction, analyses (safety, attribution, solver replay), paper assets
reports/      cached analysis outputs behind the paper's tables
tests/        unit tests (pytest tests/ -q)
```

## Citation

```bibtex
@inproceedings{shi2027mosaicrec,
  title     = {MosaicRec: Diagnosing Specification Grounding and Set Construction in Recommendation Agents},
  author    = {Shi, Zhiyi and Zhu, Xi and Chan, Kwan Kin and Cheng, Weijing and Chen, Ze and Zhuge-Mao, Colin and Li, Bingxuan and Ye, Yuyang and Zhu, Shichao and Sun, Jimeng and Li, Quanzheng},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The benchmark data is a metadata subset derived from the public Goodreads and Amazon Reviews corpora. It remains subject to the terms of those releases and is intended for research use. The natural-language requests are generated from the executable specifications and are not statements made by real users.
