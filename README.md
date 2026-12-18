# MosaicRec

**Diagnosing Specification Grounding and Set Construction in Recommendation Agents**

Code and data for the ICLR 2027 paper *MosaicRec: Diagnosing Specification Grounding and Set Construction in Recommendation Agents*.

A recommendation agent that serves an explicit request must do two things: **ground** the request in evidence spread across the user's history and the item catalog, turning it into executable conditions, and **construct** a set that satisfies all of those conditions jointly. End-to-end success alone cannot say which of the two failed. MosaicRec makes both stages executable and diagnosable.

Each task gives the agent a natural-language request, a 60-item candidate pool, a target size of three to eight items, and tools for the user's history and the catalog metadata. The hidden target is an executable specification: a conjunction of item-level and set-level predicates, some of whose values must be derived by joining the history with the catalog. An exact solver certifies every task as feasible, so no failure can be blamed on an impossible request. The benchmark targets explicit requests that have a single checkable reading, and it measures compliance with the request rather than preference alignment.

The benchmark ships two independently built catalogs, each with 1000 tasks frozen into 100 development and 900 test tasks:

| Domain | Catalog | Items | Request subject | Cross-source join key |
|---|---|---|---|---|
| `goodreads` | Goodreads books | 250k | shelf | author |
| `amazon` | Amazon products | 73k | product category | brand |

Both are built by the same pipeline and scored by the same constraint taxonomy, solver, and evaluator; only the domain adapter differs. The paper reports results on the 900 test tasks of both catalogs, and the checked-in splits are exactly those tasks.

## Diagnostic protocol

The protocol crosses two specifications (the model's predicted one and the hidden gold one) with two constructors (the language model and an exact solver). Run names in the configs and result files map onto the paper's cells as follows:

| Paper cell | Specification | Constructor | Run name |
|---|---|---|---|
| **E2E** | predicted | language model | `predicted-spec__llm` (`*_e2e` configs) |
| **Pred+Solver** | predicted | solver | `predicted-spec__solver` (`*_hybrid` configs) |
| **Gold+LLM** | gold | language model | `gold-spec__llm` (`*_goldspec` configs) |
| Gold+Solver | gold | solver | `gold-spec__solver`, the feasibility oracle (CSR 1.000 by certification) |

On top of these cells:

- **Constraint satisfaction rate (CSR)** is all-or-nothing per task and needs no model judge.
- **Specification safety** is checked by CP-SAT counterexample search: a predicted specification is unsafe if some set satisfies it while violating the gold specification. **Equivalence** is the stricter test that the two admit exactly the same sets. A failure is attributed to grounding when the predicted specification is infeasible or unsafe, and to construction only when the specification has passed the safety check.
- **Paired solver replay** executes each model's own cached predicted specification with CP-SAT and compares the result with the model's recommendation on the same task, testing whether exact execution of a written specification helps or hurts.
- **Construction stress splits** rebuild the Gold+LLM cell across more than three orders of magnitude of solution density, to test whether saturated construction scores reflect easy construction.

The paper evaluates Qwen3-32B, Gemma 4 31B, GPT-4o-mini, GPT-4o, and GPT-5.6-sol with the standard tool tier, a 16-step parsing budget, and a separate 12-step construction budget.

## Prerequisites

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

**Running the benchmark needs nothing else.** Each split ships the item metadata it references in `items.jsonl.gz`, so evaluating agents, reproducing the baselines, and scoring a new agent all work from a bare clone:

```bash
python -m mosaicrec.experiments.run_suite --config configs/deterministic_test900.json
```

**Rebuilding a split from scratch** is the one workflow that still needs the upstream corpus, because sampling users and candidate pools reaches far beyond the items any one split ends up citing. That path expects two sibling directories next to this repo:

```
<workspace>/
├── MosaicRec/            # this repo
├── AgentRecBench/        # provides the `websocietysimulator` package
└── AgentRecBench-data/   # raw catalog/review data (output_data_all/)
```

`websocietysimulator` also needs `lmdb`, which it installs from `../AgentRecBench`. The first run populates an LMDB cache under `AgentRecBench-data/output_data_all/lmdb_cache/`; this takes a few minutes once, then is reused. Commands on that path are written with `PYTHONPATH=".:../AgentRecBench"` so both packages resolve; commands that only read a split do not need it.

## The benchmark splits

Both frozen splits are checked in, so a fresh clone already has the tasks every reported number was computed on:

| Path | Tasks | Contents |
| --- | --- | --- |
| `data/goodreads/` | 1000 (100 dev / 900 test) | the books catalog |
| `data/amazon/` | 1000 (100 dev / 900 test) | the products catalog |
| `data/probe_hard/` | 60 | construction stress split: pool 200, larger target sets |
| `data/probe_tension/` | 60 | construction stress split: diversity and long tail forced to co-occur |
| `data/probe_tightpool/` | 60 | construction stress split: k=20 against a pool of 120, so early picks are near-forced |
| `data/probe_bigk/` | 60 | construction stress split: k=25, pool 250, thresholds fitted to an extremal witness |
| `data/probe_budget/` | 60 | construction stress split (the paper's numeric probe): summed `ratings_count` must land in a ±2% window, making satisfaction subset-sum |

They are checked in rather than regenerated because the Goodreads split cannot be rebuilt (see the note in step 1 below), which makes the directory the artifact of record rather than a cache.

The five construction stress splits are not part of the benchmark. They exist to test whether the Gold+LLM cell is saturated because construction is easy, by rebuilding it across more than three orders of magnitude of solution density; `reports/difficulty_probes_extended.json` records the difficulty and `reports/construction_effort.json` records what the agent spent on it. Do not mix them into a reported split.

Each split directory holds:

| File | What it is |
| --- | --- |
| `tasks/` | the request text, candidate pool, and target size the agent sees |
| `constraints/` | the gold specification, hidden from the agent except in Gold+LLM runs |
| `groundtruth/` | the frozen history prefix, held-out future, and build diagnostics |
| `splits.json` | the frozen dev/test partition |
| `items.jsonl.gz` | normalized metadata for every item the split references |

`items.jsonl.gz` is what makes a split runnable on its own: 41,704 items for Goodreads (5.1 MB) and 25,776 for Amazon (2.6 MB), holding the authors, genres, year, and rating counts the predicates are evaluated against. It also pins the numbers. Before it existed, every score depended on the upstream corpus at the moment it was read, so an upstream revision would have moved published satisfaction rates with nothing to signal it. Records are stored after normalization for the same reason: a later change to `mosaicrec/itemmeta.py` should produce a new split, not a quiet restatement of an old one.

Regenerate it after rebuilding a split:

```bash
PYTHONPATH=".:../AgentRecBench" python scripts/export_item_metadata.py --split-dir data/goodreads
```

The exported fields are exactly those the predicates and the agent-facing tools read: `item_id`, `title`, `authors` (as ids), `year`, `genres`, `primary_genre`, `shelves`, `average_rating`, `ratings_count`, `is_series`. No descriptions, no review text, no user profiles, and no interaction stream beyond the history prefix each task already exposes. It is a metadata subset scoped to the items these 2000 tasks cite, not a copy of the source catalogs, and the underlying Goodreads and Amazon Reviews releases remain subject to their own terms.

`results/` and `logs/` remain gitignored, since re-running a suite reproduces them.

## Rebuilding a split from scratch

These four steps regenerate a split. They are not needed to reproduce reported numbers — the checked-in splits already are those tasks — but they document how the benchmark is constructed and are the path to a new domain or a different size.

### 1. Build the 1000 tasks

```bash
PYTHONPATH=".:../AgentRecBench" python scripts/build_mosaicrec.py \
  --num-tasks 1000 --seed 2026
```

Everything else is a default: `--source goodreads`, `--family-scope core`, `--out-dir data/goodreads`, pool size 60, set-pressure threshold 0.35. Takes roughly two minutes.

The `build_fingerprint` in `data/goodreads/build_stats.json` hashes the build configuration, so it identifies the settings a split was produced under but not the split itself. To compare the data, use the `dataset_fingerprint` reported by the audit in step 3.

> **The published Goodreads split predates the determinism fix.** Pool assembly used to iterate Python sets of item ids, so the benchmark depended on the interpreter's per-process string hash seed and a rebuild produced different tasks every time. Sorting before shuffling removed that, and two runs of the current builder now agree exactly. The split all reported numbers were computed on was built before the fix, under a hash seed that was never recorded, so it cannot be regenerated. Rebuilding yields an equally valid benchmark with the same construction and a near-identical family distribution — `dataset_fingerprint` `d5a28d1c…` against the published `949c5379…` — but not the same tasks, so agent scores are not directly comparable to the reported ones. This is why `data/goodreads/` is committed: running the build command above will overwrite it with a split that is no longer the one the paper reports on. Check out the committed version before comparing against reported numbers.

### 2. Freeze the dev/test split

```bash
PYTHONPATH=".:../AgentRecBench" python scripts/freeze_splits.py
```

Writes `data/goodreads/splits.json` with 100 dev and 900 test task ids. Task ids are ranked by `SHA-256(seed:task_id)`, so the partition is stable and independent of filesystem ordering. The seed is a frozen literal in the script; changing it repartitions the benchmark and invalidates every reported number.

Use `dev` for prompt and tool debugging. Use `test` only after prompts and tool schemas are frozen.

### 3. Audit the split

```bash
PYTHONPATH=".:../AgentRecBench" python scripts/audit_split.py
```

Checks the 900 test tasks for feasibility, set pressure, and constraint-graph integrity. Every test task must be solvable by the exact constructor, so `failures` must be empty:

```json
{
  "tasks": 900,
  "family_counts": {"count": 900, "cross_source": 584, "diversity": 340,
                    "interest": 290, "keyword": 524, "long_tail": 625,
                    "preference": 900, "temporal": 900},
  "dataset_fingerprint": "949c53794f94179777a6711df8db74aeb00f0733447c84ffcab99f6479fb8979",
  "failures": []
}
```

The `dataset_fingerprint` covers only the audited tasks, so it is comparable only for a full-split run without `--limit`.

### 4. Smoke-test with the deterministic baselines

```bash
PYTHONPATH=".:../AgentRecBench" python -m mosaicrec.experiments.run_suite \
  --config configs/deterministic_test900.json
```

No API key needed. This runs the random, popularity, set-blind, gold-spec solver, and rule-parser baselines. The `gold-spec__solver` run must reach CSR 1.000 — if it does not, the data is wrong and there is no point running LLM experiments.

## Building the Amazon domain

The same four steps target a second catalog by naming its source. Nothing else changes: the constraint taxonomy, solver, evaluator and soundness checker are shared.

```bash
PYTHONPATH=".:../AgentRecBench" python scripts/build_mosaicrec.py \
  --source amazon --out-dir data/amazon --num-tasks 1000 --seed 2026
PYTHONPATH=".:../AgentRecBench" python scripts/freeze_splits.py --split-dir data/amazon
PYTHONPATH=".:../AgentRecBench" python scripts/audit_split.py --split-dir data/amazon
PYTHONPATH=".:../AgentRecBench" python -m mosaicrec.experiments.run_suite \
  --config configs/amazon_deterministic_test900.json
```

The audit must again report no failures:

```json
{
  "tasks": 900,
  "family_counts": {"count": 900, "cross_source": 561, "diversity": 257,
                    "interest": 444, "keyword": 456, "long_tail": 730,
                    "preference": 900, "temporal": 900},
  "dataset_fingerprint": "7c12dc0debaf928f646288081f5cc615236b764cef83d3758967c41b30613a18",
  "failures": []
}
```

Deterministic baselines on the two test splits, for comparison:

| Baseline | Goodreads | Amazon |
|---|---|---|
| random-pool | 0.000 | 0.004 |
| popularity | 0.001 | 0.000 |
| gold-setblind | 0.200 | 0.090 |
| rule-spec__solver | 0.766 | 0.850 |
| gold-spec__solver | 1.000 | 1.000 |

### What a domain adapter has to supply

`mosaicrec/domains.py` holds one `Domain` per catalog. Adding a third means adding an entry there, a normalizer in `mosaicrec/itemmeta.py`, and a phrasing bank in `mosaicrec/query_gen.py`. Three decisions carry the most weight:

- **The canonical genre.** Set-level diversity is judged on one tag per item. Goodreads supplies a flat shelf list, but a hierarchical catalog has to pick a depth: the root of an Amazon category path is shared by nearly every item a shopper touched, so no cap or coverage requirement could bind, while the leaf is close to unique per item, so every such requirement would be free. `primary_genre_level` selects the depth that reproduces the Goodreads granularity (roughly 23 distinct genres per 60-item pool against 24).
- **The request subject.** `topic_level` must sit strictly above `primary_genre_level`. A request fixes its subject, so if the two coincided every admissible item would carry the same canonical genre and diversity could never be asked for.
- **Which predicates the catalog can support.** Amazon records have no release date, so `supports_year` is false and the publication-year window is never emitted. The negative budget that class would have consumed is reassigned to hard negatives that do not need a date, instead of silently decaying into easy popularity negatives.

Tag vocabularies are slugified on the way in (`Test, Measure & Inspect` becomes `test-measure-and-inspect`), because several predicates render their value as a comma-joined list and a tag containing a comma could not be recovered from the request.

`tests/test_query_roundtrip.py` runs its recoverability checks over every registered domain, so a bank the rule parser cannot read back fails the suite.

## Running LLM experiment suites

LLM runs use any OpenAI-compatible endpoint. The closed-model configs call the OpenAI API with the key in `OPENAI_API_KEY`; the open-weight configs point `base_url` at a local vLLM server (see below):

```bash
export OPENAI_API_KEY="your-api-key"
python -m mosaicrec.experiments.run_suite --config configs/main_test900.json
```

A run can override the endpoint with `"base_url"` and the key variable with `"api_key_env"`. Set `"backend": "azure-openai"` to use an Azure OpenAI deployment instead; it reads `AZURE_OPENAI_ENDPOINT` unless the run sets `base_url`.

Each suite config declares one or more runs. Results land in `results/<suite>/<run-name>.json`, with cached predictions alongside in `<run-name>.preds.json` so an interrupted suite resumes instead of re-querying the model.

### Configs

| Config | Model | Runs |
|---|---|---|
| `deterministic_test900.json` | none | random, popularity, set-blind, gold-spec solver, rule parser |
| `amazon_deterministic_test900.json` | none | the same five baselines on the Amazon split |
| `main_test900.json` | `gpt-4o-2024-11-20` | Pred+Solver, E2E, Gold+LLM |
| `mini_test900.json` | `gpt-4o-mini-2024-07-18` | same three |
| `sol_test900_{hybrid,e2e,goldspec}.json` | `gpt-5.6-sol` | one run each, for parallel execution |
| `sol_pilot100.json` | `gpt-5.6-sol` | 100-task pilot |
| `qwen3_32b{,_e2e,_goldspec}_test900.json` | `Qwen3-32B` | one run each, against a local vLLM server |
| `gemma4_31b{,_e2e,_goldspec}_test900.json` | `Gemma-4-31B-it` | same three |
| `tool_tier_ablation.json` | `gpt-4o-2024-11-20` | `basic` / `standard` / `oracle` tool tiers on dev |

The configs that were also run on the second catalog carry an `amazon_` prefix and point at `data/amazon`: `amazon_{main,mini,sol}_test900_*` for the closed models and `amazon_{qwen3_32b,gemma4_31b}_*` for the open-weight ones.

The three run types are the paper's cells (see [Diagnostic protocol](#diagnostic-protocol)): `predicted-spec__llm` is the end-to-end agent (E2E), `predicted-spec__solver` hands the model's written specification to the solver (Pred+Solver), and `gold-spec__llm` gives the model the gold specification and isolates construction (Gold+LLM).

### Running suites in parallel

Runs inside one config execute sequentially. Because each run writes only its own `<run-name>.json`, splitting a config into single-run files and launching them concurrently is safe — they can share a suite directory. The `sol_test900_*` configs are split this way:

```bash
for tag in hybrid e2e goldspec; do
  PYTHONPATH=".:../AgentRecBench" nohup python -u -m mosaicrec.experiments.run_suite \
    --config configs/sol_test900_${tag}.json > /tmp/sol900_${tag}.log 2>&1 &
  sleep 30
done
```

Stagger the launches so the processes do not contend on the initial LMDB write transaction. End-to-end runs are the slow ones: the agent constructs the whole set itself, at roughly triple the per-task latency of the solver-backed runs.

### Sharding a single run

Splitting configs only parallelizes across runs, which leaves the slowest run setting the wall time. A sweep is latency-bound rather than CPU-bound — worker processes sit near 0% CPU waiting on the API — so a run can also be split across workers with `--num-shards`/`--shard`:

```bash
for i in 0 1 2 3; do
  PYTHONPATH=".:../AgentRecBench" nohup python -u -m mosaicrec.experiments.run_suite \
    --config configs/amazon_main_test900_e2e.json --num-shards 4 --shard $i \
    > logs/e2e.shard$i.log 2>&1 &
done
```

Each worker takes tasks `i::N`, writes only `<run-name>.preds.shard<i>of<N>.json`, and skips scoring, since a shard holds the wrong denominator. Lookups still span every shard file, so a worker never repeats a task another one already paid for. Once the shards finish, score the run with a normal unsharded invocation: it reads the merged caches and issues no further model calls.

`scripts/launch_amazon_shards.sh` drives the whole Amazon sweep this way, sizing each run's shard count by its measured per-task latency so the runs finish together. It reads `OPENAI_API_KEY` (or separate `OPENAI_API_KEY_4O` and `OPENAI_API_KEY_SOL`, so the GPT-4o and reasoning-model runs do not share a rate limit) and accepts model tags (`4o`, `mini`, `sol`) to add one model to a sweep already in flight. HTTP 429 retries in the logs mean a key is at its rate limit, which is a reason to move workers to a different key rather than to add more.

### Model notes

Reasoning models (any `gpt-5*` name, including `gpt-5.6-sol`) reject `temperature=0` and only accept the default; `llm_agent.py` detects the model prefix and automatically drops the temperature field and switches to `max_completion_tokens`, so configs can keep `"temperature": 0.0` unchanged. Hosted models can change behind a fixed name, so re-running a closed-model config is not guaranteed to reproduce the reported rollouts exactly; the cached analysis outputs the paper's tables are generated from are in `reports/`.

### Open-weight models served locally

The two open-weight models are run against a local vLLM server rather than a hosted API, so their results do not depend on a hosted endpoint. The reported runs served each model on eight 80 GB GPUs; the weights are about 60 GB per model, so a smaller machine works with `VLLM_TP` lowered.

They need different vLLM versions, which is why the environments are separate. Qwen3-32B runs on 0.10.0, whose tokenizer path requires a `transformers` older than the current release. Gemma 4 31B needs 0.21.0, the first version shipping the `gemma4` tool-call and reasoning parsers:

```bash
python3 -m virtualenv /tmp/vllm010
/tmp/vllm010/bin/pip install "vllm==0.10.0" "transformers==4.53.2"

python3 -m virtualenv /tmp/vllm021
/tmp/vllm021/bin/pip install "vllm==0.21.0" \
  --extra-index-url https://download.pytorch.org/whl/cu129
```

Fetch the weights where the serve script looks for them:

```bash
hf download Qwen/Qwen3-32B --local-dir /tmp/models/Qwen3-32B
hf download google/gemma-4-31B-it --local-dir /tmp/models/Gemma-4-31B-it
```

Then serve one model per host. The script carries the flags the reported runs used, including each family's tool-call parser and the 32,768-token context the configs assume:

```bash
VLLM_BIN=/tmp/vllm010/bin/vllm scripts/serve_open_weight.sh qwen3_32b
VLLM_BIN=/tmp/vllm021/bin/vllm scripts/serve_open_weight.sh gemma4_31b
```

`VLLM_MODEL_DIR`, `VLLM_PORT`, and `VLLM_TP` override where the weights live, which port to bind, and how many GPUs to shard across. Moving the port means editing `base_url` in the configs, which pin `http://127.0.0.1:8000/v1`.

Both are served in their default thinking mode, so a step's reasoning trace and its tool call share the 4,000-token completion budget the configs set. When a prompt leaves less room than that, `llm_agent.py` shrinks the request to fit the context window and records the step rather than failing it; `context_shrunk_steps` and `budget_exhausted` in a run's per-task records report how often that happened.

Once a server answers on `127.0.0.1:8000`, launch that model's three cells. Sharding matters as much here as for hosted models: a shard issues its requests one after another, so the eight of them are what give vLLM enough in flight to batch:

```bash
scripts/launch_open_weight.sh qwen3_32b             # books
scripts/launch_open_weight.sh qwen3_32b amazon      # products
```

The shards only write prediction caches. Score each cell after its shards exit by running the same config once unsharded, which reads the merged caches and issues no further model calls:

```bash
for config in configs/qwen3_32b{,_e2e,_goldspec}_test900.json; do
  PYTHONPATH=".:../AgentRecBench" python -m mosaicrec.experiments.run_suite \
    --config "$config"
done
```

## Aggregating and generating paper assets

```bash
PYTHONPATH=".:../AgentRecBench" python -m mosaicrec.experiments.aggregate \
  --suite-dir results/main_test900
```

Before generating paper assets, prove semantic soundness and equivalence for the
cached specifications. These commands are offline and make no model calls:

```bash
python scripts/analyze_semantic_adequacy.py \
  --run-json results/main_test900/predicted-spec__solver.json \
  --model gpt-4o --out reports/semantic_adequacy_gpt4o.json
python scripts/analyze_semantic_adequacy.py \
  --run-json results/main_test900/predicted-spec__llm.json \
  --model gpt-4o-e2e --out reports/semantic_adequacy_gpt4o_e2e.json
python scripts/analyze_semantic_adequacy.py \
  --run-json results/mini_test900/predicted-spec__solver.json \
  --model gpt-4o-mini --out reports/semantic_adequacy_gpt4o_mini.json
python scripts/analyze_semantic_adequacy.py \
  --run-json results/mini_test900/predicted-spec__llm.json \
  --model gpt-4o-mini-e2e --out reports/semantic_adequacy_gpt4o_mini_e2e.json
python scripts/summarize_semantic_decomposition.py
```

Pass `--split-dir data/amazon` and the matching `results/amazon_*` run for the
second domain. The open-weight suites name their runs after the model, so the
products end-to-end cell for Qwen is:

```bash
python scripts/analyze_semantic_adequacy.py --split-dir data/amazon \
  --run-json results/amazon_qwen3_32b_tracks_test900/qwen3-32b__predicted-spec__llm.json \
  --model Qwen3-32B --out reports/semantic_adequacy_amazon_qwen3_32b_e2e.json
```

Soundness is what the failure attribution partitions on, so run
it for every end-to-end run you intend to report, then:

```bash
python scripts/analyze_failure_attribution.py
```

This charges each observed failure to grounding or to construction and refuses
to write its report unless the two shares close on the run's measured failure
rate. It expects the soundness report and the run to come from the same
rollout; mixing them silently mixes two parses.

Three further analyses are computed from the same cached specifications and make
no model calls:

```bash
python scripts/analyze_grounding_strictness.py  # soundness vs equivalence
python scripts/analyze_request_ambiguity.py     # consensus-misread screen
python scripts/analyze_solver_handoff.py        # paired solver replay
```

The first re-derives the grounding/construction partition using semantic
equivalence instead of soundness, and refuses to write its report if the strict
construction share ever exceeds the loose one, which cannot happen because
equivalence implies soundness. The second bounds how much of the measured
grounding gap could be our phrasing, by finding requests that every model
misreads on the same predicate and comparing that count against a null that
holds the voting models and each task's active predicates fixed. The third is the
paired solver replay: it executes each end-to-end rollout's own cached
specification with the exact CP-SAT constructor, so the comparison holds the
specification fixed and varies only who builds the set.

Then regenerate the LaTeX tables, figures, and numeric macros:

```bash
python scripts/make_paper_assets.py         # primary domain
python scripts/make_replication_assets.py   # second domain
python scripts/make_saturation_assets.py    # difficulty probes, owns Probe* macros
python scripts/make_strictness_assets.py    # grounding validity
```

The first reads `results/main_test900`, `results/mini_test900`,
`results/v2/sol_test900`, and the semantic reports above. The second reads
`reports/failure_attribution.json`. The third reads
`reports/difficulty_probes_extended.json` and `reports/construction_effort.json`.
The fourth reads `reports/grounding_strictness.json` and
`reports/request_ambiguity.json`. All write LaTeX fragments to
`../MosaicRec_ICLR/generated/` by default, a sibling checkout of the paper source
that is not part of this repository; pass `--out-dir` to write elsewhere. Every
number in the paper comes from this pipeline.

`scripts/augment_open_weight_assets.py` adds the two open-weight rows on both
catalogs, reading `results/{,amazon_}{qwen3_32b,gemma4_31b}_*`. It must run
after the four scripts above, since those rewrite the tables it patches, and it
is idempotent: rerunning it replaces its own rows rather than appending. It
exists separately because it has to run without the closed-model result
directories, which are not tracked.

`reports/difficulty_probes.json` is regenerated by

```bash
python scripts/summarize_difficulty_probes.py
```

which estimates, per split, the fraction of candidate subsets that satisfy
every set-level predicate. It takes a few minutes because the estimate is a
Monte Carlo over the evaluator itself rather than a closed form, which is the
point: it measures the difficulty the released evaluator actually enforces.

## Tests

```bash
pytest tests/ -q
```

`tests/test_pipeline.py` covers the build and split contract specifically.

## Project Structure

```
MosaicRec/
├── mosaicrec/                  # Core package
│   ├── schema.py               # ConstraintSpec, task graph, source taxonomy
│   ├── constraints.py          # Machine-checkable validators
│   ├── solver.py               # Deterministic constrained set solver
│   ├── tools.py                # Agent tool suite (MosaicRecTools)
│   ├── tool_schemas.py         # OpenAI function-calling schemas + dispatch
│   ├── llm_agent.py            # LLMToolAgent + HybridSolverAgent
│   ├── eval.py                 # MosaicRecEvaluator (CSR + quality metrics)
│   ├── diagnostics.py          # Evidence coverage + failure staging
│   ├── spec_eval.py            # Parser evaluation (strict + intent match)
│   ├── query_gen.py            # NL query generation (per-domain phrasing banks)
│   ├── rule_parser.py          # Regex-based parser baseline
│   ├── domains.py              # Domain adapters (vocabulary + catalog policy)
│   ├── itemmeta.py             # Item record normalization (per source)
│   ├── run_mosaicrec.py        # Single-task CLI runner
│   └── experiments/
│       ├── run_suite.py        # Suite runner (multi-run experiments)
│       └── aggregate.py        # Result aggregation
├── scripts/
│   ├── build_mosaicrec.py      # Dataset construction pipeline
│   ├── freeze_splits.py        # Deterministic dev/test partitioning
│   ├── audit_split.py          # Split integrity + feasibility audit
│   ├── serve_open_weight.sh    # vLLM server flags for the open-weight models
│   ├── launch_open_weight.sh   # Three sharded cells per model and catalog
│   ├── make_*_assets.py        # LaTeX tables, figures, and macros for the paper
│   └── analyze_*.py            # Safety/equivalence checks, attribution, solver replay
├── reports/                    # Cached analysis outputs behind the paper's tables
├── tests/                      # Unit tests
├── configs/                    # Experiment configurations
├── data/                       # Frozen benchmark splits (committed)
│   ├── goodreads/              #   books split
│   ├── amazon/                 #   products split
│   └── probe_*/                #   construction stress splits
└── results/                    # Experiment outputs (gitignored)
```

## System Architecture

```
                    ┌─────────────────────────────────────────┐
                    │          NL Query (user-facing)          │
                    └──────────────────┬──────────────────────┘
                                       │
              ┌────────────────────────┼────────────────────────┐
              │                        │                        │
     ┌────────▼────────┐    ┌─────────▼─────────┐    ┌────────▼────────┐
     │   LLM Agent     │    │  Hybrid Agent     │    │  Solver Oracle  │
     │ (parse+execute) │    │ (LLM parse +      │    │ (gold spec +    │
     │                 │    │  solver construct) │    │  DFS solver)    │
     └────────┬────────┘    └─────────┬─────────┘    └────────┬────────┘
              │                        │                        │
              └────────────────────────┼────────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────┐
                    │   Tool Suite (tiered: basic/std/oracle)  │
                    │  history · metadata · search · filter ·  │
                    │  check · pool_summary · repair           │
                    └──────────────────┬──────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────┐
                    │          MosaicRecEvaluator              │
                    │  CSR · per-family · parser · evidence ·  │
                    │  failure-stage · alignment · breakdowns  │
                    └─────────────────────────────────────────┘
```

## Constraint Taxonomy

| Family | Scope | Source | Predicates | Goodreads | Amazon |
|--------|-------|--------|-----------|-----------|--------|
| preference | item | catalog | include_genres, exclude_genres | 900 | 900 |
| count | set | policy | target_size, max_per_author, genre_composition | 900 | 900 |
| temporal | item | catalog/history | min/max_publication_year, exclude_read_items | 900 | 900 |
| long_tail | set | catalog | min_long_tail_items | 625 | 730 |
| cross_source | item+set | history×catalog | exclude_read_authors, min_new_authors, exclude_history_genres, require_history_shelves | 584 | 561 |
| keyword | item | semantic | keyword | 524 | 456 |
| diversity | set | catalog | max_per_genre, min_distinct_genres | 340 | 257 |
| interest | item | semantic | include_shelves, exclude_shelves | 290 | 444 |

Counts are over each 900-task test split; a task usually activates several families at once. On Amazon the `temporal` family reduces to `exclude_read_items`, since product records carry no release date. The `core` family scope disables three additional families that the schema supports — `novelty` (`min_novel_items`), `explore_exploit` (`explore_fraction`), and `reawaken` (`min_forgotten_items`). Enable them with `--family-scope extended`, which produces a different fingerprint and is not what the reported results use.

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

The code is released under the [MIT License](LICENSE). The benchmark splits contain a metadata subset derived from the public Goodreads and Amazon Reviews corpora and remain subject to the terms of those releases; they are intended for research use. The natural-language requests are generated from the executable specifications and are not statements made by the corresponding users.
