# code-agent-eval

A reproducible platform for evaluating coding agents on realistic software-engineering
tasks, and for fine-tuning a small open-source model on validated solutions using the
exact same evaluation harness for before/after comparison.

> **Status: Phase 1 + Phase 2 complete (evaluation + fine-tuning).**
> Task schema, sandboxes (local **and** Docker), mock agent, test runner, failure
> taxonomy, evaluator, results store, and CLI are implemented and tested end to end. A
> real `APIAgent` with pluggable LLM providers (Gemini, Groq — both free-tier friendly)
> is implemented, with an iterative inspect → patch → test → retry loop. The
> `DockerSandbox` (opt-in, container-isolated) and `codeagent dataset build` (fine-tuning
> dataset construction with train/val/held-out splitting) are implemented. The **LoRA
> fine-tuning pipeline** (`codeagent finetune prepare|train|evaluate`) is now implemented
> too: it trains a small open-source code model on validated (task, patch) pairs and
> evaluates the resulting checkpoint through the *exact same harness* via a new
> `LocalModelAgent`, for an honest base-vs-fine-tuned comparison on a held-out task set.
> See the [Fine-tuning](#fine-tuning) section and [Roadmap](#roadmap).

## Architecture

```
Task Dataset (tasks/benchmark/*/task.yaml + repository/ + tests/)
        │
        ▼
Task Manager (src/codeagent_eval/tasks) — schema validation, loading
        │
        ▼
Evaluation Harness (src/codeagent_eval/harness)
        │
        ├─► Sandbox (src/codeagent_eval/sandbox) — replaceable backend
        │       Phase 1: LocalSandbox (temp dir + subprocess, no Docker needed)
        │       Future:  DockerSandbox (same interface, see docs/sandbox.md)
        │
        ├─► Coding Agent (src/codeagent_eval/agents) — replaceable
        │       Phase 1: MockAgent (pass/fail modes, no LLM needed)
        │       Future:  APIAgent (pluggable provider)
        │
        ├─► Test Runner (src/codeagent_eval/execution) — pytest + junit-xml parsing
        │
        └─► Evaluator (src/codeagent_eval/evaluation) — failure taxonomy classification
                │
                ▼
        Results Store (src/codeagent_eval/results) — JSONL + run summary + comparisons
                │
                ▼
        (Phase 2) Dataset Builder → LoRA Fine-Tuning → Same Harness → Base vs Fine-tuned
```

The **Sandbox** and **CodingAgent** abstractions are the two swap points: the harness,
evaluator, and results store never know or care which concrete implementation is behind
them. This is what lets Phase 1 run with zero external dependencies (no Docker, no GPU,
no API key) while leaving a clean path to Docker isolation and real LLM agents later.

## What you need installed

- Python 3.10+ (3.11+ recommended)
- `git` (used to diff/patch agent-modified repositories)
- `pip` (or `uv`, if you have it)
- **Docker is optional.** The default `local` sandbox needs no Docker; the opt-in
  `--sandbox docker` backend uses it when present and falls back to `local` otherwise.
  No GPU required. No API keys required.

## Quick start

```bash
cd code-agent-eval

# 1. Install (editable install, plus pytest for running the test suite)
pip install -e ".[dev]"

# 2. Validate the shipped benchmark tasks
codeagent task validate tasks/benchmark

# 3. List them
codeagent task list --dataset tasks/benchmark

# 4. Run the benchmark with the mock agent (proves the whole pipeline works, no LLM)
codeagent evaluate --dataset tasks/benchmark --agent mock --agent-mode pass

# 5. Show a run's results (use the run_id printed by the previous command)
codeagent results show <RUN_ID>

# 6. Also try fail-mode, to see TEST_FAILURE classification in action
codeagent evaluate --dataset tasks/benchmark --agent mock --agent-mode fail

# 7. Compare two runs
codeagent benchmark compare <RUN_ID_PASS> <RUN_ID_FAIL>
```

### Using a real LLM agent (Gemini or Groq, both free-tier friendly)

```bash
pip install -e ".[api]"

# Get a free key at https://aistudio.google.com/app/apikey, then:
export GEMINI_API_KEY=your_key_here      # PowerShell: $env:GEMINI_API_KEY="your_key_here"
codeagent evaluate --dataset tasks/benchmark --agent gemini

# Or, get a free key at https://console.groq.com/keys:
export GROQ_API_KEY=your_key_here
codeagent evaluate --dataset tasks/benchmark --agent groq --model llama-3.3-70b-versatile
```

`APIAgent` reads every file in the task's repository, asks the model for a JSON map of
file paths to full new contents, writes them into the sandbox, and runs the test command
for feedback — retrying up to 2 iterations if tests still fail. The harness's own
`TestRunner`/`Evaluator` make the final PASS/FAIL call independently of the agent's own
feedback loop, exactly as with `MockAgent`.

Adding another provider means writing one file implementing `LLMProvider`
(see `src/codeagent_eval/agents/providers/gemini.py`) and registering it in
`src/codeagent_eval/agents/providers/__init__.py` — no changes to the harness, evaluator,
or CLI are needed.

If you don't want an editable install, you can instead run everything as a module:

```bash
pip install -r requirements.txt   # or: pip install pydantic typer pyyaml rich pytest
python -m codeagent_eval.cli.main task validate tasks/benchmark
```

(add `src` to `PYTHONPATH` if running this way: `export PYTHONPATH=src`)

## Running the test suite

```bash
pytest -q
```

This runs:
- **Unit tests** (`tests/unit`): task schema validation, failure-taxonomy classification.
- **Integration tests** (`tests/integration`): the *real* harness (LocalSandbox + pytest +
  Evaluator) against the real shipped benchmark tasks, using MockAgent in both pass and
  fail modes — this is the same "MockAgent modifies known fixture → tests run → PASS" /
  "MockAgent introduces incorrect change → tests run → TEST_FAILURE" pattern from the spec.

No network access, Docker, or GPU is needed to run the test suite.

## Task format

Every task lives in its own directory under `tasks/benchmark/`:

```
tasks/benchmark/task_001/
├── task.yaml       # schema-validated task definition
├── repository/     # the (buggy) repo snapshot the agent will modify
├── tests/          # the test suite that decides pass/fail
├── solution/       # oracle fix, used only by MockAgent / future dataset builder
└── metadata.json   # free-form authoring metadata
```

`task.yaml` fields: `id`, `language`, `difficulty` (easy/medium/hard), `category`
(bug_fix/feature_implementation/test_generation/refactoring/performance_improvement/
debugging/dependency_configuration), `description`, `repository.path`, `tests.command`,
`tests.path`, `timeout_seconds`, and `metadata` (including `expected_files`).

### Creating a new task

1. `mkdir -p tasks/benchmark/task_00N/{repository,tests,solution}`
2. Write a small buggy repo under `repository/`.
3. Write tests under `tests/` that fail against the buggy repo and pass against your fix.
4. Put the fixed files under `solution/` (mirroring `repository/`'s relative paths) —
   this lets `MockAgent(mode="pass")` validate the task, and will later feed the dataset
   builder.
5. Write `task.yaml`. Run `codeagent task validate tasks/benchmark/task_00N` to confirm.

## Understanding results

Each run lives under `experiments/runs/<run_id>/`:

```
experiments/runs/2026-08-19_12-00-00_mock/
├── config.json     # agent, dataset, task ids, worker count
├── results.jsonl    # one structured EvaluationResult per task
├── summary.json     # aggregate metrics (pass rate, failure distribution, etc.)
└── logs/run.log     # structured JSON-lines event log for debugging
```

### Failure taxonomy

`PASS`, `PARTIAL_SUCCESS`, `TEST_FAILURE`, `BUILD_FAILURE`, `DEPENDENCY_FAILURE`,
`TIMEOUT`, `PATCH_FAILURE`, `AGENT_FAILURE`, `INFRASTRUCTURE_FAILURE`, `UNKNOWN_FAILURE`.
Infrastructure/agent failures are kept separate from genuine test failures so benchmark
statistics reflect model capability, not harness flakiness.

## Fine-tuning

The fine-tuning pipeline trains a small open-source **code** model (LoRA/PEFT) on the
validated (task, patch) pairs produced by `dataset build`, then evaluates the resulting
checkpoint **through the exact same harness** as every other agent — so a base-vs-fine-tuned
comparison is honest and apples-to-apples.

```bash
pip install -e ".[finetune]"   # torch, transformers, peft, datasets, accelerate

# 0. Produce a run and build a dataset from its PASS records (earlier phases).
codeagent evaluate --dataset tasks/benchmark --agent mock --agent-mode pass
codeagent dataset build --source <RUN_ID>          # -> datasets/v1_<ts>.jsonl

# 1. Tokenize + train/val split the dataset (reuses the leakage-safe splitter).
codeagent finetune prepare --dataset datasets/v1_<ts>.jsonl --config configs/finetune_tiny.yaml

# 2. LoRA fine-tune. CPU-safe with the shipped configs. Saves to checkpoints/<run-name>/.
#    (You can pass the raw dataset JSONL directly; it will prepare it first.)
codeagent finetune train --dataset datasets/v1_<ts>.jsonl --config configs/finetune_tiny.yaml --run-name my_run

# 3. Evaluate the checkpoint on the held-out task set via the local-model agent.
codeagent finetune evaluate --model checkpoints/my_run --dataset tasks/benchmark/heldout

# 4. Compare a base run to the fine-tuned run.
codeagent evaluate --dataset tasks/benchmark/heldout --agent gemini   # a "base" run, for example
codeagent benchmark compare --base <BASE_RUN> --finetuned <FT_RUN>
```

### Config files (`configs/`)

Nothing is hard-coded — model name, LoRA settings (`r`, `alpha`, `dropout`, `target_modules`),
training args (`epochs`, `learning_rate`, batch size, `gradient_accumulation_steps`,
`max_steps`), and the train/val split ratios all come from a YAML config. Two are shipped:

- **`configs/finetune_default.yaml`** — default model `Salesforce/codegen-350M-mono` (an
  ungated code model, ~700 MB). CPU-safe defaults (`max_steps: 5`, batch size 1) so the
  whole pipeline runs, if slowly, without a GPU.
- **`configs/finetune_tiny.yaml`** — `sshleifer/tiny-gpt2` (~2 MB, ungated). For an *instant*
  CPU smoke test of the wiring. The model is far too small to actually fix bugs — it exists
  only to prove the prepare → train → evaluate → compare loop works end to end in seconds.

Copy either file and edit it, or point any command at your own with `--config <path>`.

### CPU vs GPU expectations

The shipped configs are deliberately **CPU-safe** (`force_cpu: true`, tiny batch, a handful
of `max_steps`) — enough to verify the pipeline, **not** to produce a model that meaningfully
improves the pass rate. A real training run should:

- Use a GPU: set `training.force_cpu: false` (CUDA is used automatically when available).
- Remove the `max_steps` cap (set it to `null`) and raise `num_train_epochs` (e.g. 3–5).
- Raise `per_device_train_batch_size` / `gradient_accumulation_steps` to fit your GPU memory.
- Use a real dataset of dozens–hundreds of validated (task, patch) pairs (the 2-task demo
  benchmark yields far too few examples to learn from).

Because the default model download + real training needs GPU time and bandwidth, the
end-to-end training integration test is **skipped by default**. Run it (with a tiny model,
on CPU) via `CODEAGENT_RUN_FINETUNE_IT=1 pytest tests/integration/test_finetune_pipeline.py`
after `pip install -e ".[finetune]"`. Run it by selecting *that file directly* (its own
process), not as part of `pytest -q` — it loads torch/transformers and does a Hugging Face
Hub network call, and pulling those heavy native libraries into a process that already ran
the rest of the suite can trigger a native crash on some platforms (seen on Windows). A full
download-and-train with the *default* config is best run locally with a GPU and a generous
timeout.

### How base-vs-fine-tuned comparison reads

`codeagent finetune evaluate` runs the `local-model` agent (which loads the checkpoint and
emits the same JSON file-map responses `APIAgent` produces) across the held-out tasks, and
writes a normal run under `experiments/runs/`. Then:

```
codeagent benchmark compare --base <BASE_RUN> --finetuned <FT_RUN>
```

prints a headline pass-rate line — `Pass rate: base=X%  ->  finetuned=Y%  (up +Z%)` — followed
by a side-by-side failure-distribution table. A positive delta means the fine-tuned model
solved more held-out tasks than the base. The held-out set (`tasks/benchmark/heldout/`, 3
small tasks not present in any training data — the loader excludes `heldout/` from the normal
`tasks/benchmark` scan) is what makes that delta honest.

## Design decisions worth knowing about

- **LocalSandbox is the default; DockerSandbox is an opt-in isolation backend.**
  `LocalSandbox` copies each task's repository into a fresh temp directory and runs the
  test command as a subprocess with a timeout. It is **not a security boundary** — it
  will happily run whatever the agent's patch contains, same as running tests locally
  would. `DockerSandbox` implements the exact same `Sandbox` ABC
  (`create`/`execute`/`collect_results`/`cleanup`), so switching backends requires no
  changes to harness, evaluator, results store, or CLI logic. It is selected with
  `--sandbox docker` (or `CODEAGENT_SANDBOX_BACKEND=docker`):
  - Each task run gets its own throwaway container built from a Python 3.11 + pytest
    base image (`docker/Dockerfile.sandbox`, built on demand if missing). The repository
    (plus the task's tests, merged into `repo/tests/` exactly as LocalSandbox does) is
    copied in with `docker cp`; the test command runs inside via `docker exec`; the
    container is force-removed in `cleanup()`.
  - **Resource limits** are applied at container creation (`--memory 512m`, `--cpus 1.0`,
    `--pids-limit 256`, `--network none`) and the **timeout is enforced host-side** — a
    timed-out `docker exec` is killed and the container `docker kill`-ed so it can't keep
    consuming resources.
  - Because the base image is intentionally minimal (no `git`), the post-run diff is
    produced by copying the repo back out and diffing it against the pristine staged copy
    with the host's `git`, yielding the same diff shape LocalSandbox emits (so the dataset
    builder is backend-agnostic).
  - **Graceful degradation:** `docker_available()` probes `docker info` (round-trips to
    the daemon). If Docker isn't installed or the daemon isn't running, `--sandbox docker`
    prints a one-line notice and **falls back to `local`** rather than crashing; a direct
    `DockerSandbox().create()` raises `DockerUnavailableError` with an actionable message
    (install Docker / start the daemon / use `--sandbox local`), never a raw traceback.
  - `bash`-free command execution: a bare `pytest ...` command is normalized to
    `python -m pytest ...` in both sandboxes, so evaluation works on "just Python
    installed" hosts where the `pytest` console-script shim isn't on the subprocess PATH.
- **Thread pool, not process pool**, for `--workers`. LocalSandbox work is mostly
  subprocess/IO-bound, and threads avoid multiprocessing pickling/platform pitfalls.
  Swappable later if needed.
- **JUnit XML, not shell exit code**, is the source of truth for pass/fail counts, so
  "22 of 25 tests passed" is captured even when pytest's overall exit code is non-zero.
- **JSONL + JSON results store**, no database, for Phase 1 — portable, diffable, greppable.
  SQLite is a natural Phase 2 addition if query needs grow.
- **Deterministic dataset splitting with near-duplicate leakage prevention.**
  `codeagent dataset build` reads a run's `results.jsonl`, filters to the harness-validated
  category (PASS by default), and reloads each task (via the `dataset_dir`/`task_ids`
  recorded in the run's `config.json`) to recover its description and repository context.
  Each example is `{"task_id", "instruction", "repository_context", "solution_patch",
  "tests_passed", "validation_status"}`. The train/val/held-out split (default 70/15/15,
  in `split_dataset()`) is built so the **same or near-identical task can never straddle
  splits** — critical because held-out leakage would make a fine-tuned model look better
  than it is:
  1. **Group first, split second.** Every example is bucketed by a SHA-256 hash of its
     *normalized* description (`normalize_description()` lowercases and collapses all
     whitespace runs), so two tasks that are identical — or identical after cosmetic
     reflowing/casing — hash to the same bucket. A bucket is the indivisible unit of
     assignment: it goes entirely to one split.
  2. **Deterministic, order-independent assignment.** Buckets are ordered by their hash
     (not by input/append/thread-completion order), then filled greedily — train up to its
     target share, then val, then held-out. No RNG and no wall-clock enter the split, so
     the same input always yields the same split; only the output *filename*'s timestamp
     varies. `assert_no_leakage()` re-checks the invariant after splitting and raises if a
     hash ever appears in two splits.
- **The fine-tuned model is evaluated through the same harness as everything else.**
  There is no separate "fine-tuning eval" code path that could flatter the model. A new
  `LocalModelAgent` loads the checkpoint (a LoRA adapter dir is auto-detected and loaded on
  its base model) and produces the identical JSON `{path: contents}` file-map that
  `APIAgent` produces. Both share a single `JSONFileMapAgent` base that owns the whole
  inspect → patch → test → iterate loop, JSON/code-fence parsing, and path-traversal-safe
  writing — the only thing a subclass supplies is "how to get one completion" (`_complete`).
  So `MockAgent`, `APIAgent`, and `LocalModelAgent` are graded by the same `TestRunner` +
  `Evaluator`, and their runs are directly comparable via `benchmark compare`.
- **Model loading is lazy and injectable.** Importing or constructing `LocalModelAgent`
  never imports torch/transformers; the checkpoint is loaded on first generation. Tests
  inject a fake `text_generator` (prompt → text), so the full agent workflow — parsing,
  iteration, failure handling, path-traversal protection — is unit-tested with **no model
  download and no GPU** (mirroring how the provider tests use a `ScriptedProvider`).
- **Fine-tuning deps are an opt-in extra, kept out of the default install.** `torch`,
  `transformers`, `peft`, `datasets`, and `accelerate` live under the `[finetune]` extra.
  The rest of the tool (and its test suite) runs without them; the finetune modules import
  the heavy libraries *inside* functions and raise a clear "run `pip install -e '.[finetune]'`"
  message if they're missing, rather than failing at import time.

## Roadmap

### Implemented

- **`DockerSandbox`** — container-isolated execution backend implementing the same
  `Sandbox` ABC as `LocalSandbox`. `LocalSandbox` stays the default; opt in per run with
  `--sandbox docker` (or `CODEAGENT_SANDBOX_BACKEND=docker`), and it falls back to `local`
  automatically if Docker isn't installed/running. See "Design decisions" for details.

  ```bash
  # Uses Docker if available, otherwise prints a notice and runs locally.
  codeagent evaluate --dataset tasks/benchmark --agent mock --sandbox docker
  ```

- **`codeagent dataset build`** — build a fine-tuning dataset from validated (task, patch)
  pairs in a run's `results.jsonl`, with `--only-passing` filtering (default) and
  deterministic train/val/held-out splitting with near-duplicate detection to prevent
  leakage.

  ```bash
  # PASS-only (default): filters results.jsonl to harness-validated PASS records.
  codeagent dataset build --source <RUN_ID>

  # Keep every record (any failure category) instead:
  codeagent dataset build --source <RUN_ID> --include-all
  ```

  Writes `datasets/v1_<timestamp>.jsonl` (the full dataset) plus
  `datasets/v1_<timestamp>.{train,val,heldout}.jsonl`. Each line is a training example:
  `{"task_id", "instruction", "repository_context", "solution_patch", "tests_passed",
  "validation_status"}`. Given the same input run, the dataset contents are byte-for-byte
  deterministic (only the timestamped filename varies).

- **`codeagent finetune prepare|train|evaluate`** — LoRA/PEFT fine-tuning of a small
  open-source code model (CPU-safe pipeline path, GPU for real training), evaluated
  through this exact same harness on a held-out task set, with a base-vs-fine-tuned
  comparison. All hyperparameters live in YAML under `configs/`. See the
  [Fine-tuning](#fine-tuning) section for full usage.

  ```bash
  codeagent finetune prepare  --dataset datasets/v1_<ts>.jsonl --config configs/finetune_tiny.yaml
  codeagent finetune train    --dataset datasets/v1_<ts>.jsonl --config configs/finetune_tiny.yaml --run-name my_run
  codeagent finetune evaluate --model checkpoints/my_run       --dataset tasks/benchmark/heldout
  codeagent benchmark compare --base <BASE_RUN> --finetuned <FT_RUN>
  ```

### Not yet implemented

- Expand the benchmark from 2 example tasks to the target 15–30 covering concurrency,
  caching, race conditions, async bugs, DB query bugs, etc.

## Repository layout

```
code-agent-eval/
├── src/codeagent_eval/
│   ├── cli/            # Typer CLI
│   ├── agents/         # CodingAgent ABC, MockAgent, APIAgent, LocalModelAgent
│   │                   #   (+ shared JSONFileMapAgent base, LLM providers)
│   ├── tasks/           # Task schema (pydantic) + loader/validator
│   ├── harness/         # Harness (single task) + runner (parallel benchmark)
│   ├── sandbox/         # Sandbox ABC + LocalSandbox + DockerSandbox
│   ├── execution/       # TestRunner (pytest + junit-xml parsing)
│   ├── evaluation/      # Failure taxonomy + Evaluator
│   ├── dataset/         # Dataset builder (examples, splitting, dedup)
│   ├── finetune/        # Config loader + prepare (tokenize/split) + LoRA train
│   ├── results/         # RunStore (JSONL) + metrics/comparison
│   ├── config/          # Settings
│   └── utils/           # Structured logging
├── configs/             # Fine-tuning YAML configs (finetune_default, finetune_tiny)
├── docker/              # Dockerfile.sandbox (Python 3.11 + pytest base image)
├── tasks/benchmark/     # task_001, task_002 (+ heldout/ for base-vs-finetuned)
├── tests/unit/          # schema, taxonomy, dataset-builder, finetune, agent tests
├── tests/integration/   # mock-agent pipeline (local + skippable Docker + finetune)
├── experiments/runs/    # created at runtime, one dir per run
├── datasets/            # created by `dataset build`, versioned JSONL (gitignored)
├── checkpoints/         # created by `finetune train`, LoRA adapters (gitignored)
├── pyproject.toml
└── README.md
```
