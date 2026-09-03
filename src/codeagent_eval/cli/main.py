"""
codeagent CLI.

Commands:
    codeagent task validate <path>
    codeagent task list --dataset <path>
    codeagent evaluate --dataset <path> --agent mock|gemini|groq|local-model [...]
    codeagent results show <run_id>
    codeagent benchmark compare <run_a> <run_b> | --base <run> --finetuned <run>
    codeagent dataset build --source <run_id> [--only-passing|--include-all]
    codeagent finetune prepare|train|evaluate [--config configs/*.yaml]
"""
from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from codeagent_eval.config.settings import settings
from codeagent_eval.harness.runner import run_benchmark
from codeagent_eval.results.metrics import compare_runs
from codeagent_eval.results.store import RunStore
from codeagent_eval.sandbox import resolve_sandbox_backend
from codeagent_eval.tasks.loader import TaskLoader
from codeagent_eval.tasks.schema import TaskValidationError

app = typer.Typer(help="Coding-agent evaluation and fine-tuning platform.")
task_app = typer.Typer(help="Task creation/validation/listing.")
results_app = typer.Typer(help="Inspect past evaluation runs.")
benchmark_app = typer.Typer(help="Compare runs / models.")
dataset_app = typer.Typer(help="Build fine-tuning datasets from validated runs.")
finetune_app = typer.Typer(help="LoRA fine-tuning pipeline.")

app.add_typer(task_app, name="task")
app.add_typer(results_app, name="results")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(dataset_app, name="dataset")
app.add_typer(finetune_app, name="finetune")

console = Console()


@task_app.command("validate")
def task_validate(path: str = typer.Argument(..., help="Path to a task dir or a dataset dir")):
    """Validate one task, or every task under a dataset directory."""
    target = Path(path)
    task_yaml = target / "task.yaml"

    if task_yaml.is_file():
        try:
            task = TaskLoader.load(target)
            console.print(f"[green]VALID[/green]  {task.id}  ({task.category.value}, {task.difficulty.value})")
        except TaskValidationError as e:
            console.print(f"[red]INVALID[/red]  {target}\n  {e}")
            raise typer.Exit(code=1)
        return

    # Treat as a dataset directory: validate every task, report all errors.
    task_dirs = TaskLoader.discover(target)
    if not task_dirs:
        console.print(f"[yellow]No tasks found under {target}[/yellow]")
        raise typer.Exit(code=1)

    n_ok, n_fail = 0, 0
    for task_dir in task_dirs:
        try:
            task = TaskLoader.load(task_dir)
            console.print(f"[green]VALID[/green]  {task.id}")
            n_ok += 1
        except TaskValidationError as e:
            console.print(f"[red]INVALID[/red]  {task_dir}\n  {e}")
            n_fail += 1

    console.print(f"\n{n_ok} valid, {n_fail} invalid")
    if n_fail:
        raise typer.Exit(code=1)


@task_app.command("list")
def task_list(dataset: str = typer.Option(str(settings.default_dataset_path), help="Dataset directory")):
    """List all tasks in a dataset with basic metadata."""
    tasks = TaskLoader.load_dataset(Path(dataset))
    table = Table(title=f"Tasks in {dataset}")
    for col in ("id", "category", "difficulty", "language", "timeout_seconds"):
        table.add_column(col)
    for t in tasks:
        table.add_row(t.id, t.category.value, t.difficulty.value, t.language, str(t.timeout_seconds))
    console.print(table)


@app.command("evaluate")
def evaluate(
    dataset: str = typer.Option(str(settings.default_dataset_path), help="Dataset directory"),
    agent: str = typer.Option(settings.default_agent, help="Agent to use: mock | gemini | groq | local-model"),
    agent_mode: str = typer.Option("pass", help="For mock agent: 'pass' or 'fail' demo mode"),
    model: str = typer.Option(None, help="Model name override for gemini/groq (uses provider default if omitted)"),
    model_path: str = typer.Option(None, help="Checkpoint dir or Hub id for --agent local-model"),
    base_model: str = typer.Option(None, help="Base model for a LoRA adapter checkpoint (auto-detected if omitted)"),
    workers: int = typer.Option(settings.default_workers, help="Parallel workers"),
    sandbox: str = typer.Option(
        settings.sandbox_backend,
        help="Execution backend: 'local' (subprocess) or 'docker' (container-isolated). "
             "Docker falls back to local if unavailable.",
    ),
):
    """Run the evaluation harness across a dataset."""
    resolved = resolve_sandbox_backend(sandbox)
    if sandbox.lower() == "docker" and resolved != "docker":
        console.print(
            "[yellow]Docker requested but not available[/yellow] "
            "(not installed or daemon not running) - falling back to the local sandbox."
        )
    console.print(
        f"Evaluating dataset='{dataset}' agent='{agent}' workers={workers} sandbox='{resolved}' ..."
    )
    store = run_benchmark(
        dataset_dir=Path(dataset),
        agent_name=agent,
        runs_dir=settings.runs_dir,
        workers=workers,
        agent_mode=agent_mode,
        model=model,
        sandbox_backend=sandbox,
        model_path=model_path,
        base_model=base_model,
    )
    summary = json.loads(store.summary_path.read_text())
    console.print(f"\n[bold]Run ID:[/bold] {store.run_id}")
    _print_summary(summary)


@results_app.command("show")
def results_show(run_id: str):
    """Show the summary and per-task results for a run."""
    store = RunStore.load(settings.runs_dir, run_id)
    summary = json.loads(store.summary_path.read_text())
    _print_summary(summary)

    console.print("\n[bold]Per-task results:[/bold]")
    table = Table()
    for col in ("task_id", "category", "tests_passed", "tests_total", "duration_seconds"):
        table.add_column(col)
    for r in store.read_results():
        table.add_row(
            r["task_id"], r["category"], str(r["tests_passed"]),
            str(r["tests_total"]), f"{r['duration_seconds']:.2f}",
        )
    console.print(table)


@benchmark_app.command("compare")
def benchmark_compare(
    run_a: str = typer.Argument(None, help="First run id (or use --base)"),
    run_b: str = typer.Argument(None, help="Second run id (or use --finetuned)"),
    base: str = typer.Option(None, "--base", help="Base-model run id (labeled 'base')"),
    finetuned: str = typer.Option(None, "--finetuned", help="Fine-tuned run id (labeled 'finetuned')"),
):
    """Compare two runs side by side.

    Accepts either two positional run ids, or the labeled forms
    `--base <run> --finetuned <run>` for clearer base-vs-finetuned output
    (adds a pass-rate delta line). Labeled and positional forms can't be mixed.
    """
    if base or finetuned:
        if not (base and finetuned):
            console.print("[red]Provide both --base and --finetuned.[/red]")
            raise typer.Exit(code=1)
        if run_a or run_b:
            console.print("[red]Don't mix positional run ids with --base/--finetuned.[/red]")
            raise typer.Exit(code=1)
        id_a, id_b, label_a, label_b = base, finetuned, "base", "finetuned"
    else:
        if not (run_a and run_b):
            console.print("[red]Provide two run ids, or --base and --finetuned.[/red]")
            raise typer.Exit(code=1)
        id_a, id_b, label_a, label_b = run_a, run_b, run_a, run_b

    store_a = RunStore.load(settings.runs_dir, id_a)
    store_b = RunStore.load(settings.runs_dir, id_b)
    summary_a = json.loads(store_a.summary_path.read_text())
    summary_b = json.loads(store_b.summary_path.read_text())

    comparison = compare_runs(summary_a, summary_b, label_a, label_b)

    # Headline pass-rate line - the number you actually care about for
    # base-vs-finetuned.
    pr_a = summary_a.get("pass_rate", 0.0)
    pr_b = summary_b.get("pass_rate", 0.0)
    delta = pr_b - pr_a
    arrow = "up" if delta > 0 else ("down" if delta < 0 else "flat")
    console.print(
        f"[bold]Pass rate:[/bold] {label_a}={pr_a:.1%}  ->  {label_b}={pr_b:.1%}  "
        f"[bold]({arrow} {delta:+.1%})[/bold]"
    )

    table = Table(title="Failure distribution comparison")
    table.add_column("category")
    table.add_column(label_a)
    table.add_column(label_b)
    for cat, vals in comparison["failure_distribution_table"].items():
        table.add_row(cat, f"{vals[label_a]:.1%}", f"{vals[label_b]:.1%}")
    console.print(table)


def _print_summary(summary: dict) -> None:
    table = Table(title="Summary")
    table.add_column("metric")
    table.add_column("value")
    for key in ("total_tasks", "pass_rate", "partial_success_rate",
                "average_runtime_seconds", "median_runtime_seconds", "average_tests_passed"):
        if key in summary:
            val = summary[key]
            val_str = f"{val:.1%}" if "rate" in key else f"{val:.3g}" if isinstance(val, float) else str(val)
            table.add_row(key, val_str)
    console.print(table)


# --- Phase 2 stubs ---------------------------------------------------------

@dataset_app.command("build")
def dataset_build(
    source: str = typer.Option(..., help="Run ID to build the dataset from"),
    only_passing: bool = typer.Option(
        True, "--only-passing/--include-all",
        help="Keep only harness-validated PASS records (default), or every record.",
    ),
    datasets_dir: str = typer.Option("datasets", help="Output directory for datasets"),
):
    """Build a fine-tuning dataset from validated task/solution pairs.

    Reads experiments/runs/<source>/results.jsonl, filters to PASS records
    (unless --include-all), pairs each with its task description + repository
    context + recorded patch, and writes a versioned JSONL dataset under
    datasets/ plus deterministic train/val/held-out splits.
    """
    from datetime import datetime, timezone

    from codeagent_eval.dataset.builder import DatasetBuildError, build_dataset_from_run

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    try:
        summary = build_dataset_from_run(
            runs_dir=settings.runs_dir,
            run_id=source,
            datasets_dir=Path(datasets_dir),
            only_passing=only_passing,
            timestamp=timestamp,
        )
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    except DatasetBuildError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"[green]Built dataset[/green] from run '{source}' "
        f"({'PASS-only' if only_passing else 'all records'})"
    )
    table = Table(title="Dataset")
    table.add_column("field")
    table.add_column("value")
    table.add_row("examples", str(summary["num_examples"]))
    table.add_row("dataset", summary["dataset_path"])
    for name, count in summary["splits"].items():
        table.add_row(f"split:{name}", str(count))
    console.print(table)


DEFAULT_FINETUNE_CONFIG = "configs/finetune_default.yaml"


@finetune_app.command("prepare")
def finetune_prepare(
    dataset: str = typer.Option(..., help="Dataset JSONL from `codeagent dataset build`"),
    config: str = typer.Option(DEFAULT_FINETUNE_CONFIG, help="Fine-tuning config YAML"),
    output_dir: str = typer.Option("checkpoints/prepared", help="Where to write the prepared dataset"),
):
    """Tokenize + train/val split a dataset for LoRA fine-tuning."""
    from codeagent_eval.finetune.config import FinetuneConfigError, load_config
    from codeagent_eval.finetune.prepare import PrepareError, prepare_dataset

    try:
        cfg = load_config(config)
        summary = prepare_dataset(Path(dataset), Path(output_dir), cfg)
    except (FinetuneConfigError, PrepareError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[green]Prepared dataset[/green] -> {summary['output_dir']}")
    table = Table(title="Prepare")
    table.add_column("field")
    table.add_column("value")
    for k in ("model", "max_seq_length", "num_examples", "num_train", "num_val"):
        table.add_row(k, str(summary[k]))
    console.print(table)


@finetune_app.command("train")
def finetune_train(
    dataset: str = typer.Option(
        None,
        help="Prepared dir (from `finetune prepare`), or a raw dataset JSONL to prepare first.",
    ),
    config: str = typer.Option(DEFAULT_FINETUNE_CONFIG, help="Fine-tuning config YAML"),
    run_name: str = typer.Option("lora_run", help="Checkpoint subdirectory name under output_dir"),
):
    """Run LoRA/PEFT fine-tuning. CPU-safe with the shipped default config."""
    from codeagent_eval.finetune.config import FinetuneConfigError, load_config
    from codeagent_eval.finetune.prepare import PrepareError, prepare_dataset

    if not dataset:
        console.print("[red]--dataset is required (a prepared dir or a dataset JSONL).[/red]")
        raise typer.Exit(code=1)

    try:
        cfg = load_config(config)
    except FinetuneConfigError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    dataset_path = Path(dataset)
    # If given a raw dataset JSONL, prepare it into a sibling dir first.
    if dataset_path.is_file():
        prepared_dir = dataset_path.parent / (dataset_path.stem + "_prepared")
        try:
            prepare_dataset(dataset_path, prepared_dir, cfg)
        except (FinetuneConfigError, PrepareError) as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(code=1)
    else:
        prepared_dir = dataset_path

    try:
        from codeagent_eval.finetune.train import TrainError, train_lora
    except Exception as e:  # pragma: no cover - import guard
        console.print(f"[red]Could not import training module: {e}[/red]")
        raise typer.Exit(code=1)

    console.print(f"Training LoRA adapter (base='{cfg.model.name}', run='{run_name}') ...")
    try:
        summary = train_lora(prepared_dir, cfg, run_name=run_name)
    except TrainError as e:
        console.print(
            f"[red]{e}[/red]\nInstall training deps with: pip install -e \".[finetune]\""
        )
        raise typer.Exit(code=1)

    console.print(f"[green]Saved checkpoint[/green] -> {summary['checkpoint_dir']}")
    table = Table(title="Train")
    table.add_column("field")
    table.add_column("value")
    for k in ("base_model", "num_train_examples", "max_steps", "train_loss", "device"):
        table.add_row(k, str(summary.get(k)))
    console.print(table)


@finetune_app.command("evaluate")
def finetune_evaluate(
    model: str = typer.Option(..., "--model", help="Checkpoint dir (LoRA adapter or full model) or Hub id"),
    dataset: str = typer.Option("tasks/benchmark/heldout", help="Held-out task dataset directory"),
    base_model: str = typer.Option(None, help="Base model for a LoRA adapter (auto-detected if omitted)"),
    sandbox: str = typer.Option(settings.sandbox_backend, help="Sandbox backend (local|docker)"),
    workers: int = typer.Option(settings.default_workers, help="Parallel workers"),
):
    """Evaluate a fine-tuned checkpoint through the EXACT same harness.

    This runs the `local-model` agent (which loads the checkpoint and produces
    the same JSON file-map responses as APIAgent) across the held-out task set,
    so results are directly comparable to any other run via
    `codeagent benchmark compare`.
    """
    console.print(
        f"Evaluating checkpoint '{model}' on '{dataset}' via the local-model agent ..."
    )
    store = run_benchmark(
        dataset_dir=Path(dataset),
        agent_name="local-model",
        runs_dir=settings.runs_dir,
        workers=workers,
        model_path=model,
        base_model=base_model,
        sandbox_backend=sandbox,
    )
    summary = json.loads(store.summary_path.read_text())
    console.print(f"\n[bold]Run ID:[/bold] {store.run_id}")
    _print_summary(summary)


if __name__ == "__main__":
    app()
