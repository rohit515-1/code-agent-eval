"""
Aggregate metrics computed over a list of per-task result records
(as stored by RunStore / read back from results.jsonl).
"""
from __future__ import annotations

import statistics
from collections import Counter
from typing import Any


def compute_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"total_tasks": 0}

    category_counts = Counter(r["category"] for r in records)
    durations = [r["duration_seconds"] for r in records]
    tests_passed = [r["tests_passed"] for r in records]

    pass_count = category_counts.get("PASS", 0)
    partial_count = category_counts.get("PARTIAL_SUCCESS", 0)

    summary = {
        "total_tasks": n,
        "pass_rate": pass_count / n,
        "partial_success_rate": partial_count / n,
        "failure_distribution": {
            cat: count / n for cat, count in category_counts.items()
        },
        "failure_counts": dict(category_counts),
        "average_runtime_seconds": statistics.mean(durations) if durations else 0.0,
        "median_runtime_seconds": statistics.median(durations) if durations else 0.0,
        "average_tests_passed": statistics.mean(tests_passed) if tests_passed else 0.0,
    }
    return summary


def compare_runs(run_a_summary: dict, run_b_summary: dict, label_a: str, label_b: str) -> dict:
    """Build a side-by-side comparison table between two run summaries."""
    keys = ["pass_rate", "partial_success_rate"]
    comparison = {"runs": {label_a: run_a_summary, label_b: run_b_summary}}

    dist_a = run_a_summary.get("failure_distribution", {})
    dist_b = run_b_summary.get("failure_distribution", {})
    all_categories = sorted(set(dist_a) | set(dist_b))

    table = {
        cat: {label_a: dist_a.get(cat, 0.0), label_b: dist_b.get(cat, 0.0)}
        for cat in all_categories
    }
    comparison["failure_distribution_table"] = table
    return comparison
