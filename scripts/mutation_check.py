"""Check whether pytest rejects seven plausible mistakes in isolated copies.

This is a small, explicit mutation experiment, not exhaustive mutation coverage.
The production source tree is never edited. Syntax/import/collection failures
are classified as invalid experiments rather than successfully caught mutants.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]

MUTATIONS = [
    {
        "id": "inclusive_threshold",
        "description": "Use >= instead of the specified strict > threshold",
        "file": "stocknet/graph.py",
        "old": "if np.isfinite(weight) and weight > self.threshold:\n                    target = self.nodes[j]",
        "new": "if np.isfinite(weight) and weight >= self.threshold:\n                    target = self.nodes[j]",
    },
    {
        "id": "absolute_correlation",
        "description": "Create edges for large negative correlations as well as positive ones",
        "file": "stocknet/graph.py",
        "old": "if np.isfinite(weight) and weight > self.threshold:\n                    target = self.nodes[j]",
        "new": "if np.isfinite(weight) and abs(weight) > self.threshold:\n                    target = self.nodes[j]",
    },
    {
        "id": "lifo_shortest_path",
        "description": "Replace the shortest-path BFS queue with a LIFO stack",
        "file": "stocknet/graph.py",
        "old": "while queue:\n            node = queue.popleft()\n            if node == target:",
        "new": "while queue:\n            node = queue.pop()\n            if node == target:",
    },
    {
        "id": "fill_missing_prices",
        "description": "Forward-fill missing prices before calculating returns",
        "file": "stocknet/data.py",
        "old": "result = self.prices.pct_change(fill_method=None)",
        "new": "result = self.prices.ffill().pct_change(fill_method=None)",
    },
    {
        "id": "population_volatility",
        "description": "Use population standard deviation instead of sample standard deviation",
        "file": "stocknet/portfolio.py",
        "old": "daily.std(ddof=1)",
        "new": "daily.std(ddof=0)",
    },
    {
        "id": "omit_initial_wealth",
        "description": "Exclude initial wealth from the running peak used for drawdown",
        "file": "stocknet/portfolio.py",
        "old": "np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]",
        "new": "np.maximum.accumulate(wealth)",
    },
    {
        "id": "filter_before_returns",
        "description": "Slice prices first, losing the prior price for the first selected return",
        "file": "stocknet/data.py",
        "old": "result = self.prices.pct_change(fill_method=None)",
        "new": "prices = self.prices\n        if start_date is not None:\n            prices = prices.loc[prices.index >= start_date]\n        if end_date is not None:\n            prices = prices.loc[prices.index <= end_date]\n        result = prices.pct_change(fill_method=None)",
    },
]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_project(source: Path, target: Path) -> None:
    target.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for folder in ["stocknet", "scripts", "tests"]:
        shutil.copytree(source / folder, target / folder, ignore=ignore)
    if (source / "pyproject.toml").exists():
        shutil.copyfile(source / "pyproject.toml", target / "pyproject.toml")


def run_tests(directory: Path, timeout: int) -> dict:
    environment = os.environ.copy()
    environment.update({"PYTHONPATH": str(directory), "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    report = directory / "pytest-results.xml"
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               f"--junitxml={report.name}", "tests"]
    start = perf_counter()
    try:
        process = subprocess.run(command, cwd=directory, env=environment,
                                 text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"returncode": None, "duration_seconds": perf_counter() - start,
                "invalid_reason": "pytest timed out", "tests": 0,
                "failures": 0, "errors": 0, "skipped": 0, "failed_tests": []}
    result = {"returncode": process.returncode, "duration_seconds": perf_counter() - start,
              "tests": 0, "failures": 0, "errors": 0, "skipped": 0,
              "failed_tests": [], "output_tail": (process.stdout + process.stderr).replace(str(directory), ".")[-3500:]}
    if not report.exists():
        result["invalid_reason"] = "pytest did not produce its XML report"
        return result
    document = ET.parse(report)
    cases = document.findall(".//testcase")
    result["tests"] = len(cases)
    for case in cases:
        if case.find("failure") is not None:
            result["failures"] += 1
            result["failed_tests"].append(f"{case.get('classname')}::{case.get('name')}")
        if case.find("error") is not None:
            result["errors"] += 1
        if case.find("skipped") is not None:
            result["skipped"] += 1
    result["passed"] = result["tests"] - result["failures"] - result["errors"] - result["skipped"]
    return result


def validate_import(directory: Path, target_file: str) -> str | None:
    try:
        ast.parse((directory / target_file).read_text(), filename=target_file)
    except SyntaxError as exc:
        return f"Mutation was not valid Python: {exc}"
    environment = os.environ.copy()
    environment.update({"PYTHONPATH": str(directory), "PYTHONDONTWRITEBYTECODE": "1"})
    result = subprocess.run([sys.executable, "-c", "import stocknet"], cwd=directory,
                            env=environment, text=True, capture_output=True, timeout=30)
    if result.returncode != 0:
        return "Mutated package could not be imported: " + result.stderr[-1000:]
    return None


def write_results(output: Path, report: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "mutation_results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    baseline = report["baseline"]
    lines = ["# Mutation experiment", "", f"Run: {report['generated_at_utc']}", "",
             f"Baseline: {baseline.get('passed', 0)} passed out of {baseline['tests']} cases.", "",
             "Each mutant is applied to a temporary copy of the source and tests. "
             "The normal project files are never changed. A syntax, import, collection, "
             "or timeout failure is an invalid experiment, not a caught semantic mistake.", "",
             "| Mutant | Status | Failing cases | Cases run |", "| --- | --- | ---: | ---: |"]
    for item in report["mutants"]:
        lines.append(f"| {item['id']} | {item['status']} | {item.get('failures', 0)} | {item.get('tests', 0)} |")
    lines.extend(["", "These seven hand-selected mutations demonstrate that the tests detect specific "
                  "plausible errors. They do not establish exhaustive coverage or prove that the software "
                  "has no other defects.", ""])
    for item in report["mutants"]:
        lines.extend([f"## {item['id']}", "", item["description"], ""])
        if item.get("invalid_reason"):
            lines.extend(["Invalid experiment: " + item["invalid_reason"], ""])
        if item.get("failed_tests"):
            lines.extend(["Tests that rejected this version:", ""])
            lines.extend(f"- `{name}`" for name in item["failed_tests"])
            lines.append("")
    (output / "mutation_results.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    parser.add_argument("--timeout", type=int, default=60, help="Seconds allowed per pytest run")
    args = parser.parse_args(argv)
    if args.timeout < 1:
        parser.error("The timeout must be positive.")
    source_hashes = {str(path.relative_to(ROOT)): file_hash(path)
                     for folder in ["stocknet", "scripts"]
                     for path in sorted((ROOT / folder).glob("*.py"))}
    test_hashes = {str(path.relative_to(ROOT)): file_hash(path)
                   for path in sorted((ROOT / "tests").glob("*.py"))}
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "source_sha256": source_hashes,
              "test_sha256": test_hashes, "mutants": []}
    with tempfile.TemporaryDirectory(prefix="stocknet-mutations-") as temporary:
        base = Path(temporary) / "baseline"
        copy_project(ROOT, base)
        baseline = run_tests(base, args.timeout)
        report["baseline"] = baseline
        if baseline["returncode"] != 0 or not baseline["tests"]:
            report["summary"] = {"aborted": "The untouched baseline did not pass."}
            write_results(args.output, report)
            print("Baseline failed; no mutant can be credited as caught.", file=sys.stderr)
            return 1
        print(f"Baseline: {baseline['passed']} passing cases.", flush=True)
        for mutation in MUTATIONS:
            working = Path(temporary) / mutation["id"]
            copy_project(base, working)
            entry = {key: mutation[key] for key in ["id", "description", "file"]}
            target = working / mutation["file"]
            original = target.read_text()
            if original.count(mutation["old"]) != 1:
                entry.update(status="invalid", invalid_reason="Mutation anchor is missing or ambiguous.")
            else:
                target.write_text(original.replace(mutation["old"], mutation["new"], 1))
                problem = validate_import(working, mutation["file"])
                if problem:
                    entry.update(status="invalid", invalid_reason=problem)
                else:
                    outcome = run_tests(working, args.timeout)
                    entry.update(outcome)
                    if outcome.get("invalid_reason") or outcome["errors"] or outcome["tests"] != baseline["tests"]:
                        entry["status"] = "invalid"
                        entry.setdefault("invalid_reason", "Collection/setup errors or a changed test count.")
                    elif outcome["returncode"] == 0:
                        entry["status"] = "survived"
                    elif outcome["returncode"] == 1 and outcome["failures"] > 0:
                        entry["status"] = "caught"
                    else:
                        entry.update(status="invalid", invalid_reason="Unexpected pytest exit status.")
            report["mutants"].append(entry)
            print(f"{entry['id']}: {entry['status']} ({entry.get('failures', 0)} failing cases)", flush=True)
    unchanged = all(file_hash(ROOT / relative) == value for relative, value in source_hashes.items())
    report["production_source_unchanged"] = unchanged
    report["summary"] = {status: sum(item["status"] == status for item in report["mutants"])
                         for status in ["caught", "survived", "invalid"]}
    report["summary"]["total"] = len(report["mutants"])
    success = unchanged and report["summary"]["caught"] == len(MUTATIONS)
    report["all_mutants_caught"] = success
    write_results(args.output, report)
    print(f"Reports saved in {args.output}", flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
