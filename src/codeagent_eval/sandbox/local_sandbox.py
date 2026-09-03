"""
LocalSandbox: a Docker-free execution backend.

This is NOT a security boundary — it runs commands as subprocesses on the
host, just inside a throwaway temp directory. It exists so the full
pipeline (task -> agent -> patch -> tests -> evaluation) can run on any
machine with just Python installed, per the project's phased rollout.

A DockerSandbox implementing the same `Sandbox` interface is the intended
upgrade path once Docker is available (see docs/sandbox.md).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from codeagent_eval.sandbox.base import CommandResult, Sandbox, SandboxHandle
from codeagent_eval.tasks.schema import Task


class LocalSandboxError(Exception):
    pass


class LocalSandbox(Sandbox):
    def create(self, task: Task) -> SandboxHandle:
        repo_src = task.repository_path()
        if not repo_src.is_dir():
            raise LocalSandboxError(f"Repository path missing for task {task.id}: {repo_src}")

        working_root = Path(tempfile.mkdtemp(prefix=f"codeagent_{task.id}_"))
        working_repo = working_root / "repo"
        shutil.copytree(repo_src, working_repo)

        # Also copy the task's tests directory alongside the repo so the
        # test command (run from working_repo) can find it, mirroring the
        # relative layout declared in task.yaml.
        tests_src = task.tests_path()
        tests_dst = working_root / "tests_ro"
        if tests_src.resolve() != repo_src.resolve():
            shutil.copytree(tests_src, tests_dst)
            # Merge tests into the working repo tree so relative test paths
            # declared in the task's test command resolve correctly.
            for item in tests_dst.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(tests_dst)
                    dest = working_repo / "tests" / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dest)

        # Track changes with git so we can produce a diff/patch later.
        self._run_git(working_repo, ["init", "-q"])
        self._run_git(working_repo, ["add", "-A"])
        self._run_git(working_repo, ["-c", "user.email=agent@codeagent.eval",
                                      "-c", "user.name=codeagent-eval",
                                      "commit", "-q", "-m", "baseline"])

        return SandboxHandle(task_id=task.id, working_dir=working_repo, backend="local")

    def execute(self, handle: SandboxHandle, command: str, timeout_seconds: int) -> CommandResult:
        start = time.monotonic()
        timed_out = False
        run_command = self._normalize_command(command)
        try:
            proc = subprocess.run(
                run_command,
                shell=True,
                cwd=handle.working_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            exit_code = proc.returncode
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            exit_code = -1
            stdout = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
        duration = time.monotonic() - start
        return CommandResult(
            command=command,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            timed_out=timed_out,
        )

    def collect_results(self, handle: SandboxHandle) -> dict:
        diff = self._run_git(handle.working_dir, ["diff", "HEAD"], capture=True)
        changed_files_raw = self._run_git(
            handle.working_dir, ["diff", "--name-only", "HEAD"], capture=True
        )
        changed_files = [f for f in changed_files_raw.splitlines() if f.strip()]
        return {
            "diff": diff,
            "changed_files": changed_files,
            "patch_size_bytes": len(diff.encode()),
        }

    def cleanup(self, handle: SandboxHandle) -> None:
        root = handle.working_dir.parent
        shutil.rmtree(root, ignore_errors=True)

    @staticmethod
    def _normalize_command(command: str) -> str:
        """Resolve a bare `pytest ...` invocation to `python -m pytest ...`.

        The console-script `pytest` shim isn't always on PATH for the shell
        subprocess (notably on Windows where the Scripts/ dir may be absent
        from a non-login shell's PATH), even when pytest is importable. Running
        it through the current interpreter's `-m pytest` makes LocalSandbox
        work on "just Python installed" machines, which is its whole point.
        This only rewrites a leading bare `pytest` token; anything more
        specific (`python -m pytest`, an absolute path, etc.) is left as-is.
        """
        stripped = command.lstrip()
        if stripped == "pytest" or stripped.startswith("pytest "):
            rest = stripped[len("pytest"):]
            return f'"{sys.executable}" -m pytest{rest}'
        return command

    @staticmethod
    def _run_git(cwd: Path, args: list[str], capture: bool = False) -> str:
        proc = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True
        )
        if capture:
            return proc.stdout
        return ""
