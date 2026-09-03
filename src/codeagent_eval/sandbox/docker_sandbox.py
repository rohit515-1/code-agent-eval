"""
DockerSandbox: a container-isolated execution backend.

Implements the exact same `Sandbox` ABC as `LocalSandbox`
(`create`/`execute`/`collect_results`/`cleanup`), so the harness, evaluator,
and results store need no changes to use it — it is selected via
`--sandbox docker` (or `CODEAGENT_SANDBOX_BACKEND=docker`).

Per task run:
  * A throwaway container is started from a base image (Python 3.11 + pytest,
    see docker/Dockerfile.sandbox), built on demand if missing.
  * The task repository (plus the task's tests, merged in the same relative
    layout LocalSandbox uses) is copied into the container at /workspace/repo.
  * The test command runs *inside* the container via `docker exec`, with CPU
    and memory limits applied at container creation and the timeout enforced
    on the host side (the exec process is killed and the container removed).
  * cleanup() force-removes the container.

Unlike LocalSandbox this is a real isolation boundary: agent-produced code
runs inside the container, not on the host.

If Docker is not installed or the daemon isn't running, `create()` raises
`DockerUnavailableError` with a clear, actionable message rather than a raw
traceback. Callers (the CLI) use `docker_available()` to fall back to
LocalSandbox gracefully.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from codeagent_eval.sandbox.base import CommandResult, Sandbox, SandboxHandle
from codeagent_eval.tasks.schema import Task

DEFAULT_IMAGE = "codeagent-sandbox:latest"
DOCKERFILE_RELPATH = Path("docker") / "Dockerfile.sandbox"
CONTAINER_WORKDIR = "/workspace/repo"

# Reasonable default resource limits. Kept conservative so a runaway agent
# patch can't exhaust the host; overridable via the constructor.
DEFAULT_MEMORY_LIMIT = "512m"
DEFAULT_CPU_LIMIT = "1.0"
DEFAULT_PIDS_LIMIT = 256


class DockerUnavailableError(Exception):
    """Raised when Docker is not installed or the daemon is unreachable."""


class DockerSandboxError(Exception):
    """Raised for operational failures within a live Docker sandbox."""


@lru_cache(maxsize=1)
def docker_available() -> bool:
    """True iff the Docker CLI is installed and the daemon is reachable.

    Cached: the answer doesn't change within a single process run, and this
    is called on every backend-selection decision. `docker info` (not just
    `docker version`) is used because it round-trips to the daemon, so a
    client-only install with no running daemon reports unavailable.
    """
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def ensure_docker_or_raise() -> None:
    """Raise DockerUnavailableError with an actionable message if unusable."""
    if shutil.which("docker") is None:
        raise DockerUnavailableError(
            "Docker CLI not found on PATH. Install Docker "
            "(https://docs.docker.com/get-docker/) or use --sandbox local."
        )
    if not docker_available():
        raise DockerUnavailableError(
            "Docker is installed but the daemon is not reachable. Start Docker "
            "(e.g. launch Docker Desktop, or `sudo systemctl start docker`) "
            "or use --sandbox local."
        )


class DockerSandbox(Sandbox):
    def __init__(
        self,
        image: str = DEFAULT_IMAGE,
        memory_limit: str = DEFAULT_MEMORY_LIMIT,
        cpu_limit: str = DEFAULT_CPU_LIMIT,
        pids_limit: int = DEFAULT_PIDS_LIMIT,
        auto_build: bool = True,
    ):
        self.image = image
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit
        self.auto_build = auto_build

    # --- Sandbox ABC -------------------------------------------------------

    def create(self, task: Task) -> SandboxHandle:
        ensure_docker_or_raise()

        repo_src = task.repository_path()
        if not repo_src.is_dir():
            raise DockerSandboxError(
                f"Repository path missing for task {task.id}: {repo_src}"
            )

        self._ensure_image()

        # Stage the repo + tests on the host in the exact layout LocalSandbox
        # uses, then copy the whole tree into the container in one shot. This
        # keeps the "merge tests into repo/tests/" behavior identical across
        # both backends.
        staging_root = Path(tempfile.mkdtemp(prefix=f"codeagent_docker_{task.id}_"))
        staging_repo = staging_root / "repo"
        shutil.copytree(repo_src, staging_repo)

        tests_src = task.tests_path()
        if tests_src.resolve() != repo_src.resolve():
            for item in tests_src.rglob("*"):
                if item.is_file():
                    rel = item.relative_to(tests_src)
                    dest = staging_repo / "tests" / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, dest)

        container_name = self._container_name(task.id)

        # Start a long-lived container (image CMD is `sleep infinity`) with
        # resource limits. --network none removes network egress for the
        # duration of the run; agent code should not need it to fix a bug.
        run_cmd = [
            "docker", "run", "-d",
            "--name", container_name,
            "--memory", self.memory_limit,
            "--memory-swap", self.memory_limit,  # disallow swap growth beyond mem
            "--cpus", self.cpu_limit,
            "--pids-limit", str(self.pids_limit),
            "--network", "none",
            "--workdir", CONTAINER_WORKDIR,
            self.image,
        ]
        started = self._run_host(run_cmd)
        if started.returncode != 0:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise DockerSandboxError(
                f"Failed to start container for task {task.id}: {started.stderr.strip()}"
            )

        try:
            # Ensure the workdir exists, then copy the staged repo contents in.
            self._run_host(["docker", "exec", container_name, "mkdir", "-p", CONTAINER_WORKDIR])
            # `docker cp <src>/. <container>:<dst>` copies directory *contents*.
            cp = self._run_host([
                "docker", "cp",
                f"{staging_repo}/.",
                f"{container_name}:{CONTAINER_WORKDIR}",
            ])
            if cp.returncode != 0:
                raise DockerSandboxError(
                    f"Failed to copy repository into container: {cp.stderr.strip()}"
                )
        except Exception:
            self._force_remove(container_name)
            shutil.rmtree(staging_root, ignore_errors=True)
            raise

        return SandboxHandle(
            task_id=task.id,
            working_dir=Path(CONTAINER_WORKDIR),  # path *inside* the container
            backend="docker",
            extra={
                "container_name": container_name,
                "staging_root": str(staging_root),
                "staging_repo": str(staging_repo),
                "image": self.image,
            },
        )

    def execute(self, handle: SandboxHandle, command: str, timeout_seconds: int) -> CommandResult:
        container_name = handle.extra["container_name"]
        run_command = self._normalize_command(command)

        exec_cmd = [
            "docker", "exec",
            "--workdir", CONTAINER_WORKDIR,
            container_name,
            "sh", "-c", run_command,
        ]

        start = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                exec_cmd,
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
            # Kill anything still running inside the container so the timed-out
            # command can't keep consuming resources after we've given up.
            self._run_host(["docker", "kill", container_name])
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
        """Diff the container's repo against the staged baseline on the host.

        The base image is intentionally minimal (no git), so rather than run
        git inside the container we copy the (possibly agent-modified) repo out
        and diff it against the pristine staged copy using the host's git.
        """
        container_name = handle.extra["container_name"]
        staging_repo = Path(handle.extra["staging_repo"])

        # A killed (timed-out) container can't be copied from; return empty.
        out_root = Path(tempfile.mkdtemp(prefix="codeagent_docker_out_"))
        final_repo = out_root / "repo"
        cp = self._run_host([
            "docker", "cp",
            f"{container_name}:{CONTAINER_WORKDIR}/.",
            str(final_repo),
        ])
        if cp.returncode != 0:
            shutil.rmtree(out_root, ignore_errors=True)
            return {"diff": "", "changed_files": [], "patch_size_bytes": 0}

        try:
            diff, changed_files = self._git_diff_dirs(staging_repo, final_repo)
        finally:
            shutil.rmtree(out_root, ignore_errors=True)

        return {
            "diff": diff,
            "changed_files": changed_files,
            "patch_size_bytes": len(diff.encode()),
        }

    def cleanup(self, handle: SandboxHandle) -> None:
        container_name = handle.extra.get("container_name")
        if container_name:
            self._force_remove(container_name)
        staging_root = handle.extra.get("staging_root")
        if staging_root:
            shutil.rmtree(staging_root, ignore_errors=True)

    # --- helpers -----------------------------------------------------------

    @staticmethod
    def _container_name(task_id: str) -> str:
        # Unique-ish per create() call without needing Date.now/random here;
        # tempfile gives us a collision-free token via the staging dir name.
        token = Path(tempfile.mkdtemp(prefix="ct_")).name
        shutil.rmtree(f"{tempfile.gettempdir()}/{token}", ignore_errors=True)
        safe_task = "".join(c if c.isalnum() or c in "_-" else "_" for c in task_id)
        return f"codeagent_{safe_task}_{token}"

    @staticmethod
    def _normalize_command(command: str) -> str:
        """Mirror LocalSandbox: resolve bare `pytest` to `python -m pytest`.

        Inside the container `python` is the 3.11 interpreter with pytest
        installed, and the `pytest` console script is on PATH too, but going
        through `-m` is robust regardless of how the image was built.
        """
        stripped = command.lstrip()
        if stripped == "pytest" or stripped.startswith("pytest "):
            rest = stripped[len("pytest"):]
            return f"python -m pytest{rest}"
        return command

    def _ensure_image(self) -> None:
        inspect = self._run_host(["docker", "image", "inspect", self.image])
        if inspect.returncode == 0:
            return
        if not self.auto_build:
            raise DockerSandboxError(
                f"Sandbox image '{self.image}' not found and auto_build is off. "
                f"Build it with: docker build -f {DOCKERFILE_RELPATH} "
                f"-t {self.image} docker/"
            )
        dockerfile = self._project_root() / DOCKERFILE_RELPATH
        if not dockerfile.is_file():
            raise DockerSandboxError(f"Dockerfile not found at {dockerfile}")
        build = self._run_host([
            "docker", "build",
            "-f", str(dockerfile),
            "-t", self.image,
            str(dockerfile.parent),
        ], timeout=600)
        if build.returncode != 0:
            raise DockerSandboxError(
                f"Failed to build sandbox image '{self.image}':\n{build.stderr.strip()}"
            )

    def _force_remove(self, container_name: str) -> None:
        self._run_host(["docker", "rm", "-f", container_name])

    @staticmethod
    def _run_host(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    @staticmethod
    def _project_root() -> Path:
        # src/codeagent_eval/sandbox/docker_sandbox.py -> project root
        return Path(__file__).resolve().parents[3]

    @staticmethod
    def _git_diff_dirs(baseline_repo: Path, final_repo: Path) -> tuple[str, list[str]]:
        """Produce a unified diff of final_repo vs baseline_repo via git.

        Uses `git init` + a baseline commit on the pristine copy, overlays the
        final files, then `git diff HEAD`. Mirrors the shape of the diff
        LocalSandbox emits so downstream consumers (dataset builder) don't care
        which backend produced it.
        """
        work = Path(tempfile.mkdtemp(prefix="codeagent_diff_"))
        try:
            repo = work / "repo"
            shutil.copytree(baseline_repo, repo)
            _git(repo, ["init", "-q"])
            _git(repo, ["add", "-A"])
            _git(repo, [
                "-c", "user.email=agent@codeagent.eval",
                "-c", "user.name=codeagent-eval",
                "commit", "-q", "-m", "baseline",
            ])
            # Overlay the final (post-agent) tree over the baseline working dir.
            for item in repo.rglob("*"):
                if ".git" in item.parts:
                    continue
                if item.is_file():
                    item.unlink()
            for src in final_repo.rglob("*"):
                if src.is_file():
                    rel = src.relative_to(final_repo)
                    dest = repo / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
            _git(repo, ["add", "-A"])
            diff = _git(repo, ["diff", "--cached"], capture=True)
            names_raw = _git(repo, ["diff", "--cached", "--name-only"], capture=True)
            changed = [f for f in names_raw.splitlines() if f.strip()]
            return diff, changed
        finally:
            shutil.rmtree(work, ignore_errors=True)


def _git(cwd: Path, args: list[str], capture: bool = False) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if capture:
        return proc.stdout
    return ""
