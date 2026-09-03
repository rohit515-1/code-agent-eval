"""Sandbox execution backends (Sandbox ABC + concrete implementations)."""
from codeagent_eval.sandbox.base import CommandResult, Sandbox, SandboxHandle
from codeagent_eval.sandbox.local_sandbox import LocalSandbox

__all__ = [
    "CommandResult",
    "Sandbox",
    "SandboxHandle",
    "LocalSandbox",
    "build_sandbox",
    "resolve_sandbox_backend",
]


def resolve_sandbox_backend(requested: str) -> str:
    """Resolve a requested backend name to an available one.

    "docker" falls back to "local" (with the reason available to callers) if
    Docker isn't installed/running, so the default path never crashes on a
    machine without Docker. "local" is always honored as-is.
    """
    requested = (requested or "local").lower()
    if requested == "docker":
        from codeagent_eval.sandbox.docker_sandbox import docker_available

        if docker_available():
            return "docker"
        return "local"
    return "local"


def build_sandbox(backend: str) -> Sandbox:
    """Instantiate a Sandbox for an already-resolved backend name."""
    backend = (backend or "local").lower()
    if backend == "docker":
        from codeagent_eval.sandbox.docker_sandbox import DockerSandbox

        return DockerSandbox()
    return LocalSandbox()
