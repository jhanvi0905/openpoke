"""A run's manifest: everything that decides what the router is sent, written before the first paid request.

    evals/manifests/<run_id>.json        written once, before the run; never changed or overwritten
    evals/manifests/<run_id>.done.json   when the run finished

``config_version`` is a short hash of the ``config`` and ``retrieval`` parts: two runs with the same one sent the router
the same prompt, tools, model and settings, and ranked agents the same way. Every row and every trace of the run
carries it, with the ``run_id``. Diff two manifests with ``python -m evals.report --diff <run_a> <run_b>``.
"""

import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVALS_DIR.parent
MANIFESTS_DIR = EVALS_DIR / "manifests"
NOT_USED = "not used"


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def run_id(experiment: str, started: datetime, commit: str) -> str:
    """Seconds, not minutes: running one errored request again a minute later must not collide."""
    return f"{experiment}-{started:%Y%m%dT%H%M%S}-{commit[:7]}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_entry(path: Path) -> dict:
    path = Path(path).resolve()
    shown = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)
    return {"path": shown, "sha256": sha256(path)}


def version_of(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def environment() -> dict:
    return {"python": platform.python_version(),
            **{package: version_of(package) for package in ("langfuse", "fastembed", "httpx")}}


def config_version(manifest: dict) -> str:
    bundle = {"config": manifest["config"], "retrieval": manifest["retrieval"]}
    return hashlib.sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def build(*, run: dict, commit: str, config: dict, retrieval: dict, data: dict, env: dict | None) -> dict:
    manifest = {"run": run, "code": {"commit": commit}, "config": config, "retrieval": retrieval, "data": data,
                "environment": env}
    return {**manifest, "config_version": config_version(manifest)}


def path_of(name: str) -> Path:
    return MANIFESTS_DIR / f"{name}.json"


def write(manifest: dict) -> Path:
    """Refuses to replace a manifest: it describes runs that were paid for."""
    path = path_of(manifest["run"]["run_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(json.dumps(manifest, indent=2) + "\n")
    except FileExistsError:
        raise SystemExit(f"{path} already exists, and a manifest is never overwritten. Start the run again.") from None
    return path


def finish(manifest: dict, finished: datetime) -> Path:
    path = path_of(f"{manifest['run']['run_id']}.done")
    path.write_text(json.dumps({"run_id": manifest["run"]["run_id"], "finished_at": finished.isoformat()}, indent=2)
                    + "\n", encoding="utf-8")
    return path


def find(name: str) -> Path:
    """A run's manifest by run_id, a reconstructed one by experiment name, or a path."""
    for path in (Path(name), path_of(name), MANIFESTS_DIR / "reconstructed" / f"{name}.json"):
        if path.is_file():
            return path
    raise SystemExit(f"No manifest called {name} in {MANIFESTS_DIR} or its reconstructed folder.")


def flatten(value, prefix: str = "") -> dict:
    if isinstance(value, dict):
        return {key: item for name, child in value.items()
                for key, item in flatten(child, f"{prefix}.{name}" if prefix else name).items()}
    return {prefix: value}


def diff(a: dict, b: dict) -> list[str]:
    """The fields that differ, one line each. Long values, such as the prompt, are summarised."""
    left, right = flatten(a), flatten(b)

    def show(value) -> str:
        text = json.dumps(value, sort_keys=True) if not isinstance(value, str) else value
        return text if len(text) <= 60 else f"{len(text):,} chars, sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}"

    missing = object()
    return [f"{key}: {show(left.get(key, '(absent)'))} -> {show(right.get(key, '(absent)'))}"
            for key in sorted(left.keys() | right.keys()) if left.get(key, missing) != right.get(key, missing)]
