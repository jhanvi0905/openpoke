"""A run's manifest: everything that decides what the router is sent, written before the first paid request.

    evals/manifests/<run_id>.json        written once, before the run; never changed or overwritten
    evals/manifests/<run_id>.done.json   when the run finished

``config_version`` is a short hash of the ``config`` and ``retrieval`` parts: two runs with the same one sent the router
the same prompt, tools, model and settings, and ranked agents the same way. Every row and every trace of the run
carries it, with the ``run_id``.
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

