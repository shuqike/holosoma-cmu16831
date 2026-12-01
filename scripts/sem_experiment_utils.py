"""Shared standard-library protocol helpers; no simulator or plotting imports."""

import hashlib
import json
import math
from pathlib import Path

PROTOCOL = "timed-milestones-v2"
DEFAULT_ITERATIONS = 2147483647  # Wall time, rather than 50k iterations, limits long runs.
DEFAULT_CHECKPOINT_INTERVAL = 60.0
SIMULATORS = {
    "isaacgym": "Isaac Gym Preview 4",
    "isaacsim": "Isaac Sim",
    "mjwarp": "MuJoCo Warp",
}


def recorded_simulator(metadata):
    """Resolve backend identity, including records without simulator_key."""
    key = metadata.get("simulator_key")
    if key is not None:
        return key if key in SIMULATORS else None
    for candidate, label in SIMULATORS.items():
        if metadata.get("simulator") == label or "simulator:" + candidate in metadata.get("command", []):
            return candidate
    return None


def checkpoint_timestamps(seconds, interval=DEFAULT_CHECKPOINT_INTERVAL):
    """Uniform wall-clock targets plus the run end, independently of metric marks."""
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Budget and checkpoint interval must be finite and positive")
    ratio = seconds / interval
    if not math.isfinite(ratio) or ratio > 100000:
        raise ValueError("Checkpoint schedule exceeds 100,000 targets; increase the interval")
    count = int(math.floor(ratio))
    return sorted(set([i * interval for i in range(1, count + 1) if i * interval < seconds] + [float(seconds)]))


def timestamps(seconds, requested=None):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Run duration must be finite and positive")
    marks = ([900.0] if seconds >= 900 else []) if requested is None else list(requested)
    if any(not math.isfinite(t) or t <= 0 or t > seconds for t in marks):
        raise ValueError("Timestamps must be finite, positive, and at most the run duration")
    return sorted(set(marks + [float(seconds)]))


def default_output_root(seconds, simulator="isaacgym"):
    if simulator not in SIMULATORS:
        raise ValueError("Unsupported training simulator: %s" % simulator)
    return Path("logs/sem_experiments") / simulator / ("budget_%ss" % format(seconds, ".15g"))


def discover_results_root(results_root, seconds, seeds, excluded=(), simulator="isaacgym"):
    """Infer a local study from its budget, with metadata fallback for custom roots."""
    root = Path(results_root)
    canonical = root / simulator / default_output_root(seconds, simulator).name
    if canonical.is_dir():
        return canonical
    # Existing Isaac Gym studies use budget folders directly beneath the root.
    previous = root / canonical.name
    if simulator == "isaacgym" and previous.is_dir():
        return previous
    candidates = set()
    for path in root.rglob("run.json"):
        if path.parent.name in excluded:
            continue
        try:
            metadata = json.loads(path.read_text())
            matches = (
                math.isclose(float(metadata.get("budget_s", 0)), seconds, rel_tol=0, abs_tol=1e-6)
                and metadata.get("seed") in seeds
                and metadata.get("variant") in ("baseline", "sem")
                and metadata.get("smoke_test") is False
                and metadata.get("status") == "finished" and metadata.get("return_code") == 0
                and recorded_simulator(metadata) == simulator
            )
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if matches:
            candidates.add(path.parent.parent)
    if len(candidates) == 1:
        return candidates.pop()
    if candidates:
        choices = ", ".join(str(path.relative_to(root)) for path in sorted(candidates))
        raise ValueError(
            "Multiple custom studies match this budget/seeds: %s. "
            "Use --exclude-run to exclude unwanted attempts, or organize the selected study in %s."
            % (choices, canonical)
        )
    raise ValueError("No matching results found for budget %gs. Expected %s; sync results first." % (seconds, canonical))


def training_source_fingerprint(repo):
    digest = hashlib.sha256()
    root = Path(repo) / "src/holosoma/holosoma"
    for path in sorted(root.rglob("*.py")):
        if "tests" not in path.relative_to(root).parts:
            digest.update(str(path.relative_to(root)).encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
