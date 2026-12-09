"""
Parallel benchmark runner — distributes repros across all available GPUs.

Each GPU gets one or more persistent worker processes. Workers stay alive across
repros to avoid per-repro torch startup overhead, and coordinate GPU timing with
per-GPU locks.

Usage:
    python scripts/bench_parallel.py repros/canonical/
    python scripts/bench_parallel.py repros/canonical/ --device-kind B200 --update-perf
    python scripts/bench_parallel.py repro1.py repro2.py repro3.py

# Architecture & performance notes
# ==================================
#
# Bottleneck analysis (measured on typical 1500-repro sweep):
#   - Per-repro time breakdown: ~20-40s compilation, ~2-5s timing (do_bench).
#   - GPU utilization during compilation: <5% (CPU-bound graph lowering + Triton
#     codegen). The GPU is idle while we hold the lock.
#   - Python+CUDA startup: ~3s per subprocess spawn (torch import + CUDA init).
#
# Current optimization: persistent worker subprocess per GPU (avoids the 3s
# startup per repro). Worker stays alive across repros, only respawns on
# CUDA errors.
#
# Phase-split optimization (compile-then-time):
# ---
# Ideally we would: (1) compile N repros in parallel on a CPU pool, then
# (2) acquire GPU lock around benchmark timing phases. Use --strict-gpu-lock
# to hold a shared setup lock and upgrade to exclusive for timing/autotune.
#
# Challenge: torch.compile uses lazy compilation — the actual Triton kernel
# generation and autotuning happen during the first few forward() calls, not
# at the torch.compile() call site. This means compilation and GPU execution
# are interleaved. Splitting them requires either:
#   a) Using torch._inductor.compile_fx directly to force AOT compilation
#      (fragile internal API, breaks across PT versions), or
#   b) Running warmup calls on GPU without the strict benchmark lock (risks
#      measurement interference from concurrent CUDA work on same GPU), or
#   c) A two-subprocess design: compile in one process, serialize the compiled
#      artifact, load+time in another (significant engineering, but doable
#      via torch._inductor's cache).
#
# Implemented optimizations:
# 1. Persistent worker subprocess (already done — avoids 3s Python+CUDA
#    startup per repro).
# 2. Pre-compilation pipeline (NEW): while one repro is being timed on the
#    GPU, the worker pre-imports the next repro module and prepares inputs
#    (overlaps CPU work with GPU timing of previous repro).
# 3. Inductor cache sharing (NEW): workers share a common inductor cache dir.
#    If the same repro was compiled before (e.g., on a previous run), the
#    cached kernels are reused, skipping compilation entirely.
# 4. Adaptive worker count (NEW): --max-workers can exceed GPU count. Extra
#    workers prepare repros speculatively; benchmark timing serializes on the
#    per-GPU lock. --strict-gpu-lock additionally serializes CUDA setup,
#    warmup, and capture against timing windows.
#
# Future work:
# - torch._inductor cache-based phase split: compile with TORCH_COMPILE_DEBUG
#   to populate cache, then time in a separate step using cached kernels.
# - Triton autotuning cache: pre-populate ~/.triton/cache so autotuning
#   doesn't need to re-run during timing.
"""
import argparse
import dataclasses
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
for _import_root in (_REPO_ROOT, _SCRIPT_DIR):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from gpu_lock import matching_gpus  # noqa: E402
from benchmark_provenance import corpus_relative_path, semantic_benchmark_config  # noqa: E402


# Shared inductor cache — all workers read/write the same cache so repeated
# compilations of the same repro (e.g., across runs or retries) hit cache.
_SHARED_CACHE_DIR = os.environ.get(
    "TORCHINDUCTOR_CACHE_DIR",
    os.path.join(tempfile.gettempdir(), "bench_parallel_inductor_cache"),
)
_RESERVED_TOP_LEVEL_KEYS = {"_metadata", "__failures__", "__summary__"}
_RESERVED_RESULT_LABELS = {"__graph__"}

# Separator used to encode a (dir, shape_label) task key for --oracles
# --all-shapes sharding. The task unit becomes one (dir, shape) point so a
# many-shape dir spreads across all GPUs instead of pinning one worker. The
# parent regroups results back under their dir before aggregation, preserving
# the per-dir output contract that model_graph_accounting consumes.
_SHAPE_TASK_SEP = "::SHAPE::"
# Label used for the single point of a dir with no shape configs.
_DEFAULT_SHAPE_TOKEN = "__default__"


def _normalize_shape_label(label: str) -> str:
    """Return the stable result label for a shape task."""
    return "default" if label == _DEFAULT_SHAPE_TOKEN else label


def _numerics_check_metadata(args: argparse.Namespace) -> dict:
    seeds = 1 if getattr(args, "full_graphs", False) else getattr(args, "numerics_seeds", 1)
    from full_graph_harness import NUMERICS_METHOD, NUMERICS_TOLERANCE

    return {
        "enabled": True,
        "seeds": seeds,
        "method": NUMERICS_METHOD,
        "tolerance": NUMERICS_TOLERANCE,
        "reference": "fp64_or_eager",
    }


def _numerics_check_enabled(config: dict | None) -> bool:
    numerics_check = (config or {}).get("numerics_check")
    return isinstance(numerics_check, dict) and bool(numerics_check.get("enabled"))


def _sync_numerics_check_metadata(metadata: dict) -> None:
    """Mirror benchmark_config.numerics_check at the top level of _metadata."""
    numerics_check = metadata.get("benchmark_config", {}).get("numerics_check")
    if numerics_check is None:
        metadata.pop("numerics_check", None)
    else:
        metadata["numerics_check"] = numerics_check


def _benchmark_config_metadata(args: argparse.Namespace) -> dict:
    """Return the effective result-affecting and execution configuration."""
    config = {
        "worker_init": list(args.worker_init or []),
        "coordinate_descent": not args.no_cd,
        "strict_gpu_lock": args.strict_gpu_lock,
        "gpus": args.gpus,
        "workers_per_gpu": args.workers_per_gpu,
    }
    if getattr(args, "check_numerics", False):
        config["numerics_check"] = _numerics_check_metadata(args)
    return config


def _make_shape_task_key(dir_path: str, shape_label: str) -> str:
    """Encode a (dir, shape_label) sharded oracle task key."""
    return f"{dir_path}{_SHAPE_TASK_SEP}{shape_label}"


def _split_shape_task_key(task_key: str) -> tuple[str, str | None]:
    """Decode a sharded task key into (dir_path, shape_label).

    A plain dir path (no separator) returns (dir_path, None) so callers can
    treat un-sharded tasks transparently.
    """
    if _SHAPE_TASK_SEP in task_key:
        dir_path, label = task_key.rsplit(_SHAPE_TASK_SEP, 1)
        return dir_path, label
    return task_key, None


def _shape_items_for_task(configs, selected_shape, all_shapes):
    """Return the exact shape rows a persistent repro worker must benchmark."""
    if selected_shape == _DEFAULT_SHAPE_TOKEN:
        if configs:
            raise ValueError(
                "default shape requested, but named shape configs exist: "
                f"{sorted(configs)}"
            )
        return [(None, None)]
    if selected_shape is not None:
        if selected_shape not in configs:
            raise ValueError(
                f"requested shape {selected_shape!r} is unavailable; "
                f"have {sorted(configs)}"
            )
        return [(selected_shape, configs[selected_shape])]
    if all_shapes and configs:
        return list(configs.items())
    return [(None, None)]


def _expand_oracle_shape_tasks(dirs: list[Path]) -> list[str]:
    """Expand oracle dirs into (dir, shape_label) task keys for sharding.

    Each dir's shapes.json points become individual tasks so the worker pool
    spreads them across all GPUs. A dir with no shape configs yields a single
    ``<dir>::SHAPE::__default__`` task. The numerics gate + fresh static
    compile (the per-shape dynamo reset, commit 4ca6d532b) still run once per
    task, so sharding does NOT reintroduce cross-shape dynamo reuse.
    """
    from repro_harness import load_shape_configs

    tasks: list[str] = []
    for d in dirs:
        repro_file = d / "repro.py"
        try:
            configs = load_shape_configs(str(repro_file))
        except Exception:
            configs = None
        if configs:
            for label in configs:
                tasks.append(_make_shape_task_key(str(d), label))
        else:
            tasks.append(_make_shape_task_key(str(d), _DEFAULT_SHAPE_TOKEN))
    return tasks


def _expand_repro_shape_tasks(repros: list[Path]) -> list[str]:
    """Expand repro.py files into (repro, shape_label) task keys for sharding.

    The repro --all-shapes equivalent of ``_expand_oracle_shape_tasks``: each
    repro.py's shapes.json points become individual tasks so the worker pool
    spreads them across all GPUs, instead of one worker looping every shape of a
    big dir serially while peers idle. A repro with no shape configs yields a
    single ``<repro.py>::SHAPE::__default__`` task (one default point, same as
    the un-sharded all_shapes=False/empty-configs branch).

    The task key wraps the repro.py file path (NOT the dir): the repro path
    output JSON, --update-perf, and --merge-into are all keyed by the bare
    repro.py path, so the worker benches one shape and the parent regroups the
    per-shape payloads back under that bare path (see
    ``_regroup_sharded_repro_results``). The worker still does a fresh
    torch._dynamo.reset() + compile per shape — sharding changes only the task
    GRANULARITY, never WHAT is measured.
    """
    from repro_harness import load_shape_configs

    tasks: list[str] = []
    for repro_file in repros:
        try:
            configs = load_shape_configs(str(repro_file))
        except Exception:
            configs = None
        if configs:
            for label in configs:
                tasks.append(_make_shape_task_key(str(repro_file), label))
        else:
            tasks.append(_make_shape_task_key(str(repro_file), _DEFAULT_SHAPE_TOKEN))
    return tasks


def _repro_shape_tasks_to_oracle_tasks(tasks: list[str]) -> list[str]:
    """Convert exact repro.py shape tasks to the oracle worker's dir tasks."""
    converted = []
    for task in tasks:
        repro_path_text, shape_label = _split_shape_task_key(task)
        repro_path = Path(repro_path_text)
        if repro_path.name != "repro.py":
            raise ValueError(
                f"benchmark-set task must resolve to repro.py, got {repro_path}"
            )
        if shape_label is None:
            raise ValueError(f"benchmark-set task is not shape-qualified: {task}")
        converted.append(_make_shape_task_key(str(repro_path.parent), shape_label))
    return converted


def _sort_shape_tasks_big_dirs_first(tasks: list[str]) -> list[str]:
    """Order sharded (path, shape) tasks so the biggest dirs drain first.

    Shared by the oracle and repro sharded paths. Groups a path's shape tasks
    contiguously but places the paths with the most shapes first: the worker
    pool pulls round-robin, so emitting the big paths' points up front lets all
    workers chew them in parallel from the start; the small single-shape paths
    drain at the end (cheap, no straggler tail).
    """
    from collections import Counter

    dir_task_count = Counter(_split_shape_task_key(t)[0] for t in tasks)
    return sorted(
        tasks,
        key=lambda k: (
            -dir_task_count[_split_shape_task_key(k)[0]],
            _split_shape_task_key(k)[0],
        ),
    )


_TASK_DURATION_LEDGER_SCHEMA_VERSION = 1


def _task_duration_key(task: str | Path, workload_kind: str, hardware_kind: str) -> str:
    """Return a stable ledger key for a queued benchmark task."""
    task_path_text, shape_label = _split_shape_task_key(str(task))
    stable_path = corpus_relative_path(task_path_text)
    if stable_path is None:
        stable_path = Path(task_path_text).resolve().as_posix()
    key = f"{hardware_kind}:{workload_kind}:{stable_path}"
    if shape_label is not None:
        key = _make_shape_task_key(key, shape_label)
    return key


def _load_task_duration_ledger(path: Path) -> dict:
    """Load and validate a task-duration ledger, or initialize a missing one."""
    if not path.exists():
        return {
            "schema_version": _TASK_DURATION_LEDGER_SCHEMA_VERSION,
            "tasks": {},
        }
    payload = json.loads(path.read_text())
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != _TASK_DURATION_LEDGER_SCHEMA_VERSION
        or not isinstance(payload.get("tasks"), dict)
    ):
        raise ValueError(
            "not a schema_version "
            f"{_TASK_DURATION_LEDGER_SCHEMA_VERSION} task-duration ledger"
        )
    return payload


def _sort_tasks_by_known_duration(
    tasks: list[str | Path],
    ledger: dict,
    workload_kind: str,
    hardware_kind: str,
) -> tuple[list[str | Path], int]:
    """Schedule known long tasks first and leave unknown task order stable."""
    entries = ledger["tasks"]
    decorated = []
    known = 0
    for index, task in enumerate(tasks):
        entry = entries.get(_task_duration_key(task, workload_kind, hardware_kind))
        if entry is not None:
            known += 1
            decorated.append((0, -entry["wall_time_s"], index, task))
        else:
            decorated.append((1, 0.0, index, task))
    decorated.sort(key=lambda item: item[:3])
    return [item[3] for item in decorated], known


def _record_task_duration(
    ledger: dict,
    *,
    task: str | Path,
    workload_kind: str,
    hardware_kind: str,
    wall_time_s: float,
    status: str,
) -> None:
    """Update a duration ledger from one completed worker task.

    The most recent run wins, so one past hang does not pin a task to the
    front of every later sweep. A failed run only raises the estimate: a task
    that crashed early says nothing about how long it takes to finish.
    """
    key = _task_duration_key(task, workload_kind, hardware_kind)
    previous = ledger["tasks"].get(key)
    if status != "ok" and previous is not None and previous["wall_time_s"] >= wall_time_s:
        return
    ledger["tasks"][key] = {"wall_time_s": float(wall_time_s), "status": status}


def _update_task_duration_ledger(path: Path, **record) -> None:
    """Record one finished task in the ledger file under an exclusive lock.

    Concurrent sweeps can share a ledger: the on-disk ledger is re-read under
    the lock, so one sweep never overwrites entries another one recorded.
    """
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f"{path.name}.lock")
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            ledger = _load_task_duration_ledger(path)
            _record_task_duration(ledger, **record)
            _atomic_write_json(path, ledger)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _regroup_sharded_repro_results(all_results: dict) -> dict:
    """Regroup per-(repro, shape) sharded payloads back under their repro.py path.

    With repro --all-shapes sharding the task unit is one
    ``<repro.py>::SHAPE::<label>`` key, and each worker returns a single-shape
    payload ``{<shape_label>: {compiled_us, ...}}``. Downstream consumers (the
    --output JSON schema, --update-perf, --merge-into, the gap roll-up) all
    expect ONE payload per repro.py keyed by the bare path, with every shape
    label merged inside it — byte-identical to the un-sharded in-worker-loop
    output. This merges all of a repro's shape payloads back into that shape.

    Bare repro.py keys (un-sharded, e.g. all_shapes=False) pass through
    unchanged: one key per repro, no separator.
    """
    merged: dict[str, dict] = {}
    for task_key, results in all_results.items():
        repro_path, _label = _split_shape_task_key(str(task_key))
        bucket = merged.setdefault(repro_path, {})
        if isinstance(results, dict):
            for label, point in results.items():
                bucket[_normalize_shape_label(label)] = point
    return merged


def _regroup_sharded_repro_failures(all_results: dict, failures: dict) -> dict:
    """Normalize per-(repro, shape) worker failures without losing point identity.

    A worker exception fails ONE (repro, shape) task keyed
    ``<repro.py>::SHAPE::<label>`` rather than the whole repro. Keep that
    qualification even when every selected point fails: a focused exact-shape
    rerun must not look like a whole-repro failure and delete unselected
    baseline points during ``--merge-into``.
    """
    regrouped: dict[str, dict] = {}
    for task_key, failure in failures.items():
        repro_path, label = _split_shape_task_key(str(task_key))
        # Un-sharded failure (no ::SHAPE:: suffix): pass through untouched.
        if label is None:
            regrouped[task_key] = failure
            continue
        regrouped[
            _make_shape_task_key(
                repro_path,
                _normalize_shape_label(label),
            )
        ] = failure
    return regrouped


def _regroup_sharded_oracle_failures(sharded_failures: dict) -> dict:
    """Regroup per-(dir,shape) WORKER EXCEPTIONS back under their dir name.

    With per-shape sharding a worker exception fails ONE (dir,shape) task
    (keyed ``<dir>::SHAPE::<label>``) rather than the whole dir. A raised shape
    would otherwise vanish from the per-dir timings file. This returns
    ``{dir_name -> {failed_shapes:[...], n_failed_shapes, example_error}}`` so
    the oracle output can account for every queued shape. The CALLER decides
    whether each dir is still priced (then the record is an annotation) or
    has no valid floor (then it folds into ``__failures__``), using the
    aggregator's authoritative priced-dir set rather than guessing here.

    Note: numerics/CUDAGraph-warning/no-oracle statuses are RETURNED by
    bench_oracle (not raised), so they already appear as invalid-status points
    in all_results and are handled by the aggregator; only genuine Python
    exceptions reach sharded_failures and this function.
    """
    by_dir: dict[str, dict] = {}
    for task_key, failure in sharded_failures.items():
        dir_path, label = _split_shape_task_key(str(task_key))
        dir_name = _oracle_dir_name(dir_path)
        entry = by_dir.setdefault(dir_name, {
            "failed_shapes": [],
            "n_failed_shapes": 0,
            "example_error": None,
        })
        if label is not None:
            entry["failed_shapes"].append(label)
        entry["n_failed_shapes"] += 1
        if entry["example_error"] is None and isinstance(failure, dict):
            entry["example_error"] = failure.get("error") or failure.get("reason")
    return by_dir


def find_repros(paths: list[Path]) -> list[Path]:
    """Resolve paths to individual repro.py files."""
    repros = []
    for p in paths:
        if p.is_file() and p.name.endswith(".py"):
            repros.append(p)
        elif p.is_dir():
            repros.extend(sorted(p.rglob("repro.py")))
    return repros


def find_oracle_dirs(paths: list[Path]) -> list[Path]:
    """Resolve paths to canonical dirs that contain an oracle (oracle*.py).

    In --oracles mode the worker loads the oracle module from the canonical
    *directory* (via oracle_harness._load_oracle_module), so the task unit is
    the directory, not a repro.py file. We pass the directory path itself.
    """
    dirs: list[Path] = []
    seen: set[str] = set()

    def _has_oracle(d: Path) -> bool:
        return (d / "oracle.py").exists() or bool(list(d.glob("oracle_*.py")))

    for p in paths:
        if p.is_dir():
            # A canonical dir directly, or a parent containing many of them.
            if _has_oracle(p):
                candidates = [p]
            else:
                candidates = [c.parent for c in sorted(p.rglob("oracle.py"))]
                candidates += [
                    c.parent for c in sorted(p.rglob("oracle_*.py"))
                ]
        elif p.is_file() and p.name == "repro.py":
            candidates = [p.parent]
        else:
            continue
        for c in candidates:
            key = str(c.resolve())
            if key not in seen and _has_oracle(c):
                seen.add(key)
                dirs.append(c)
    return dirs


def find_full_graphs(paths: list[Path]) -> list[Path]:
    """Resolve paths to saved full_graph_*.py files."""
    graphs = []
    seen = set()
    for p in paths:
        if p.is_file():
            candidates = [p]
        elif p.is_dir():
            candidates = sorted(p.rglob("full_graph_*.py"))
        else:
            continue

        for candidate in candidates:
            if (
                candidate.is_file()
                and candidate.name.startswith("full_graph_")
                and candidate.suffix == ".py"
            ):
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    graphs.append(candidate)
    return graphs


def _task_display_name(task_path: str) -> str:
    # Sharded oracle task keys carry a ::SHAPE::<label> suffix; show dir[label].
    dir_part, shape_label = _split_shape_task_key(str(task_path))
    if shape_label is not None:
        base = Path(dir_part).name
        if shape_label == _DEFAULT_SHAPE_TOKEN:
            return base
        return f"{base}[{shape_label}]"
    path = Path(task_path)
    if path.name == "repro.py":
        return path.parent.name
    if path.is_dir():
        return path.name
    if path.name.startswith("full_graph_") and path.suffix == ".py":
        try:
            from full_graph_harness import infer_full_graph_source

            source = infer_full_graph_source(path)
            parts = [
                source.get("kind"),
                source.get("suite"),
                source.get("mode"),
                source.get("model"),
                source.get("graph"),
            ]
            return "/".join(str(part) for part in parts if part)
        except Exception:
            pass
    return f"{path.parent.name}/{path.name}"


def _benchmark_entry_name(entry) -> str | None:
    if isinstance(entry, str):
        return entry
    if not isinstance(entry, dict):
        return None
    return entry.get("repro") or entry.get("name")


_BENCHMARK_SHAPE_SELECTORS = ("shape", "shape_labels", "shape_hashes")


@dataclasses.dataclass(frozen=True)
class BenchmarkSetSelection:
    """Resolved benchmark manifest with exact point tasks."""

    repros: tuple[Path, ...]
    tasks: tuple[str, ...]
    partial_repros: tuple[str, ...]
    n_entries: int

    @property
    def n_repros(self) -> int:
        return len(self.repros)

    @property
    def n_points(self) -> int:
        return len(self.tasks)


def _benchmark_entry_selector(
    entry,
    *,
    entry_index: int,
) -> tuple[str, tuple[str, ...]] | None:
    """Validate and return one exact-shape selector from a manifest entry."""
    if not isinstance(entry, dict):
        return None

    selectors = [key for key in _BENCHMARK_SHAPE_SELECTORS if key in entry]
    if len(selectors) > 1:
        raise ValueError(
            f"benchmark entry {entry_index} specifies multiple shape selectors "
            f"{selectors}; use exactly one of "
            f"{', '.join(_BENCHMARK_SHAPE_SELECTORS)}"
        )
    if not selectors:
        return None

    selector = selectors[0]
    value = entry[selector]
    if selector == "shape":
        if value is None:
            # Legacy manifests used null for an unqualified/default entry.
            # Preserve their old whole-repro expansion semantics.
            return None
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"benchmark entry {entry_index} field 'shape' must be a "
                "non-empty string"
            )
        values = (value,)
    else:
        if (
            not isinstance(value, list)
            or not value
            or any(not isinstance(item, str) or not item for item in value)
        ):
            raise ValueError(
                f"benchmark entry {entry_index} field {selector!r} must be a "
                "non-empty list of non-empty strings"
            )
        values = tuple(value)
    return selector, values


def _read_benchmark_set_entries(benchmark_set: Path) -> list:
    data = json.loads(benchmark_set.read_text())
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        raise ValueError(f"{benchmark_set} must contain a JSON object or list")
    entries = data.get("patterns")
    if entries is None:
        entries = data.get("benchmarks")
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise ValueError(f"{benchmark_set} benchmark entries must be a list")
    return entries


def _resolve_benchmark_entries(
    benchmark_set: Path,
    *,
    canonical_dir: Path,
) -> tuple[list[tuple[Path, tuple[str, tuple[str, ...]] | None]], int]:
    entries = _read_benchmark_set_entries(benchmark_set)
    resolved = []
    missing = []
    for index, entry in enumerate(entries):
        name = _benchmark_entry_name(entry)
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"benchmark entry {index} must be a repro name string or an "
                "object with a non-empty 'name' or 'repro'"
            )
        selector = _benchmark_entry_selector(entry, entry_index=index)
        repro_path = canonical_dir / name / "repro.py"
        if repro_path.exists():
            resolved.append((repro_path, selector))
        else:
            missing.append(name)
    if missing:
        preview = ", ".join(missing[:10])
        suffix = f" and {len(missing) - 10} more" if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"{benchmark_set} references {len(missing)} missing canonical repros: "
            f"{preview}{suffix}"
        )
    return resolved, len(entries)


def _canonical_shape_hash_labels(repro_path: Path) -> dict[str, str]:
    """Map exact shape hashes to labels generated from canonical shapes.json."""
    shapes_path = repro_path.parent / "shapes.json"
    if not shapes_path.exists():
        raise ValueError(
            f"cannot resolve shape_hashes for {repro_path}: "
            f"{shapes_path} does not exist"
        )

    data = json.loads(shapes_path.read_text())
    points = data.get("points") if isinstance(data, dict) else None
    if not isinstance(points, list):
        raise ValueError(
            f"cannot resolve shape_hashes for {repro_path}: "
            f"{shapes_path} has no canonical 'points' list"
        )

    labels: dict[str, str] = {}
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise ValueError(f"{shapes_path} point {index} must be an object")
        shape_hash = point.get("shape_hash")
        if not isinstance(shape_hash, str) or not shape_hash:
            raise ValueError(
                f"{shapes_path} point {index} has no non-empty shape_hash"
            )
        models = point.get("models") or {}
        if not isinstance(models, dict):
            raise ValueError(f"{shapes_path} point {index} models must be an object")
        first_model = next(iter(models), "")
        model_short = first_model.rsplit("/", 1)[-1] if first_model else ""
        label = f"{model_short}_{shape_hash}" if model_short else shape_hash
        if shape_hash in labels:
            raise ValueError(
                f"{shapes_path} contains duplicate shape_hash {shape_hash!r}; "
                "canonical hash selection would be ambiguous"
            )
        labels[shape_hash] = _normalize_shape_label(label)
    return labels


def _filter_exact_shape_tasks(
    tasks: list[str],
    requested_labels: dict[str, set[str] | None],
) -> list[str]:
    """Filter expanded all-shapes tasks and fail on every unresolved label."""
    selected = []
    matched = {repro_path: set() for repro_path in requested_labels}
    for task in tasks:
        repro_path, task_label = _split_shape_task_key(task)
        if repro_path not in requested_labels:
            continue
        wanted = requested_labels[repro_path]
        normalized = _normalize_shape_label(task_label or "default")
        if wanted is None or normalized in wanted:
            selected.append(task)
            matched[repro_path].add(normalized)

    unresolved = []
    for repro_path, wanted in requested_labels.items():
        if wanted is None:
            if not matched[repro_path]:
                unresolved.append(f"{repro_path}: no expanded shape points")
            continue
        missing = sorted(wanted - matched[repro_path])
        if missing:
            unresolved.append(f"{repro_path}: {', '.join(missing)}")
    if unresolved:
        raise ValueError(
            "benchmark manifest requested shape selectors that did not resolve "
            "exactly after all-shapes expansion: " + "; ".join(unresolved)
        )
    return selected


def load_benchmark_set_selection(
    benchmark_set: Path,
    *,
    canonical_dir: Path = Path("repros/canonical"),
) -> BenchmarkSetSelection:
    """Resolve a benchmark manifest to exact sharded shape tasks."""
    resolved, n_entries = _resolve_benchmark_entries(
        benchmark_set,
        canonical_dir=canonical_dir,
    )
    repros = tuple(sorted({repro_path for repro_path, _selector in resolved}))
    requested_labels: dict[str, set[str] | None] = {}
    hash_label_cache: dict[Path, dict[str, str]] = {}

    for repro_path, selector in resolved:
        key = str(repro_path)
        if selector is None:
            requested_labels[key] = None
            continue
        if key in requested_labels and requested_labels[key] is None:
            continue

        selector_name, selector_values = selector
        labels = requested_labels.setdefault(key, set())
        assert labels is not None
        if selector_name == "shape_hashes":
            if repro_path not in hash_label_cache:
                hash_label_cache[repro_path] = _canonical_shape_hash_labels(repro_path)
            hash_labels = hash_label_cache[repro_path]
            missing_hashes = [
                shape_hash
                for shape_hash in selector_values
                if shape_hash not in hash_labels
            ]
            if missing_hashes:
                raise ValueError(
                    f"{repro_path} does not contain requested canonical "
                    f"shape_hashes: {', '.join(missing_hashes)}"
                )
            labels.update(hash_labels[shape_hash] for shape_hash in selector_values)
        else:
            labels.update(_normalize_shape_label(value) for value in selector_values)

    expanded = _expand_repro_shape_tasks(list(repros))
    tasks = _filter_exact_shape_tasks(expanded, requested_labels)
    return BenchmarkSetSelection(
        repros=repros,
        tasks=tuple(tasks),
        partial_repros=tuple(
            sorted(
                repro_path
                for repro_path, labels in requested_labels.items()
                if labels is not None
            )
        ),
        n_entries=n_entries,
    )


def load_benchmark_set(
    benchmark_set: Path,
    *,
    canonical_dir: Path = Path("repros/canonical"),
) -> tuple[list[Path], int]:
    """Load unique repro paths while validating benchmark manifest syntax."""
    resolved, n_entries = _resolve_benchmark_entries(
        benchmark_set,
        canonical_dir=canonical_dir,
    )
    return sorted({repro_path for repro_path, _selector in resolved}), n_entries


def _filter_gpus(gpus: list[dict[str, str]], selected: str | None) -> list[dict[str, str]]:
    if not selected:
        return gpus

    wanted = {item.strip() for item in selected.split(",") if item.strip()}
    if not wanted:
        return gpus

    return [gpu for gpu in gpus if gpu["index"] in wanted]


# --- GPU clock locking -----------------------------------------------------
#
# WHY: GPU SM-clock boost/ramp variance is a benchmark-noise source. It inflates
# per-kernel/per-point spread; min-of-N timing + per-model rollup absorb most of
# it, but pinning the SM clock removes the variance at the source — most valuable
# for the per-kernel and genai-micro numbers where there's no rollup to smooth it.
#
# Empirically verified (2026-06-23, 4x B200):
#   - `sudo nvidia-smi -pm 1` (persistence) + `sudo nvidia-smi -lgc <min>,<max>`
#     works (passwordless sudo present on this box).
#   - 1965 MHz is a valid bin but an OPPORTUNISTIC boost the B200 CANNOT sustain
#     under load: even locked to 1965,1965 the achieved clock under load is 1852.
#     The highest SUSTAINABLE bin is 1852 MHz — locked to 1852,1852 the clock
#     holds a rock-steady 1852 under sustained load on all 4 GPUs (throttle reason
#     0x00). Hence the DEFAULT lock target is 1852, NOT the max boost bin.
#   - Reset with `sudo nvidia-smi -rgc`.
#
# NON-BLOCKING CONTRACT (critical): clock locking is a best-effort optimization,
# never a hard dependency. ANY failure (no sudo, permission denied, nvidia-smi
# missing, non-NVIDIA box, a GPU rejecting the set, CI) must emit a stderr WARNING
# and let the sweep continue with default clocks. Nothing here ever raises,
# aborts, or sys.exits. We use `sudo -n` (non-interactive) so a password prompt
# fails fast rather than hanging the sweep.
#
# VERIFY via the set-command's own returncode/stderr, NOT --query-gpu: the lock
# fields read N/A / deprecated on this driver. The reliable success signal is the
# `-lgc` returncode + stderr ("GPU clocks set to ..." vs "does not have
# permission"). We do NOT treat a low sampled idle clock as failure — idle GPUs
# float down; the lock governs the under-load clock.

def _run_clock_cmd(cmd: list[str]) -> subprocess.CompletedProcess | None:
    """Run a sudo/nvidia-smi command non-interactively, never raising.

    Returns the CompletedProcess on success-or-controlled-failure, or None if the
    command could not even be launched (e.g. sudo/nvidia-smi missing). Callers
    inspect .returncode / .stderr; a None or non-zero return is a warn-and-continue
    signal, never an error.
    """
    try:
        return subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
    except Exception as exc:  # FileNotFoundError, TimeoutExpired, OSError, ...
        print(
            f"[clock-lock] WARNING: command failed to launch ({' '.join(cmd)}): "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return None


def _lock_gpu_clocks(indices: list[str], mhz: int) -> set[str]:
    """Best-effort lock the SM clock of the given GPU indices to ``mhz``.

    Returns the set of indices we successfully locked (possibly empty). NEVER
    raises and NEVER aborts the process: every failure path only warns to stderr.
    """
    if not indices:
        return set()

    # Persistence mode once (keeps the driver loaded so the lock sticks). A
    # failure here is non-fatal — try the per-GPU lock anyway and let it report.
    pm = _run_clock_cmd(["sudo", "-n", "nvidia-smi", "-pm", "1"])
    if pm is None or pm.returncode != 0:
        detail = (pm.stderr or "").strip() if pm is not None else "could not launch sudo/nvidia-smi"
        print(
            "[clock-lock] WARNING: could not enable persistence mode "
            f"(-pm 1): {detail or 'non-zero exit'}",
            file=sys.stderr,
        )

    locked: set[str] = set()
    for idx in indices:
        # Per-GPU -i is safest: one rejecting GPU doesn't block the others.
        res = _run_clock_cmd(
            ["sudo", "-n", "nvidia-smi", "-lgc", f"{mhz},{mhz}", "-i", str(idx)]
        )
        if res is not None and res.returncode == 0:
            # Success signal is the returncode (stderr message wording varies by
            # driver; "GPU clocks set to ..." goes to stdout on this box).
            locked.add(str(idx))
        else:
            detail = (res.stderr or res.stdout or "").strip() if res is not None else "could not launch sudo/nvidia-smi"
            print(
                f"[clock-lock] WARNING: failed to lock GPU {idx} to {mhz}MHz: "
                f"{detail or 'non-zero exit'}",
                file=sys.stderr,
            )

    if locked:
        print(
            f"[clock-lock] locked {len(locked)}/{len(indices)} GPUs to {mhz}MHz",
            file=sys.stderr,
        )
    else:
        print(
            "[clock-lock] unavailable (no sudo / permission) — running with "
            "default clocks; per-kernel variance will be higher",
            file=sys.stderr,
        )
    return locked


def _reset_gpu_clocks(indices: set[str]) -> None:
    """Best-effort reset (un-lock) the SM clock of the given GPU indices.

    Only call with indices we actually locked. NEVER raises; reset failure only
    warns so a teardown problem can't mask the sweep's real result.
    """
    if not indices:
        return
    reset_ok = 0
    for idx in sorted(indices):
        res = _run_clock_cmd(["sudo", "-n", "nvidia-smi", "-rgc", "-i", str(idx)])
        if res is not None and res.returncode == 0:
            reset_ok += 1
        else:
            detail = (res.stderr or res.stdout or "").strip() if res is not None else "could not launch sudo/nvidia-smi"
            print(
                f"[clock-lock] WARNING: failed to reset GPU {idx} clocks: "
                f"{detail or 'non-zero exit'}",
                file=sys.stderr,
            )
    print(
        f"[clock-lock] reset {reset_ok}/{len(indices)} GPUs to default clocks",
        file=sys.stderr,
    )


def _compute_worker_count(
    *,
    num_repros: int,
    num_gpus: int,
    max_workers: int | None,
    workers_per_gpu: int | None,
    workload_kind: str | None = None,
) -> tuple[int, int]:
    """Return (worker_count, effective_workers_per_gpu)."""
    if num_gpus <= 0:
        raise ValueError("No matching GPUs found")
    if max_workers is not None and max_workers < 1:
        raise ValueError("--max-workers must be >= 1")
    if workers_per_gpu is not None and workers_per_gpu < 1:
        raise ValueError("--workers-per-gpu must be >= 1")
    if num_repros <= 0:
        return 0, workers_per_gpu or 1

    if workers_per_gpu is None:
        if max_workers is None:
            # Default: parallelize compilation across workers. Timing serializes
            # on the per-GPU lock, but COMPILING workers still allocate GPU memory
            # (tracing / autotune / intermediates), so the safe default depends on
            # per-worker memory:
            #   - repro/oracle kernels: tiny footprint -> pack several per GPU,
            #     bounded by CPU cores (the real ceiling on compile parallelism).
            #   - full model graphs: a single compile can hold large GPU memory;
            #     N concurrent model compiles can co-resident-OOM -> stay conservative.
            #     (A memory-aware packer that measures per-graph footprint is future work.)
            if workload_kind == "full_graph":
                effective_workers_per_gpu = 1
            else:
                try:
                    n_cores = len(os.sched_getaffinity(0))
                except AttributeError:
                    n_cores = os.cpu_count() or num_gpus
                cores_per_gpu = max(1, n_cores // num_gpus)
                effective_workers_per_gpu = max(1, min(4, cores_per_gpu))
        else:
            effective_workers_per_gpu = max(1, (max_workers + num_gpus - 1) // num_gpus)
    else:
        effective_workers_per_gpu = workers_per_gpu

    worker_capacity = num_gpus * effective_workers_per_gpu
    requested_workers = max_workers if max_workers is not None else worker_capacity
    return min(requested_workers, worker_capacity, num_repros), effective_workers_per_gpu


def _results_payload(
    all_results: dict,
    failures: dict | None = None,
    summary: dict | None = None,
    metadata: dict | None = None,
) -> dict:
    """Return the JSON payload for --output.

    Top-level repro-path keys remain the success result schema consumed by
    bench_report.py. Failure/summary metadata lives under reserved keys so a
    partially failed sweep is resumable and diagnosable without breaking the
    existing happy-path consumers.
    """
    payload = {}
    if metadata:
        payload["_metadata"] = metadata
    payload.update(all_results)
    if failures:
        payload["__failures__"] = failures
    if summary:
        payload["__summary__"] = summary
    return payload


def _metric_result_items(results: dict):
    """Yield only per-shape/per-run metric entries from one result payload."""
    for label, result in results.items():
        if label in _RESERVED_RESULT_LABELS:
            continue
        if isinstance(result, dict):
            yield label, result


def _uniform_compile_policy(results: dict) -> dict | None:
    """Return one point policy, or None when a payload mixes policies."""
    policy = None
    saw_point = False
    for _label, result in _metric_result_items(results):
        point_policy = result.get("compile_policy", {})
        if not isinstance(point_policy, dict):
            raise ValueError("result compile_policy must be an object")
        if not saw_point:
            policy = point_policy
            saw_point = True
        elif point_policy != policy:
            return None
    return dict(policy or {})


def _compile_policy_allows_overlay(
    prior_results: dict,
    incoming_results: dict,
) -> bool:
    """Whether partial incoming results can retain prior shape measurements."""
    for results in (prior_results, incoming_results):
        for _label, result in _metric_result_items(results):
            policy = result.get("compile_policy", {})
            if not isinstance(policy, dict):
                raise ValueError("result compile_policy must be an object")
    # Policies are point-local: incoming labels replace matching prior labels,
    # while unmeasured labels retain their own recorded policy.
    return True


def _tagged_perf_context_allows_overlay(
    prior_results: dict,
    incoming_results: dict,
    incoming_config: dict,
) -> bool:
    """Whether a perf tag can retain shapes not present in this partial run."""
    if not _compile_policy_allows_overlay(
        prior_results,
        incoming_results,
    ):
        return False
    expected_config = semantic_benchmark_config(incoming_config)
    for _label, result in _metric_result_items(prior_results):
        stored_config = result.get("benchmark_config", {})
        if not isinstance(stored_config, dict):
            raise ValueError("stored benchmark_config must be an object")
        if semantic_benchmark_config(stored_config) != expected_config:
            return False
    return True


def _success_items(payload: dict):
    for key, value in payload.items():
        if key not in _RESERVED_TOP_LEVEL_KEYS:
            yield key, value


def _infer_workload_kind_from_payload(
    successes: dict,
    failures: dict | None = None,
) -> str | None:
    saw_full_graph = False
    saw_repro = False

    def record_path(path: str) -> None:
        nonlocal saw_full_graph, saw_repro
        name = Path(path).name
        if name.startswith("full_graph_") and name.endswith(".py"):
            saw_full_graph = True
        elif name == "repro.py":
            saw_repro = True

    for key, value in successes.items():
        record_path(str(key))
        if not isinstance(value, dict):
            continue
        if "__graph__" in value:
            saw_full_graph = True
        else:
            saw_repro = True

    for key, value in (failures or {}).items():
        record_path(str(key))
        if isinstance(value, dict):
            repro = value.get("repro")
            if repro:
                record_path(str(repro))

    if saw_full_graph and not saw_repro:
        return "full_graph"
    if saw_repro and not saw_full_graph:
        return "repro"
    if saw_full_graph and saw_repro:
        return "mixed"
    return None


def _git_query(args: list[str], *, cwd: str | None = None) -> str | None:
    """Run a read-only ``git`` query, returning stripped stdout or None.

    Fully defensive: any failure (git missing, not a repo, timeout, non-zero
    exit) returns None so a metadata helper never crashes a bench run. These are
    pure reads (``rev-parse`` / ``symbolic-ref``); they never mutate the repo.
    """
    import subprocess

    try:
        proc = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=cwd,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    return out or None


def _pytorch_provenance() -> tuple[str | None, str | None]:
    """Resolve (pytorch_commit, pytorch_ref) for the torch being benchmarked.

    Strategy:
      1. Locate the pytorch source tree via ``torch.__file__`` and ask git for
         HEAD (the exact commit) and the branch/ref it is on. ``git`` walks up to
         the enclosing ``.git`` automatically, so running it from the torch
         package dir resolves a source checkout (e.g. /tmp/pytorch-work/torch ->
         /tmp/pytorch-work/.git).
      2. Detached HEAD: ``symbolic-ref`` fails, so the ref is recorded as
         ``"DETACHED"`` (the commit is still captured).
      3. Installed wheel (no git checkout): fall back to
         ``torch.version.git_version`` for the commit and ``pytorch_ref = None``.
      4. torch not importable at all: return ``(None, None)``.

    Never raises — this feeds run metadata and must not abort a bench.
    """
    try:
        import torch
    except Exception:
        return None, None

    torch_file = getattr(torch, "__file__", None)
    torch_src = None
    if torch_file:
        try:
            from pathlib import Path as _Path

            torch_src = str(_Path(torch_file).resolve().parent)
        except Exception:
            torch_src = None

    commit = None
    ref = None
    if torch_src:
        commit = _git_query(["rev-parse", "HEAD"], cwd=torch_src)
        if commit is not None:
            # It's a git checkout. Resolve the branch/ref. abbrev-ref returns
            # the literal "HEAD" when detached; treat that (and a failed
            # symbolic-ref) as a detached HEAD.
            ref = _git_query(["symbolic-ref", "--short", "-q", "HEAD"], cwd=torch_src)
            if ref is None:
                abbrev = _git_query(["rev-parse", "--abbrev-ref", "HEAD"], cwd=torch_src)
                ref = "DETACHED" if (abbrev is None or abbrev == "HEAD") else abbrev

    if commit is None:
        # Not a git checkout (installed wheel) — fall back to the SHA baked into
        # the wheel by the build, with no branch context.
        commit = getattr(getattr(torch, "version", None), "git_version", None) or None
        ref = None

    return commit, ref


def _run_metadata(
    *,
    workload_kind: str | None,
    n_results: int,
    n_repros: int | None = None,
    extra_inductor_config: dict | None = None,
    hardware_metadata: dict | None = None,
) -> dict:
    commit = _git_query(["rev-parse", "HEAD"]) or ""
    pytorch_commit, pytorch_ref = _pytorch_provenance()
    metadata = {
        "schema_version": 1,
        "tool": "scripts/bench_parallel.py",
        # better-benchmark repo commit (the bench tooling). Kept as "commit" for
        # back-compat with existing _metadata consumers (results/b200/_stamp.py,
        # the merge path, and tests). The pytorch provenance is separate below.
        "commit": commit,
        # The pytorch under test: commit (exact SHA) + ref (branch/tag the commit
        # was HEAD of — disambiguates a MOVING branch, since a SHA alone becomes
        # an orphan hash once the branch advances). null when torch is an
        # installed wheel / not a git checkout.
        "pytorch_commit": pytorch_commit,
        "pytorch_ref": pytorch_ref,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_repros": n_results if n_repros is None else n_repros,
        "n_results": n_results,
    }
    if workload_kind:
        metadata["workload_kind"] = workload_kind
    if extra_inductor_config:
        metadata["inductor_config"] = extra_inductor_config
    if hardware_metadata:
        metadata.update(hardware_metadata)
    return metadata


def _failure_status_counts(failures: dict | None) -> tuple[int, int]:
    """Return (failed, skipped) counts from a failure map."""
    failures = failures or {}
    skipped = sum(
        1
        for failure in failures.values()
        if isinstance(failure, dict) and failure.get("status") == "skipped"
    )
    return len(failures) - skipped, skipped


def _atomic_write_json(path: Path, payload: dict) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp:
        json.dump(payload, tmp, indent=2)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def _build_run_summary(
    *,
    point_total: int,
    point_ok: int,
    point_failed: int,
    point_skipped: int,
    elapsed: float,
    repro_total: int | None = None,
    repro_ok: int | None = None,
    repro_failed: int | None = None,
    repro_skipped: int | None = None,
) -> dict:
    """Build a summary without conflating sharded points and repro families."""
    point_counts = {
        "total": point_total,
        "ok": point_ok,
        "failed": point_failed,
        "skipped": point_skipped,
    }
    repro_counts = {
        "total": point_total if repro_total is None else repro_total,
        "ok": point_ok if repro_ok is None else repro_ok,
        "failed": point_failed if repro_failed is None else repro_failed,
        "skipped": point_skipped if repro_skipped is None else repro_skipped,
    }
    return {
        # Preserve the established top-level repro-family accounting. Exact
        # shape-point counts live under ``points``.
        **repro_counts,
        "elapsed_s": elapsed,
        "points": point_counts,
        "repros": repro_counts,
    }


def _repro_status_counts(
    all_results: dict,
    failures: dict,
    *,
    total: int,
) -> tuple[int, int, int, int]:
    """Return ``(total, ok, failed, skipped)`` for regrouped repro families."""
    succeeded = set(all_results)
    failed_repros = set()
    skipped_repros = set()
    for task_key, failure in failures.items():
        repro_path, _label = _split_shape_task_key(str(task_key))
        if repro_path in succeeded:
            continue
        if isinstance(failure, dict) and failure.get("status") == "skipped":
            if repro_path not in failed_repros:
                skipped_repros.add(repro_path)
        else:
            failed_repros.add(repro_path)
            skipped_repros.discard(repro_path)
    return total, len(succeeded), len(failed_repros), len(skipped_repros)


def _point_status_counts(
    all_results: dict,
    failures: dict,
) -> tuple[int, int, int, int]:
    """Return ``(total, ok, failed, skipped)`` from a regrouped payload."""
    ok = sum(
        1
        for results in all_results.values()
        if isinstance(results, dict)
        for _label, _result in _metric_result_items(results)
    )
    failed = 0
    skipped = 0
    for task_key, failure in failures.items():
        _repro_path, label = _split_shape_task_key(str(task_key))
        point_count = 1
        if label is None and isinstance(failure, dict):
            failed_shapes = failure.get("failed_shapes")
            if isinstance(failed_shapes, list) and failed_shapes:
                point_count = len(failed_shapes)
        if isinstance(failure, dict) and failure.get("status") == "skipped":
            skipped += point_count
        else:
            failed += point_count
    return ok + failed + skipped, ok, failed, skipped


def _merge_repro_scopes(
    requested_tasks: set[str],
    completed_tasks: set[str],
    partial_repros: set[str],
) -> tuple[set[str], set[str], set[str]]:
    """Classify requested families as partial, complete, or incomplete."""
    requested_by_repro: dict[str, set[str]] = {}
    for task in requested_tasks:
        repro_path, _label = _split_shape_task_key(task)
        requested_by_repro.setdefault(repro_path, set()).add(task)

    incomplete_repros = {
        repro_path
        for repro_path, tasks in requested_by_repro.items()
        if not tasks.issubset(completed_tasks)
    }
    effective_partial = set(partial_repros) | incomplete_repros
    complete_repros = set(requested_by_repro) - effective_partial
    return effective_partial, complete_repros, incomplete_repros


def _write_results_output(
    output_path: Path,
    all_results: dict,
    failures: dict,
    *,
    total: int,
    done: int,
    failed: int,
    elapsed: float,
    skipped: int = 0,
    workload_kind: str | None = None,
    repro_total: int | None = None,
    repro_done: int | None = None,
    repro_failed: int | None = None,
    repro_skipped: int | None = None,
    extra_inductor_config: dict | None = None,
    config_metadata: dict | None = None,
    hardware_metadata: dict | None = None,
):
    summary = _build_run_summary(
        point_total=total,
        point_ok=done,
        point_failed=failed,
        point_skipped=skipped,
        elapsed=elapsed,
        repro_total=repro_total,
        repro_ok=repro_done,
        repro_failed=repro_failed,
        repro_skipped=repro_skipped,
    )
    metadata = _run_metadata(
        workload_kind=workload_kind,
        n_results=summary["repros"]["ok"],
        n_repros=summary["repros"]["ok"],
        extra_inductor_config=extra_inductor_config,
        hardware_metadata=hardware_metadata,
    )
    metadata["benchmark_config"] = dict(config_metadata or {})
    _sync_numerics_check_metadata(metadata)
    _atomic_write_json(
        output_path,
        _results_payload(
            all_results,
            failures,
            summary,
            metadata,
        ),
    )


def _oracle_dir_name(task_key: str) -> str:
    """Canonical dir basename for an oracle task key (a dir path).

    Tolerates a sharded ``::SHAPE::<label>`` suffix (results are regrouped to
    bare dir paths before aggregation, but strip defensively).
    """
    dir_part, _label = _split_shape_task_key(str(task_key))
    path = Path(dir_part)
    return path.parent.name if path.name == "repro.py" else path.name


def _median(values: list[float]) -> float:
    """Median of a non-empty numeric list."""
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def _aggregate_oracle_timings(all_results: dict) -> dict:
    """Flatten per-dir oracle bench results into the model-tool timings schema.

    model_graph_accounting.py --timings consumes {dir_name -> {...}}. Each
    point is keyed by SHAPE HASH (the trailing underscore token of the result
    label, which is ``<model>_<shape_hash[:8]>``) so the model tool can match
    each occurrence to the oracle timing for ITS shape. A dir's shape points
    can span ~144x (e.g. 7us..1069us), so booking every occurrence at a single
    per-dir number badly mis-prices the roll-up.

    Emits per dir:
      - ``points_by_shape``: {shape_hash -> {oracle_us, compile_us,
        compile_fullgraph, status, ratio, fallback}} — the authoritative
        per-shape data the roll-up uses.
      - ``points``: the original {label -> {...}} dict (back-compat).
      - ``oracle_us`` / ``compile_us``: representative MEDIAN across valid
        points (fallback only, used when an occurrence's shape_hash has no
        timed point; NOT the floor for matched occurrences).

    Floor validity excludes ``_INVALID_STATUSES`` AND ``BAD_ORACLE`` (an oracle
    slower than compile is not a valid floor). Dirs with no valid point are
    NOT silently dropped: they are recorded under the top-level ``__failures__``
    key with a reason, so the file accounts for every processed dir.
    """
    from oracle_harness import _INVALID_STATUSES

    # Local exclusion set; do not mutate the shared frozenset.
    floor_excluded = _INVALID_STATUSES | {"BAD_ORACLE"}

    # Sharding pre-pass: per-(dir,shape) tasks produce many result payloads
    # that map to the SAME dir. Merge their per-shape label entries into one
    # payload per dir BEFORE pricing, so each dir is aggregated once (a plain
    # ``flat[dir]=entry`` would otherwise let the last shape clobber the rest).
    # Bare dir keys (un-sharded) pass through unchanged: one key per dir.
    merged: dict[str, dict] = {}
    for task_key, results in all_results.items():
        dir_name = _oracle_dir_name(str(task_key))
        bucket = merged.setdefault(dir_name, {})
        if isinstance(results, dict):
            for label, point in results.items():
                # Copy only per-shape metric entries (dict-valued labels), the
                # same items _metric_result_items downstream will price.
                if isinstance(point, dict):
                    bucket[label] = point
    all_results = merged

    flat: dict[str, dict] = {}
    failures: dict[str, dict] = {}
    for task_key, results in all_results.items():
        dir_name = _oracle_dir_name(str(task_key))
        points: dict[str, dict] = {}
        points_by_shape: dict[str, dict] = {}
        valid_us: list[float] = []
        valid_compile: list[float] = []
        n_total_points = 0
        n_bad_oracle = 0
        compile_policies = []
        for label, point in _metric_result_items(results):
            n_total_points += 1
            status = point.get("status")
            us = point.get("oracle_us")
            compile_us = point.get("compile_us")
            ratio = point.get("ratio")
            point_policy = point.get("compile_policy", {})
            if not isinstance(point_policy, dict):
                raise ValueError(
                    f"{dir_name}[{label}] compile_policy must be an object"
                )
            compile_policies.append(point_policy)
            # dispatch.fallback marks a cross-hardware fallback (no matching
            # tuned impl for the running GPU); preserve it for visibility.
            fallback = None
            dispatch = point.get("dispatch")
            if isinstance(dispatch, dict):
                fallback = dispatch.get("fallback")
            points[label] = {
                "oracle_us": us,
                "compile_us": compile_us,
                "compile_fullgraph": point.get("compile_fullgraph"),
                "ratio": ratio,
                "status": status,
            }
            if point_policy:
                points[label]["compile_policy"] = point_policy
            # Key per-shape data by the trailing shape-hash token of the label.
            shape_hash = label.rsplit("_", 1)[-1]
            shape_entry = {
                "oracle_us": us,
                "compile_us": compile_us,
                "compile_fullgraph": point.get("compile_fullgraph"),
                "ratio": ratio,
                "status": status,
                "fallback": fallback,
            }
            if point_policy:
                shape_entry["compile_policy"] = point_policy
            existing = points_by_shape.get(shape_hash)
            # If two labels collapse to the same shape_hash, keep the valid /
            # faster oracle point (prefer a usable floor over a bad one).
            if existing is None or _prefer_shape_point(shape_entry, existing,
                                                        floor_excluded):
                points_by_shape[shape_hash] = shape_entry
            if status == "BAD_ORACLE":
                n_bad_oracle += 1
            if status not in floor_excluded and isinstance(us, (int, float)):
                valid_us.append(us)
                if isinstance(compile_us, (int, float)):
                    valid_compile.append(compile_us)
        if not valid_us:
            # Account for the dir instead of dropping it.
            if n_total_points == 0:
                reason = "no_points"
            elif n_bad_oracle == n_total_points:
                reason = "all_bad_oracle"
            else:
                reason = "no_valid_point"
            failures[dir_name] = {
                "reason": reason,
                "n_points": n_total_points,
                "n_bad_oracle": n_bad_oracle,
                "points": points,
            }
            continue
        entry = {
            # Representative fallback value: MEDIAN (not min) of valid points.
            "oracle_us": round(_median(valid_us), 2),
            "n_points": len(valid_us),
            "points": points,
            "points_by_shape": points_by_shape,
        }
        if valid_compile:
            entry["compile_us"] = round(_median(valid_compile), 2)
        if compile_policies and all(
            policy == compile_policies[0]
            for policy in compile_policies[1:]
        ) and compile_policies[0]:
            entry["compile_policy"] = compile_policies[0]
        flat[dir_name] = entry
    if failures:
        flat["__failures__"] = failures
    return flat


def _prefer_shape_point(candidate: dict, existing: dict, floor_excluded) -> bool:
    """True if ``candidate`` is a better per-shape point than ``existing``.

    Prefer a floor-valid point over an invalid one; among two valid points
    prefer the faster oracle (the achievable floor for that shape).
    """
    cand_us = candidate.get("oracle_us")
    exist_us = existing.get("oracle_us")
    cand_valid = (candidate.get("status") not in floor_excluded
                  and isinstance(cand_us, (int, float)))
    exist_valid = (existing.get("status") not in floor_excluded
                   and isinstance(exist_us, (int, float)))
    if cand_valid != exist_valid:
        return cand_valid
    if cand_valid and exist_valid:
        return cand_us < exist_us
    # Both invalid: keep whichever has a numeric oracle_us, else keep existing.
    return isinstance(cand_us, (int, float)) and not isinstance(exist_us, (int, float))


def _write_oracle_timings_output(
    output_path: Path,
    all_results: dict,
    failures: dict | None = None,
    hardware_metadata: dict | None = None,
) -> dict:
    """Write flat {dir_name -> {oracle_us,...}} for model_graph_accounting.

    ``failures`` (per-shape worker exceptions, keyed by sharded task key) are
    regrouped per dir so the file accounts for every queued shape: dirs that
    lost some shapes keep their priced entry with a ``shape_failures`` note;
    dirs that lost ALL shapes are added to ``__failures__``.
    """
    timed = _aggregate_oracle_timings(all_results)
    if failures:
        shape_fail = _regroup_sharded_oracle_failures(failures)
        # Authoritative "still priced?" signal: a dir that produced a valid
        # floor is a top-level non-reserved key in the aggregator output. A dir
        # only present under __failures__ (no valid point) is NOT priced — its
        # raised shapes must still be accounted, never dropped.
        priced_dirs = {
            k for k in timed if k not in _RESERVED_TOP_LEVEL_KEYS
        }
        agg_failures = timed.setdefault("__failures__", {})
        for dir_name, entry in shape_fail.items():
            note = {
                "n_failed_shapes": entry["n_failed_shapes"],
                "failed_shapes": entry["failed_shapes"],
                "example_error": entry["example_error"],
            }
            if dir_name in priced_dirs:
                # Dir still priced from its surviving valid shapes — annotate.
                timed[dir_name]["shape_failures"] = note
            else:
                # Dir has no valid floor. FOLD the raised-shape accounting into
                # whatever failure entry exists (the aggregator may already
                # record no_valid_point/all_bad_oracle for invalid-status
                # points) so the count never vanishes; create one otherwise.
                existing = agg_failures.get(dir_name)
                if existing is None:
                    agg_failures[dir_name] = {
                        "reason": "all_shapes_failed",
                        **note,
                    }
                else:
                    existing.setdefault("shape_failures", note)
        if not agg_failures:
            timed.pop("__failures__", None)
    if hardware_metadata:
        n_priced = sum(1 for key in timed if key not in _RESERVED_TOP_LEVEL_KEYS)
        timed["_metadata"] = _run_metadata(
            workload_kind="oracle",
            n_results=n_priced,
            hardware_metadata=hardware_metadata,
        )
    _atomic_write_json(output_path, timed)
    return timed


def _is_integer_non_bool_dtype_name(dtype_name: object) -> bool:
    text = str(dtype_name).removeprefix("torch.")
    return text != "bool" and (text.startswith("int") or text.startswith("uint"))


def _is_graph_inferred_integer_input(spec: dict) -> bool:
    if spec.get("exact") and "data" in spec:
        return True
    generator = spec.get("gen") or spec.get("generator") or {}
    return (
        generator.get("kind") in {"index", "permutation", "runs", "sorted", "lengths", "offsets"}
        and spec.get("constraint_source") == "graph_inference"
    )


def _classify_full_graph_definition(
    definition,
    *,
    allow_unsafe: bool = False,
) -> list[dict[str, str]]:
    """Classify saved full graphs that are not safe to instantiate generically."""
    reasons: list[dict[str, str]] = []
    has_sidecar = bool((definition.metadata or {}).get("sidecar"))

    for attr_name, spec in (definition.tensor_attrs or {}).items():
        if spec.get("requires_exact") and not (spec.get("exact") and "data" in spec):
            reasons.append({
                "category": "requires_exact_attr",
                "reason": (
                    f"tensor attr {attr_name!r} is integer/bool state without "
                    "an exact payload"
                ),
                "hint": "Recapture this model so full_graph_NNN.meta.json contains exact tensor attr data.",
            })

    if allow_unsafe:
        return reasons

    for spec in definition.input_specs or []:
        name = str(spec.get("name", "<unnamed>"))
        kind = spec.get("kind")
        if not has_sidecar and kind == "symint":
            reasons.append({
                "category": "symbolic_dim",
                "reason": f"symbolic input {name!r} only has annotation defaults",
                "hint": "Recapture with metadata sidecars so symbolic dimensions have concrete values.",
            })
            continue
        if kind != "tensor":
            continue
        if not has_sidecar and spec.get("symbolic_dims"):
            reasons.append({
                "category": "symbolic_dim",
                "reason": f"tensor input {name!r} has symbolic dimensions from annotations",
                "hint": "Recapture with metadata sidecars so symbolic dimensions have concrete values.",
            })
        if _is_integer_non_bool_dtype_name(spec.get("dtype", "")) and not _is_graph_inferred_integer_input(spec):
            reasons.append({
                "category": "unsafe_integer_input",
                "reason": (
                    f"integer tensor input {name!r} lacks graph-inferred "
                    "index/permutation constraints"
                ),
                "hint": "Recapture with metadata sidecars or pass --allow-unsafe-full-graphs for exploratory runs.",
            })

    return reasons


def _full_graph_skip_failure(path: Path, reasons: list[dict[str, str]]) -> dict:
    reason_text = "; ".join(reason["reason"] for reason in reasons[:3])
    if len(reasons) > 3:
        reason_text += f"; {len(reasons) - 3} more"
    hints = []
    for reason in reasons:
        hint = reason.get("hint")
        if hint and hint not in hints:
            hints.append(hint)
    return {
        "status": "skipped",
        "category": reasons[0]["category"] if reasons else "unsupported_full_graph",
        "repro": str(path),
        "reason": reason_text,
        "hint": " ".join(hints),
    }


def _full_graph_mask(definition) -> dict | None:
    """The graph-level mask recorded at capture, or for sidecars written
    before masking, a user_triton mask when the graph calls user-defined
    Triton kernels. A graph whose kernel bundle (which un-masked it at ingest)
    does not resolve in this process is masked ``user_triton_unresolved``."""
    from full_graph_harness import full_graph_calls_user_triton
    from user_triton import BUNDLE_KEY

    from mask_rules import held_mask

    sidecar = (definition.metadata or {}).get("sidecar") or {}
    held = held_mask(sidecar)
    if held is not None:
        return held
    if sidecar.get("masked"):
        return sidecar["masked"]
    if full_graph_calls_user_triton(definition):
        reason = "user_triton_unresolved" if sidecar.get(BUNDLE_KEY) else "user_triton"
        return {"reasons": [reason], "scope": "graph"}
    return None


def _full_graph_masked_skip(
    path: Path, mask: dict, reasons: list[dict[str, str]]
) -> dict:
    """A masked graph is skipped, not failed: its full-graph time is held at
    production, and its partitions are benchmarked separately."""
    failure = _full_graph_skip_failure(path, [
        {
            "category": "masked",
            "reason": f"masked ({', '.join(mask['reasons'])}): full-graph replay skipped",
            "hint": "Benchmark the graph's partitions; projections hold its time at production.",
        },
        *(reason for reason in reasons if reason["category"] != "user_triton_kernel"),
    ])
    failure["masked"] = mask
    return failure


def _full_graph_preflight_error(path: Path, exc: Exception) -> dict:
    return {
        "status": "failed",
        "category": "preflight_error",
        "repro": str(path),
        "exception_type": type(exc).__name__,
        "error": str(exc)[:1000],
        "reason": "failed to parse saved full graph before queueing",
        "hint": "Inspect the graph module or recapture it with current exporter metadata.",
    }


def _replay_dependency_reasons(definition, has_worker_init: bool) -> list[dict[str, str]]:
    """Blocked replay dependencies recorded in the sidecar at export time.

    A --worker-init hook may register custom ops in the workers, so with one a
    missing op is only a warning. It cannot make a user-Triton kernel index
    resolve to the captured kernel, so those stay blocked.
    """
    from replay_dependencies import check_replay_dependencies

    sidecar = (definition.metadata or {}).get("sidecar") or {}
    reasons = []
    for item in check_replay_dependencies(sidecar)["blocked"]:
        if has_worker_init and item["category"] == "missing_custom_op":
            print(
                f"  [preflight] {definition.path}: {item['reason']}; "
                "assuming --worker-init provides it",
                file=sys.stderr,
            )
            continue
        reasons.append(
            {"category": item["category"], "reason": item["reason"], "hint": item["hint"]}
        )
    return reasons


def _preflight_full_graphs(
    repros: list[Path],
    *,
    allow_unsafe: bool = False,
    worker_init: list[str] | tuple[str, ...] = (),
) -> tuple[list[Path], dict[str, dict]]:
    from full_graph_harness import load_full_graph_definition

    queueable: list[Path] = []
    failures: dict[str, dict] = {}
    for repro_path in repros:
        try:
            definition = load_full_graph_definition(repro_path)
            reasons = _replay_dependency_reasons(definition, bool(worker_init))
            reasons += _classify_full_graph_definition(
                definition,
                allow_unsafe=allow_unsafe,
            )
            mask = _full_graph_mask(definition)
        except Exception as exc:
            failures[str(repro_path)] = _full_graph_preflight_error(repro_path, exc)
            continue
        if mask:
            failures[str(repro_path)] = _full_graph_masked_skip(repro_path, mask, reasons)
        elif reasons:
            failures[str(repro_path)] = _full_graph_skip_failure(repro_path, reasons)
        else:
            queueable.append(repro_path)
    return queueable, failures


def _merge_into_baseline(
    baseline_path: Path,
    new_results: dict,
    new_failures: dict,
    *,
    workload_kind: str | None = None,
    partial_repros: set[str] | None = None,
    complete_repros: set[str] | None = None,
    extra_inductor_config: dict | None = None,
    config_metadata: dict | None = None,
    hardware_metadata: dict | None = None,
):
    """Merge new benchmark results into an existing baseline JSON file."""
    import fcntl

    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = baseline_path.with_name(f"{baseline_path.name}.lock")
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            return _merge_into_baseline_locked(
                baseline_path,
                new_results,
                new_failures,
                workload_kind=workload_kind,
                partial_repros=partial_repros,
                complete_repros=complete_repros,
                extra_inductor_config=extra_inductor_config,
                config_metadata=config_metadata,
                hardware_metadata=hardware_metadata,
            )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


_HARDWARE_COMPATIBILITY_FIELDS = (
    "hardware_kind",
    "clock_lock",
    "clock_lock_requested_mhz",
    "timing_method",
)
_UNKNOWN = "unknown"


def _merge_hardware_metadata(
    existing: dict,
    incoming: dict | None,
    *,
    baseline_has_results: bool,
    adds_results: bool,
) -> None:
    """Merge run hardware metadata without combining incompatible measurements.

    A field that a baseline with results never recorded (older files), or
    that the incoming run does not report, is "unknown". Known values on both
    sides must agree or the merge is refused. Unknown merged with anything
    stays unknown, so a file never claims a hardware kind, clock policy or
    timing method that some of its results were not measured with. A
    baseline without results adopts the incoming run's metadata.
    """
    incoming = incoming or {}
    if not baseline_has_results:
        if adds_results:
            existing.update(incoming)
        return

    def value(meta: dict, field: str):
        if field not in meta:
            return _UNKNOWN
        if field in ("gpu_names", "gpu_indices") and meta[field] != _UNKNOWN:
            return sorted({str(item) for item in meta[field] or []})
        return meta[field]

    mismatches = []
    for field in (*_HARDWARE_COMPATIBILITY_FIELDS, "gpu_names"):
        old, new = value(existing, field), value(incoming, field)
        if _UNKNOWN not in (old, new) and old != new:
            mismatches.append(f"{field}: baseline={old!r}, new={new!r}")
    if mismatches:
        raise ValueError(
            "Cannot merge benchmark results measured with incompatible hardware "
            "metadata: " + "; ".join(mismatches)
        )
    if not adds_results:
        return
    for field in (*_HARDWARE_COMPATIBILITY_FIELDS, "gpu_names", "gpu_indices"):
        old, new = value(existing, field), value(incoming, field)
        if _UNKNOWN in (old, new):
            existing[field] = _UNKNOWN
        elif field == "gpu_indices":
            existing[field] = sorted(set(old) | set(new))
        else:
            existing[field] = old


def _timing_method(args: argparse.Namespace) -> str:
    if args.compile_time:
        return "cold_compile_wall_time"
    if args.oracles:
        return "oracle_harness_interleaved_min"
    return "cudagraph_interleaved_min"


def _source_sha256(path_text: str) -> str | None:
    try:
        return hashlib.sha256(Path(path_text).read_bytes()).hexdigest()
    except OSError:
        return None


def _recorded_source_sha256(results: object) -> str | None:
    if isinstance(results, dict):
        for _label, result in _metric_result_items(results):
            if result.get("source_sha256"):
                return result["source_sha256"]
    return None


def _stamp_source_sha256(new_results: dict) -> None:
    """Record the content hash of each benchmarked file in its points."""
    for task_key, results in new_results.items():
        if not isinstance(results, dict):
            continue
        digest = _source_sha256(_split_shape_task_key(str(task_key))[0])
        if digest is None:
            continue
        for _label, result in _metric_result_items(results):
            result.setdefault("source_sha256", digest)
def _rebase_benchmark_update_keys(
    existing: dict,
    old_failures: dict,
    new_results: dict,
    new_failures: dict,
    partial_repros: set[str],
    complete_repros: set[str],
) -> tuple[dict, dict, set[str], set[str]]:
    """Match updates from a relocated corpus to existing benchmark keys.

    An update path that is not already a key is mapped to the existing key
    with the same corpus-relative path *and* the same file content: the hash
    recorded in its points (source_sha256), else the hash of the existing
    file if it is still on disk. Two corpora that share a pattern hash but
    hold different files therefore keep separate keys, and existing keys
    whose content cannot be established are never rebased onto. Only an
    update that matches more than one existing key is refused.
    """
    existing_paths: dict[str, set[str]] = {}
    for task_key in (*existing, *old_failures):
        path_text = _split_shape_task_key(str(task_key))[0]
        identity = corpus_relative_path(path_text)
        if identity is not None:
            existing_paths.setdefault(identity, set()).add(path_text)

    existing_digests: dict[str, str | None] = {}

    def existing_digest(path_text: str) -> str | None:
        if path_text not in existing_digests:
            existing_digests[path_text] = _recorded_source_sha256(
                existing.get(path_text)
            ) or _source_sha256(path_text)
        return existing_digests[path_text]

    rebased_paths: dict[str, str] = {}

    def rebase_path(path_text: str) -> str:
        if path_text in rebased_paths:
            return rebased_paths[path_text]
        target = path_text
        identity = corpus_relative_path(path_text)
        candidates = existing_paths.get(identity, set()) if identity else set()
        if path_text not in candidates and candidates:
            digest = _source_sha256(path_text)
            matches = sorted(
                candidate
                for candidate in candidates
                if digest is not None and existing_digest(candidate) == digest
            )
            if len(matches) > 1:
                raise ValueError(
                    f"Benchmark update {path_text!r} matches several baseline "
                    f"keys with the same content: {', '.join(matches)}"
                )
            if matches:
                target = matches[0]
        rebased_paths[path_text] = target
        return target

    def rebase(task_key: str) -> str:
        path_text, shape_label = _split_shape_task_key(task_key)
        rebased_path = rebase_path(path_text)
        if shape_label is None:
            return rebased_path
        return _make_shape_task_key(rebased_path, shape_label)

    def rebase_results(results: dict) -> dict:
        rebased = {}
        for task_key, value in results.items():
            target = rebase(str(task_key))
            if target in rebased:
                raise ValueError(
                    f"Benchmark update contains duplicate relocated identity {target!r}"
                )
            rebased[target] = value
        return rebased

    return (
        rebase_results(new_results),
        rebase_results(new_failures),
        {rebase(path) for path in partial_repros},
        {rebase(path) for path in complete_repros},
    )


def _remove_recovered_shape_failures(
    failures: dict,
    repro_path: str,
    recovered_labels: set[str],
) -> None:
    """Remove recovered points while preserving failed siblings."""
    recovered_labels = {
        _normalize_shape_label(label) for label in recovered_labels
    }
    prior_family_failure = failures.pop(repro_path, None)
    if isinstance(prior_family_failure, dict):
        failed_shapes = prior_family_failure.get("failed_shapes")
        if isinstance(failed_shapes, list):
            for failed_shape in failed_shapes:
                if not isinstance(failed_shape, str):
                    continue
                label = _normalize_shape_label(failed_shape)
                if label in recovered_labels:
                    continue
                sibling_failure = dict(prior_family_failure)
                sibling_failure.pop("failed_shapes", None)
                sibling_failure["failed_shape"] = label
                failures[_make_shape_task_key(repro_path, label)] = sibling_failure

    for label in recovered_labels:
        failures.pop(_make_shape_task_key(repro_path, label), None)
        if label == "default":
            failures.pop(
                _make_shape_task_key(repro_path, _DEFAULT_SHAPE_TOKEN),
                None,
            )


def _remove_repro_failures(failures: dict, repro_path: str) -> None:
    """Remove every family- and shape-qualified failure for one repro."""
    for task_key in list(failures):
        failed_repro, _label = _split_shape_task_key(str(task_key))
        if failed_repro == repro_path:
            failures.pop(task_key, None)


def _merge_into_baseline_locked(
    baseline_path: Path,
    new_results: dict,
    new_failures: dict,
    *,
    workload_kind: str | None = None,
    partial_repros: set[str] | None = None,
    complete_repros: set[str] | None = None,
    extra_inductor_config: dict | None = None,
    config_metadata: dict | None = None,
    hardware_metadata: dict | None = None,
):
    """Merge new benchmark results into an existing baseline JSON file."""
    partial_repros = partial_repros or set()
    complete_repros = complete_repros or set()
    overlap = partial_repros & complete_repros
    if overlap:
        raise ValueError(
            "repro families cannot be both partial and complete: "
            + ", ".join(sorted(overlap))
        )
    requested_inductor_config = extra_inductor_config or {}
    _stamp_source_sha256(new_results)
    if not baseline_path.exists():
        print(f"[merge-into] {baseline_path} does not exist, writing fresh")
        commit = _git_query(["rev-parse", "HEAD"]) or ""
        pytorch_commit, pytorch_ref = _pytorch_provenance()
        point_counts = _point_status_counts(new_results, new_failures)
        requested_repros = {
            *new_results,
            *(
                _split_shape_task_key(str(task_key))[0]
                for task_key in new_failures
            ),
        }
        repro_counts = _repro_status_counts(
            new_results,
            new_failures,
            total=len(requested_repros),
        )
        payload = _results_payload(
            new_results, new_failures,
            _build_run_summary(
                point_total=point_counts[0],
                point_ok=point_counts[1],
                point_failed=point_counts[2],
                point_skipped=point_counts[3],
                elapsed=0.0,
                repro_total=repro_counts[0],
                repro_ok=repro_counts[1],
                repro_failed=repro_counts[2],
                repro_skipped=repro_counts[3],
            ),
            {
                "schema_version": 1,
                "tool": "scripts/bench_parallel.py",
                "commit": commit,
                "pytorch_commit": pytorch_commit,
                "pytorch_ref": pytorch_ref,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "n_repros": repro_counts[1],
                "n_results": repro_counts[1],
                **({"workload_kind": workload_kind} if workload_kind else {}),
                **(
                    {"inductor_config": requested_inductor_config}
                    if requested_inductor_config
                    else {}
                ),
                "benchmark_config": dict(config_metadata or {}),
                **(hardware_metadata or {}),
            },
        )
        _sync_numerics_check_metadata(payload["_metadata"])
        _atomic_write_json(baseline_path, payload)
        print(f"[merge-into] Wrote {baseline_path} ({len(new_results)} repros)")
        return

    existing = json.loads(baseline_path.read_text())
    old_failures = existing.pop("__failures__", {}) or {}
    old_summary = existing.pop("__summary__", {}) or {}
    old_meta = existing.pop("_metadata", {}) or {}
    existing_inductor_config = old_meta.get("inductor_config") or {}
    if existing_inductor_config != requested_inductor_config:
        raise ValueError(
            "Cannot merge benchmark results measured with different Inductor "
            f"configurations: baseline={existing_inductor_config!r}, "
            f"new={requested_inductor_config!r}"
        )
    old_config = old_meta.get("benchmark_config", {})
    if not isinstance(old_config, dict):
        raise ValueError("stored benchmark_config metadata must be an object")
    numerics_checked = _numerics_check_enabled(old_config) or _numerics_check_enabled(
        config_metadata
    )
    if existing or (old_failures and numerics_checked):
        old_semantic = semantic_benchmark_config(old_config)
        new_semantic = semantic_benchmark_config(config_metadata)
        if new_results and old_semantic != new_semantic:
            raise ValueError(
                "Cannot merge results with different benchmark configurations"
            )
        # Failure-only merges may come from a different execution config, but
        # the numerics gate decides whether a point fails at all.
        if new_failures and old_semantic.get("numerics_check") != new_semantic.get(
            "numerics_check"
        ):
            raise ValueError(
                "Cannot merge failures with a different numerics_check configuration"
            )
    else:
        old_meta["benchmark_config"] = dict(config_metadata or {})
    _sync_numerics_check_metadata(old_meta)
    _merge_hardware_metadata(
        old_meta,
        hardware_metadata,
        baseline_has_results=bool(existing),
        adds_results=bool(new_results),
    )
    metadata_kind = old_meta.get("workload_kind")
    content_kind = _infer_workload_kind_from_payload(
        existing,
        old_failures,
    )
    if metadata_kind and content_kind and metadata_kind != content_kind:
        raise ValueError(
            f"Baseline workload_kind metadata {metadata_kind!r} conflicts with "
            f"payload content {content_kind!r}"
        )
    existing_kind = metadata_kind or content_kind
    if (
        workload_kind
        and existing_kind
        and existing_kind != workload_kind
    ):
        raise ValueError(
            f"Cannot merge {workload_kind!r} results into {existing_kind!r} baseline"
        )

    new_results, new_failures, partial_repros, complete_repros = (
        _rebase_benchmark_update_keys(
            existing,
            old_failures,
            new_results,
            new_failures,
            partial_repros,
            complete_repros,
        )
    )

    updated = 0
    for repro_path in complete_repros:
        existing.pop(repro_path, None)
        _remove_repro_failures(old_failures, repro_path)

    for repro_path, results in new_results.items():
        prior_results = existing.get(repro_path)
        if (
            repro_path in partial_repros
            and isinstance(prior_results, dict)
            and isinstance(results, dict)
        ):
            _compile_policy_allows_overlay(prior_results, results)
            # --merge-into is an overlay: a focused/default-only rerun must
            # not discard shape points already present for this repro.
            existing[repro_path] = {**prior_results, **results}
        else:
            existing[repro_path] = results
        if repro_path in partial_repros and isinstance(results, dict):
            _remove_recovered_shape_failures(
                old_failures,
                repro_path,
                {
                    label
                    for label, _result in _metric_result_items(results)
                },
            )
        else:
            _remove_repro_failures(old_failures, repro_path)
        updated += 1

    for task_key, failure in new_failures.items():
        repro_path, label = _split_shape_task_key(task_key)
        if label is None:
            _remove_repro_failures(old_failures, repro_path)
            old_failures[repro_path] = failure
            existing.pop(repro_path, None)
            continue
        label = _normalize_shape_label(label)
        _remove_recovered_shape_failures(old_failures, repro_path, set())
        qualified_key = _make_shape_task_key(repro_path, label)
        old_failures.pop(qualified_key, None)
        if label == "default":
            old_failures.pop(
                _make_shape_task_key(repro_path, _DEFAULT_SHAPE_TOKEN),
                None,
            )
        old_failures[qualified_key] = failure
        prior_results = existing.get(repro_path)
        if isinstance(prior_results, dict):
            prior_results.pop(label, None)
            if not prior_results:
                existing.pop(repro_path, None)

    commit = _git_query(["rev-parse", "HEAD"]) or ""
    pytorch_commit, pytorch_ref = _pytorch_provenance()
    old_meta["commit"] = commit
    # Refresh pytorch provenance too: a re-merge re-measures against the current
    # torch, and the ref (e.g. tmp_work) may now point at a newer commit.
    old_meta["pytorch_commit"] = pytorch_commit
    old_meta["pytorch_ref"] = pytorch_ref
    old_meta["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    old_meta.setdefault("schema_version", 1)
    old_meta.setdefault("tool", "scripts/bench_parallel.py")
    if workload_kind:
        old_meta["workload_kind"] = workload_kind
    if requested_inductor_config:
        old_meta["inductor_config"] = requested_inductor_config
    else:
        old_meta.pop("inductor_config", None)
    successes = dict(_success_items(existing))
    requested_repros = {
        *successes,
        *(
            _split_shape_task_key(str(task_key))[0]
            for task_key in old_failures
        ),
    }
    repro_counts = _repro_status_counts(
        successes,
        old_failures,
        total=len(requested_repros),
    )
    point_counts = _point_status_counts(successes, old_failures)
    old_meta["n_repros"] = repro_counts[1]
    old_meta["n_results"] = repro_counts[1]
    old_meta["last_merge"] = f"updated {updated} repros"

    old_summary.update(
        _build_run_summary(
            point_total=point_counts[0],
            point_ok=point_counts[1],
            point_failed=point_counts[2],
            point_skipped=point_counts[3],
            elapsed=old_summary.get("elapsed_s", 0.0),
            repro_total=repro_counts[0],
            repro_ok=repro_counts[1],
            repro_failed=repro_counts[2],
            repro_skipped=repro_counts[3],
        )
    )

    payload = _results_payload(successes, old_failures or None, old_summary, old_meta)
    _atomic_write_json(baseline_path, payload)
    print(f"[merge-into] Updated {updated} repros in {baseline_path} "
          f"(total: {point_counts[1]} ok, {point_counts[2]} failed, "
          f"{point_counts[3]} skipped)")


def worker(gpu_idx: str, task_queue: mp.Queue, result_queue: mp.Queue,
           args_dict: dict):
    """Worker process: holds GPU lock, benchmarks repros until queue is empty."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_idx

    import torch
    import torch._dynamo
    import torch._inductor.config as inductor_config
    from triton.testing import do_bench
    import importlib.util
    import math
    from byte_accounting import analyze_bytes_effective, sol_result_fields
    from repro_harness import (
        compile_repro,
        compile_policy_from_config,
        default_shape_config,
        preserve_compile_environment,
    )

    @preserve_compile_environment()
    def load_and_bench(repro_path: str, all_shapes: bool, no_cd: bool,
                       n_warmup: int, n_rep: int) -> dict:
        spec = importlib.util.spec_from_file_location("repro", repro_path)
        mod = importlib.util.module_from_spec(spec)
        mod.device = torch.device
        mod.inf = math.inf
        mod.nan = math.nan
        spec.loader.exec_module(mod)

        repro_cls = mod.Repro
        make_inputs_fn = getattr(mod, "make_inputs", mod.make_inputs)

        # Determine shapes to run
        if all_shapes and hasattr(mod, "load_shape_configs"):
            configs = mod.load_shape_configs(repro_path)
            if configs:
                shape_names = list(configs.keys())
            else:
                shape_names = [None]
        else:
            shape_names = [None]

        results = {}
        for name in shape_names:
            label = name if name is not None else "default"
            if name is not None:
                from repro_harness import (
                    load_shape_configs,
                    make_inputs_from_config,
                    make_inputs_safely,
                )
                configs = load_shape_configs(repro_path)
                inputs = make_inputs_from_config(configs[name])
            else:
                inputs = make_inputs_safely(make_inputs_fn)

            instance = repro_cls()
            compile_policy = compile_policy_from_config(
                configs[name]
                if name is not None
                else default_shape_config(repro_path)
            )
            with torch.no_grad():
                eager_out = instance(*inputs)

            accounting = analyze_bytes_effective(instance, inputs)
            total_bytes = accounting.total_bytes

            # SOL
            copy_elems = max(total_bytes // (2 * 4), 256)
            src = torch.empty(copy_elems, dtype=torch.float32, device="cuda")
            dst = torch.empty_like(src)
            sol_us = do_bench(
                lambda: torch.add(src, 1, out=dst),
                warmup=n_warmup,
                rep=n_rep,
                return_mode="min",
            ) * 1000
            del src, dst

            # Compiled
            torch._dynamo.reset()
            compiled = compile_repro(
                instance,
                compile_policy=compile_policy,
            )
            with torch.no_grad():
                for _ in range(3):
                    compiled(*inputs)
                torch.cuda.synchronize()
            compiled_us = do_bench(
                lambda: compiled(*inputs),
                warmup=n_warmup,
                rep=n_rep,
                return_mode="min",
            ) * 1000

            # Coord descent
            cd_us = None
            if not no_cd:
                torch._dynamo.reset()
                compiled_cd = compile_repro(
                    instance,
                    compile_policy=compile_policy,
                    options={"coordinate_descent_tuning": True},
                )
                with torch.no_grad():
                    for _ in range(3):
                        compiled_cd(*inputs)
                    torch.cuda.synchronize()
                cd_us = do_bench(
                    lambda: compiled_cd(*inputs),
                    warmup=n_warmup,
                    rep=n_rep,
                    return_mode="min",
                ) * 1000

            results[label] = {
                "compile_policy": compile_policy,
                "compiled_us": compiled_us,
                "coord_descent_us": cd_us,
                "memcopy_sol_us": sol_us,
                "gap_default": compiled_us / sol_us if sol_us > 0 else None,
                "gap_cd": cd_us / sol_us if (cd_us and sol_us > 0) else None,
                **sol_result_fields(
                    accounting,
                    proxy_bytes=copy_elems * 8,
                    proxy_op="torch.add.float32_scalar_out",
                    sol_us=sol_us,
                ),
            }

        return results

    # Main worker loop
    while True:
        try:
            repro_path = task_queue.get_nowait()
        except Exception:
            break

        start = time.time()
        try:
            results = load_and_bench(
                str(repro_path),
                all_shapes=args_dict["all_shapes"],
                no_cd=args_dict["no_cd"],
                n_warmup=args_dict["n_warmup"],
                n_rep=args_dict["n_rep"],
            )
            elapsed = time.time() - start
            result_queue.put({
                "repro": str(repro_path),
                "gpu": gpu_idx,
                "status": "ok",
                "elapsed": elapsed,
                "results": results,
            })
        except Exception as e:
            elapsed = time.time() - start
            result_queue.put({
                "repro": str(repro_path),
                "gpu": gpu_idx,
                "status": "failed",
                "elapsed": elapsed,
                "error": str(e)[:200],
            })


def _worker_init_source(args_dict: dict) -> str:
    """Source running the --worker-init specs, for embedding in a worker.

    Empty when none were given, so a worker without them is byte-for-byte
    what it was before the flag existed.
    """
    specs = args_dict.get("worker_init") or []
    if not specs:
        return ""
    pairs = [(mod, attr) for mod, _, attr in (s.partition(":") for s in specs)]
    return f"""
# --worker-init: import each module here, in this worker, and call the named
# attribute on it. Before any compilation, so a registration reaches every
# torch.compile the worker goes on to do.
import importlib as _bb_importlib
for _bb_module, _bb_attr in {pairs!r}:
    getattr(_bb_importlib.import_module(_bb_module), _bb_attr)()
"""


def _parse_inductor_config(pairs):
    """Parse repeated NAME=VALUE strings into a {name: python_value} dict.

    NAME may be dotted (e.g. triton.multi_kernel). VALUE is parsed with
    ast.literal_eval (so True/False/ints/floats/None/quoted strings work),
    falling back to the raw string when it isn't a valid literal.
    """
    import ast
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"--inductor-config expects NAME=VALUE, got: {item!r}")
        name, _, raw = item.partition("=")
        name = name.strip()
        if not name or not all(seg.isidentifier() for seg in name.split(".")):
            raise ValueError(
                f"--inductor-config NAME must be a (dotted) identifier, got: {name!r}"
            )
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        out[name] = value
    return out


def _unknown_inductor_config_names(cfg):
    """Names in cfg that aren't real torch._inductor.config knobs (dotted ok)."""
    if not cfg:
        return []  # avoid the ~1.7s torch._inductor.config import on no-flag runs
    import torch._inductor.config as ic
    unknown = []
    for name in cfg:
        obj = ic
        try:
            *parents, leaf = name.split(".")
            for parent in parents:
                obj = getattr(obj, parent)
            if not hasattr(obj, leaf):
                unknown.append(name)
        except AttributeError:
            unknown.append(name)
    return unknown


def main():
    parser = argparse.ArgumentParser(description="Parallel GPU benchmark runner")
    parser.add_argument("paths", nargs="*", type=Path,
                        help="repro.py files or directories to benchmark")
    parser.add_argument("--oracles", action="store_true",
                        help="Benchmark migrated v2 oracles (oracle.py per canonical "
                             "dir) instead of the torch.compile path. Mirrors "
                             "`python -m oracle_harness <dir> --bench`: runs the "
                             "numerics check gate, then bench_oracle per shape point. "
                             "With --output writes a flat {dir_name -> {oracle_us,...}} "
                             "mapping consumable by model_graph_accounting.py --timings.")
    parser.add_argument("--full-graphs", action="store_true",
                        help="Benchmark saved repros/models full_graph_*.py files "
                             "instead of partition repro.py files. A graph "
                             "with a captured symbols table is compiled "
                             "specialized at its captured binding unless "
                             "--dynamic-full-graphs is given.")
    parser.add_argument("--allow-unsafe-full-graphs", action="store_true",
                        help="Queue annotation-only integer/symbolic full graphs "
                             "instead of skipping them during preflight")
    parser.add_argument("--dynamic-full-graphs", action="store_true",
                        help="With --full-graphs, replay a graph that has a "
                             "captured symbols table as one dynamic artifact "
                             "(warmed at two bindings, timed at the captured "
                             "one) instead of specializing it.")
    parser.add_argument("--models-root", type=Path, default=Path("repros/models"),
                        help="Default graph search root for --full-graphs")
    parser.add_argument("--benchmark-set", type=Path, default=None,
                        help="Path to a frozen benchmark set JSON (e.g. benchmarks/v1.json)")
    parser.add_argument("--device-kind", default=None,
                        help="GPU kind to use (e.g. H100, B200). Default: all GPUs")
    parser.add_argument("--gpus", default=None,
                        help="Comma-separated physical GPU indices to use, e.g. '0' or '0,1'")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="Max parallel workers (default: workers-per-gpu x matching GPUs)")
    parser.add_argument("--workers-per-gpu", type=int, default=None,
                        help="Max persistent worker subprocesses per matching GPU. "
                             "Default is workload-aware: min(4, cores/gpus) for "
                             "repro/oracle kernels (tiny footprint, compile-bound), "
                             "but 1 for --full-graphs (a model compile can hold large "
                             "GPU memory; concurrent compiles can OOM). Override "
                             "explicitly to pack more, or via --max-workers.")
    parser.add_argument("--all-shapes", action="store_true",
                        help="Benchmark all shapes from shapes.txt")
    parser.add_argument("--no-cd", action="store_true",
                        help="Skip coordinate descent tuning")
    parser.add_argument(
        "--compiled-nocudagraphs",
        dest="compiled_nocudagraphs",
        action="store_true",
        default=False,
        help="Also measure compiled_nocudagraphs_us via direct call (noisy; off by default)",
    )
    parser.add_argument("--check-numerics", action="store_true",
                        help="Before timing each partition shape point or full "
                             "graph, require the default and coordinate-descent "
                             "compiled artifacts to match eager under "
                             "torch._dynamo.utils.same with a float64 eager "
                             "reference (eager alone when no float64 "
                             "reference can be built).")
    parser.add_argument("--numerics-seeds", type=int, default=1,
                        help="Deterministic input seeds per partition point for "
                             "--check-numerics (default: 1). Full graphs have one "
                             "fixed input sample, so they are checked once.")
    parser.add_argument("--worker-init", action="append",
                        metavar="MODULE:CALLABLE", default=None,
                        help="Import MODULE in every worker and call CALLABLE "
                             "on it, before any compilation. Repeatable. For "
                             "registering an out-of-tree Inductor backend or "
                             "lowering, which --inductor-config cannot do. "
                             "Example: --worker-init mypkg.backend:install")
    parser.add_argument("--inductor-config", action="append", metavar="NAME=VALUE",
                        default=None,
                        help="Set an arbitrary torch._inductor.config.<NAME> for the "
                             "sweep. Repeatable. VALUE is parsed as a Python literal "
                             "(True/False/ints/floats/quoted strings) with a fallback to "
                             "a raw string. Dotted names like triton.multi_kernel are "
                             "supported. Applies to every torch.compile, including "
                             "coordinate descent. Example: --inductor-config "
                             "combo_kernels=True --inductor-config "
                             "combo_kernel_max_num_nodes=16")
    parser.add_argument("--update-perf", action="store_true",
                        help="Write results to each repro's perf.json")
    parser.add_argument("--hardware", default=None,
                        help="Hardware label for perf.json (auto-detected if not set)")
    parser.add_argument("--n-warmup", type=int, default=25)
    parser.add_argument("--n-rep", type=int, default=100)
    parser.add_argument("--share-cache", action="store_true", default=True,
                        help="Share inductor cache across workers (default: enabled)")
    parser.add_argument("--no-share-cache", dest="share_cache", action="store_false",
                        help="Disable shared inductor cache")
    parser.add_argument("--strict-gpu-lock", action="store_true",
                        help="Hold a shared GPU lock during setup/warmup/capture "
                             "and upgrade to exclusive for timing/autotune. "
                             "Slower, useful for variance validation.")
    parser.add_argument("--compile-time", action="store_true",
                        help="Record cold-compile wall time (compile_time_s) for each "
                             "--full-graphs model. Forces 1 GPU / 1 worker (compile is "
                             "CPU-bound). Opt-in; off by default.")
    parser.add_argument("--peak-memory", action="store_true",
                        help="Record peak GPU memory usage (peak_memory_bytes) for each "
                             "--full-graphs model. Opt-in; off by default.")
    parser.add_argument("--profile", action="store_true",
                        help="Export a torch.profiler Chrome trace per --full-graphs model "
                             "to --profile-dir (viewable in Perfetto / chrome://tracing). "
                             "Profiled in a separate run after timing; don't quote a --profile "
                             "run's timing JSON as a clean timing arm (use a separate non-profile "
                             "run). Forces 1 worker/GPU. Opt-in; off by default.")
    parser.add_argument("--profile-dir", type=Path, default=Path("profiles"),
                        help="Directory root for --profile traces (mirrors the "
                             "repros/models/<suite>/<mode>/<model>/ tree). Default: profiles/")
    parser.add_argument("--profile-details", action="store_true",
                        help="Richer --profile traces: record_shapes/profile_memory/"
                             "with_stack/with_modules (bigger files, more overhead).")
    parser.add_argument("--memory-snapshot", action="store_true",
                        help="Dump a CUDA memory snapshot (.pickle) per --full-graphs model "
                             "to --memory-snapshot-dir, for pytorch.org/memory_viz. Steady-state "
                             "snapshot (recorded post-warmup, not the compile/first-iteration "
                             "peak; history capped at 100k events). Separate run, forces 1 "
                             "worker/GPU. Opt-in; off by default.")
    parser.add_argument("--memory-snapshot-dir", type=Path, default=Path("memory_snapshots"),
                        help="Directory root for --memory-snapshot pickles (mirrors the "
                             "repros/models tree). Default: memory_snapshots/")
    parser.add_argument("--tag", default=None,
                        help="Tag for this run (e.g. 'baseline', 'my_fix'). Used to key results in perf.json for comparison.")
    parser.add_argument("--compare", type=str, nargs=2, metavar=("TAG_A", "TAG_B"),
                        help="Compare two tagged runs from perf.json (no benchmarking, just report)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Write all results to a JSON file")
    parser.add_argument("--merge-into", type=Path, default=None,
                        help="Merge results into an existing baseline JSON (updates only the benchmarked repros)")
    parser.add_argument(
        "--task-duration-ledger",
        type=Path,
        default=None,
        help=(
            "Read and update a separate per-task duration JSON ledger. Known tasks "
            "are queued longest-first; tasks absent from the ledger retain their "
            "existing order. Off by default and does not change benchmark output."
        ),
    )
    parser.add_argument("--lock-clocks", action=argparse.BooleanOptionalAction, default=True,
                        help="Lock the SM clock of the sweep's GPUs to a sustainable bin before "
                             "timing to remove boost/ramp variance (best-effort, non-blocking — "
                             "warns and continues if sudo/nvidia-smi is unavailable). "
                             "Use --no-lock-clocks to disable. (default: enabled)")
    parser.add_argument("--lock-clocks-mhz", type=int, default=1852,
                        help="SM clock bin (MHz) to lock to when --lock-clocks is enabled. "
                             "Default 1852 = highest SUSTAINABLE B200 bin (1965 is an "
                             "opportunistic boost that drops to 1852 under load).")
    parser.add_argument("--no-reset-clocks", dest="reset_clocks", action="store_false", default=True,
                        help="Leave the SM clock pinned on exit instead of resetting it "
                             "(useful for back-to-back sweeps). By default we reset on exit any "
                             "GPUs we locked. Only the GPUs we actually locked are ever reset.")
    args = parser.parse_args()
    if args.check_numerics and args.oracles:
        parser.error("--check-numerics is not supported with --oracles")
    if args.numerics_seeds < 1:
        parser.error("--numerics-seeds must be at least 1")
    if args.full_graphs and args.numerics_seeds != 1:
        parser.error("--numerics-seeds does not apply to --full-graphs: a full "
                     "graph has one fixed input sample and is checked once")
    benchmark_config = _benchmark_config_metadata(args)

    try:
        extra_inductor_config = _parse_inductor_config(args.inductor_config)
    except ValueError as exc:
        parser.error(str(exc))

    worker_init = list(args.worker_init or [])
    _unknown_cfg = _unknown_inductor_config_names(extra_inductor_config)
    if _unknown_cfg:
        parser.error(
            "unknown --inductor-config name(s): " + ", ".join(sorted(_unknown_cfg))
        )

    # Compare mode: just read existing perf.json and diff
    if args.compare:
        if args.full_graphs:
            parser.error("--compare reads repro perf.json files and is not supported with --full-graphs")
        paths = args.paths or [Path("repros/canonical")]
        _run_compare(paths, args.compare[0], args.compare[1])
        return

    if args.full_graphs and args.benchmark_set:
        parser.error("--benchmark-set selects canonical repros and cannot be used with --full-graphs")
    if args.dynamic_full_graphs and not args.full_graphs:
        parser.error("--dynamic-full-graphs applies only with --full-graphs")
    if args.full_graphs and args.update_perf:
        parser.error("--update-perf writes repro perf.json files and is not supported with --full-graphs")
    if args.oracles and args.full_graphs:
        parser.error("--oracles and --full-graphs are mutually exclusive")
    if args.oracles and args.update_perf:
        parser.error("--update-perf writes repro perf.json files and is not supported with --oracles")

    # Load benchmark set if specified
    benchmark_entries = None
    benchmark_selection = None
    partial_repros: set[str] = set()
    if args.oracles:
        workload_kind = "oracle"
    elif args.full_graphs:
        workload_kind = "full_graph"
    else:
        workload_kind = "repro"
    oracle_n_dirs = None
    if args.oracles:
        # Oracle bench is per shape point internally; --all-shapes is implied.
        args.all_shapes = True
        if args.benchmark_set:
            # The manifest's exact points, timed through their oracles.
            benchmark_selection = load_benchmark_set_selection(args.benchmark_set)
            benchmark_entries = benchmark_selection.n_entries
            oracle_n_dirs = benchmark_selection.n_repros
            repros = _repro_shape_tasks_to_oracle_tasks(list(benchmark_selection.tasks))
            print(
                f"Benchmark set: {args.benchmark_set.name} "
                f"({benchmark_selection.n_points} oracle points, "
                f"{benchmark_selection.n_repros} unique repros, "
                f"{benchmark_entries} manifest entries)"
            )
        else:
            oracle_paths = args.paths or [Path("repros/canonical")]
            oracle_dirs = find_oracle_dirs(oracle_paths)
            oracle_n_dirs = len(oracle_dirs)
            # SHARDING: make the task unit a (dir, shape) point rather than a
            # whole dir, so a big multi-shape dir (e.g. 469 shapes) spreads
            # across all GPUs instead of pinning ONE worker that compiles them
            # serially while peers idle. Order biggest-dirs-first so any
            # residual tail is small. Each task still runs the numerics gate +
            # fresh static compile per shape (commit 4ca6d532b); sharding is
            # purely a scheduling change.
            repros = _expand_oracle_shape_tasks(oracle_dirs)
        # Group a dir's shape tasks contiguously, but place dirs with the most
        # shapes first. The worker pool pulls round-robin, so emitting the big
        # dirs' points up front lets all workers chew them in parallel from the
        # start; the small single-shape dirs drain at the end (cheap, no tail).
        from collections import Counter as _Counter
        _dir_task_count = _Counter(_split_shape_task_key(t)[0] for t in repros)
        repros.sort(
            key=lambda k: (
                -_dir_task_count[_split_shape_task_key(k)[0]],
                _split_shape_task_key(k)[0],
            )
        )
    elif args.full_graphs:
        graph_paths = args.paths or [args.models_root]
        repros = find_full_graphs(graph_paths)
    elif args.benchmark_set:
        benchmark_selection = load_benchmark_set_selection(args.benchmark_set)
        repros = list(benchmark_selection.tasks)
        partial_repros = set(benchmark_selection.partial_repros)
        benchmark_entries = benchmark_selection.n_entries
        # Enable --all-shapes for benchmark set runs (repro_harness now merges
        # shape params from _default_make_inputs when shapes.json doesn't have them)
        args.all_shapes = True
        print(f"Benchmark set: {args.benchmark_set.name} "
              f"({benchmark_selection.n_points} points, "
              f"{benchmark_selection.n_repros} unique repros, "
              f"{benchmark_entries} manifest entries)")
    elif args.paths:
        repros = find_repros(args.paths)
    else:
        repros = find_repros([Path("repros/canonical")])

    if not repros:
        if args.oracles:
            print("No oracle.py dirs found.")
        elif args.full_graphs:
            print("No full_graph_*.py files found.")
        else:
            print("No repro.py files found.")
        return

    # SHARDING (repro --all-shapes path): make the task unit a (repro, shape)
    # point rather than a whole repro.py, so a big multi-shape dir (e.g. the
    # 469-shape pointwise_04d85912d998) spreads across all GPUs instead of
    # pinning ONE worker that loops them serially while peers idle — the exact
    # straggler the oracle sharding fix (commit 1b3c9c330) killed, here applied
    # to the plain repro path. The worker benches ONE shape per task with its
    # own torch._dynamo.reset() + compile (unchanged methodology); the parent
    # regroups the per-shape payloads back under each bare repro.py path so the
    # output JSON / perf.json / merge schema is byte-identical to the
    # un-sharded in-worker-loop path. Only granularity changes, not the numbers.
    shard_repros = not args.oracles and not args.full_graphs and args.all_shapes
    if shard_repros and benchmark_selection is None:
        repros = _sort_shape_tasks_big_dirs_first(
            _expand_repro_shape_tasks(repros)
        )
    elif shard_repros:
        repros = _sort_shape_tasks_big_dirs_first(repros)

    total_requested = len(repros)
    requested_task_keys = {str(repro) for repro in repros}
    requested_repro_total = len(
        {_split_shape_task_key(str(repro))[0] for repro in repros}
    )
    preflight_failures: dict[str, dict] = {}
    preflight_failed = 0
    skipped = 0
    if args.full_graphs:
        repros, preflight_failures = _preflight_full_graphs(
            repros,
            allow_unsafe=args.allow_unsafe_full_graphs,
            worker_init=args.worker_init or [],
        )
        preflight_failed, skipped = _failure_status_counts(preflight_failures)
        if preflight_failures:
            print(
                "Full-graph preflight: "
                f"{len(repros)} runnable, {skipped} skipped, {preflight_failed} failed"
            )
        if not repros:
            elapsed_total = 0.0
            print(
                f"\nDone: 0 ok, {preflight_failed} failed, {skipped} skipped "
                f"in {elapsed_total:.1f}s"
            )
            if args.output:
                _write_results_output(
                    args.output,
                    {},
                    preflight_failures,
                    total=total_requested,
                    done=0,
                    failed=preflight_failed,
                    skipped=skipped,
                    elapsed=elapsed_total,
                    workload_kind=workload_kind,
                    extra_inductor_config=extra_inductor_config,
                    config_metadata=benchmark_config,
                )
                print(f"[output] Wrote {args.output}")
            if args.merge_into:
                _merge_into_baseline(
                    args.merge_into,
                    {},
                    preflight_failures,
                    workload_kind=workload_kind,
                    extra_inductor_config=extra_inductor_config,
                    config_metadata=benchmark_config,
                )
            return

    gpus = _filter_gpus(matching_gpus(args.device_kind), args.gpus)
    selected_kinds = {gpu["kind"] for gpu in gpus}
    if len(selected_kinds) > 1 and args.device_kind is None:
        parser.error(
            "selected GPUs span multiple hardware kinds "
            f"({', '.join(sorted(selected_kinds))}); pass --device-kind so "
            "roofline and oracle results are hardware-specific"
        )
    hardware_kind = next(iter(selected_kinds)) if selected_kinds else _UNKNOWN

    task_duration_ledger = None
    task_duration_ledger_path = args.task_duration_ledger
    if task_duration_ledger_path is not None:
        try:
            task_duration_ledger = _load_task_duration_ledger(
                task_duration_ledger_path
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f"invalid --task-duration-ledger: {exc}")
        repros, known_duration_count = _sort_tasks_by_known_duration(
            repros,
            task_duration_ledger,
            workload_kind,
            hardware_kind,
        )
        print(
            "Task duration ledger: "
            f"{known_duration_count}/{len(repros)} known; "
            "known tasks queued longest-first"
        )

    if args.compile_time and len(gpus) > 1:
        print(f"[compile-time] serializing to 1 GPU: {gpus[0]['index']}:{gpus[0]['kind']}")
        gpus = gpus[:1]

    # Lock the SM clock of exactly the GPUs this sweep uses (best-effort, never
    # fatal — see _lock_gpu_clocks for the non-blocking contract). Reset on exit
    # via atexit so the node isn't left pinned regardless of how main() returns
    # (normal exit, worker-death break, or an unexpected exception). We only ever
    # reset the GPUs we actually locked. atexit reset is itself non-blocking.
    locked_indices: set[str] = set()
    if args.lock_clocks:
        locked_indices = _lock_gpu_clocks(
            [g["index"] for g in gpus], args.lock_clocks_mhz
        )
        if locked_indices and args.reset_clocks:
            import atexit
            atexit.register(_reset_gpu_clocks, locked_indices)
    # Recorded with the results; merges refuse to combine measurements from
    # different hardware kinds or clock policies.
    hardware_metadata = {
        "hardware_kind": hardware_kind,
        "gpu_names": [gpu["name"] for gpu in gpus],
        "gpu_indices": [gpu["index"] for gpu in gpus],
        "clock_lock": (
            ("locked" if len(locked_indices) == len(gpus) else "lock_failed")
            if args.lock_clocks
            else "unlocked"
        ),
        "clock_lock_requested_mhz": args.lock_clocks_mhz if args.lock_clocks else None,
        "timing_method": _timing_method(args),
    }

    try:
        n_workers, workers_per_gpu = _compute_worker_count(
            num_repros=len(repros),
            num_gpus=len(gpus),
            max_workers=args.max_workers,
            workers_per_gpu=args.workers_per_gpu,
            workload_kind=workload_kind,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.peak_memory or args.profile or args.memory_snapshot:
        # --peak-memory / --profile / --memory-snapshot: 1 worker per GPU.
        workers_per_gpu = 1
        n_workers = min(n_workers, len(gpus))

    if args.compile_time:
        n_workers, workers_per_gpu = 1, 1

    if args.oracles:
        task_label, task_unit = "oracle shape-points", "point"
    elif args.full_graphs:
        task_label, task_unit = "full graphs", "graph"
    elif shard_repros:
        task_label, task_unit = "shape-points", "point"
    else:
        task_label, task_unit = "repros", "repro"
    if args.oracles:
        print(f"Benchmarking {len(repros)} {task_label} from {oracle_n_dirs} dirs "
              f"across {n_workers} workers on {len(gpus)} GPUs (sharded per shape)")
    else:
        print(f"Benchmarking {len(repros)} {task_label} across {n_workers} workers on {len(gpus)} GPUs")
    gpu_labels = [f"{g['index']}:{g['kind']}" for g in gpus]
    print(f"  GPUs: {', '.join(gpu_labels)}")
    print(f"  Workers per GPU cap: {workers_per_gpu}")
    if args.share_cache:
        print(f"  Shared inductor cache: {_SHARED_CACHE_DIR}")
    print(f"  Prefetch: enabled (overlaps module loading with GPU timing)")
    if extra_inductor_config:
        print(f"  Extra inductor config: {extra_inductor_config}")
    if worker_init:
        print(f"  Worker init: {', '.join(worker_init)}")
        if not (
            extra_inductor_config.get("force_disable_caches")
            or not args.share_cache
        ):
            print(
                "  NOTE: --worker-init with a shared, enabled Inductor cache. "
                "A registration outside the cache key will not invalidate it, "
                "so a later sweep can be served an earlier one's graphs."
            )
    print()

    # Fill task queue (use regular queue since workers are threads)
    import queue
    task_queue = queue.Queue()
    for r in repros:
        task_queue.put(r)
    result_queue = queue.Queue()
    root = str(Path(__file__).resolve().parents[1])

    args_dict = {
        "root": root,
        "all_shapes": args.all_shapes,
        "no_cd": args.no_cd,
        "compiled_nocudagraphs": args.compiled_nocudagraphs,
        "check_numerics": args.check_numerics,
        "numerics_seeds": args.numerics_seeds,
        "n_warmup": args.n_warmup,
        "n_rep": args.n_rep,
        "share_cache": args.share_cache,
        "strict_gpu_lock": args.strict_gpu_lock,
        "n_workers": n_workers,
        "extra_inductor_config": extra_inductor_config,
        "worker_init": worker_init,
        "workload_kind": workload_kind,
        "compile_time": args.compile_time,
        "peak_memory": args.peak_memory,
        "profile": args.profile,
        "profile_dir": str(args.profile_dir),
        "profile_details": args.profile_details,
        "memory_snapshot": args.memory_snapshot,
        "memory_snapshot_dir": str(args.memory_snapshot_dir),
        "models_root": str(Path(root) / args.models_root),
        "tag": args.tag or "latest",
        "dynamic_full_graphs": args.dynamic_full_graphs,
    }

    if args.oracles:
        # Reuse all the existing orchestration (task queue, GPU round-robin,
        # workers-per-gpu, INDUCTOR_GPU_BENCH_LOCK) — only swap the per-worker
        # subprocess script for the oracle check+bench loop.
        args_dict["_persistent_worker_script_factory"] = _oracle_worker_script

    # Use threads — the actual GPU work is in subprocess.Popen children,
    # so GIL isn't a bottleneck (threads just do pipe I/O).
    import threading
    workers = []
    for i in range(n_workers):
        gpu = gpus[i % len(gpus)]  # round-robin GPUs across workers
        t = threading.Thread(
            target=_locked_worker,
            args=(gpu, task_queue, result_queue, args_dict),
            daemon=True,
        )
        t.start()
        workers.append(t)

    # Collect results
    all_results = {}
    failures = dict(preflight_failures)
    done = 0
    failed = 0
    start_time = time.time()
    last_progress_time = time.time()

    while done + failed < len(repros):
        try:
            result = result_queue.get(timeout=30)
        except Exception:
            # No result in 30s — check worker health
            elapsed = time.time() - start_time
            alive = sum(1 for p in workers if p.is_alive())
            rate = (done + failed) / max(elapsed, 1) * 60
            remaining = len(repros) - done - failed
            eta = remaining / max(rate, 0.01)

            if alive == 0:
                print(f"\n[WARN] All workers dead! {done} ok, {failed} failed, "
                      f"{remaining} remaining. Aborting.")
                break

            # Periodic progress update every 30s of silence
            print(f"  [{done+failed}/{len(repros)}] ... {alive} workers alive, "
                  f"{rate:.1f} {task_unit}s/min, ETA {eta:.0f}min, elapsed {elapsed/60:.1f}min",
                  flush=True)
            continue

        repro_name = _task_display_name(result["repro"])
        if task_duration_ledger is not None:
            try:
                _update_task_duration_ledger(
                    task_duration_ledger_path,
                    task=result["repro"],
                    workload_kind=workload_kind,
                    hardware_kind=hardware_kind,
                    wall_time_s=result["elapsed"],
                    status=result["status"],
                )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(
                    f"[task-duration-ledger] disabling after write failure: {exc}",
                    flush=True,
                )
                task_duration_ledger = None
        if result["status"] == "ok":
            done += 1
            if args.oracles:
                from oracle_harness import _INVALID_STATUSES
                best_us = None
                for label, r in _metric_result_items(result["results"]):
                    us = r.get("oracle_us")
                    if (r.get("status") not in _INVALID_STATUSES
                            and isinstance(us, (int, float))
                            and (best_us is None or us < best_us)):
                        best_us = us
                metric_str = f"oracle={best_us:.1f}us" if best_us else "no-valid-point"
            else:
                best_gap = None
                for label, r in _metric_result_items(result["results"]):
                    gap = r.get("gap_cd") or r.get("gap_default")
                    if gap and (best_gap is None or gap > best_gap):
                        best_gap = gap
                metric_str = f"gap={best_gap:.2f}x" if best_gap else "gap=?"
                kernel_us = [r["kernel_us"] for _, r in _metric_result_items(result["results"])
                             if "kernel_us" in r]
                if kernel_us:
                    metric_str = f"kernel={min(kernel_us):.1f}us"
            print(f"  [{done+failed}/{len(repros)}] OK  gpu={result['gpu']}  "
                  f"{result['elapsed']:.1f}s  {metric_str}  {repro_name}", flush=True)
            all_results[result["repro"]] = result["results"]
        else:
            failed += 1
            failure = {
                "status": "failed",
                "gpu": result.get("gpu"),
                "elapsed": result.get("elapsed"),
                "error": result.get("error", ""),
                "category": result.get("category", "runtime_error"),
                "reason": result.get("reason") or result.get("error", ""),
                "hint": result.get("hint") or "Inspect worker stderr or rerun this workload directly.",
            }
            for key in (
                "exception_type",
                "failure_classification",
                "failed_variant",
                "numerics",
            ):
                if result.get(key) is not None:
                    failure[key] = result[key]
            failures[result["repro"]] = failure
            print(f"  [{done+failed}/{len(repros)}] FAIL gpu={result['gpu']}  "
                  f"{result['elapsed']:.1f}s  {repro_name}: {result['error'][:80]}", flush=True)

        # Incremental save every 50 results
        if args.output and args.oracles and (done + failed) % 50 == 0:
            _write_oracle_timings_output(
                args.output, all_results, failures, hardware_metadata
            )
        elif args.output and (done + failed) % 50 == 0:
            # Regroup sharded (repro, shape) keys back to bare repro.py paths so
            # the incremental snapshot uses the same schema as the final write
            # (a no-op on un-sharded keys).
            if shard_repros:
                snap_results = _regroup_sharded_repro_results(all_results)
                snap_failures = _regroup_sharded_repro_failures(snap_results, failures)
            else:
                snap_results, snap_failures = all_results, failures
            snap_repro_counts = _repro_status_counts(
                snap_results,
                snap_failures,
                total=requested_repro_total,
            )
            _write_results_output(
                args.output,
                snap_results,
                snap_failures,
                total=total_requested,
                done=done,
                failed=failed + preflight_failed,
                skipped=skipped,
                elapsed=time.time() - start_time,
                workload_kind=workload_kind,
                repro_total=snap_repro_counts[0],
                repro_done=snap_repro_counts[1],
                repro_failed=snap_repro_counts[2],
                repro_skipped=snap_repro_counts[3],
                extra_inductor_config=extra_inductor_config,
                config_metadata=benchmark_config,
                hardware_metadata=hardware_metadata,
            )

    # Wait for workers
    for p in workers:
        p.join(timeout=10)

    # Check for unfinished work
    remaining = len(repros) - done - failed
    if remaining > 0:
        print(f"\n[WARN] {remaining} {task_unit}s were not completed (workers died)")
        if not args.full_graphs:
            print(f"  Re-run with same --tag to fill gaps.")

    completed_task_keys = {
        *(str(task) for task in all_results),
        *(str(task) for task in failures),
    }
    (
        merge_partial_repros,
        merge_complete_repros,
        incomplete_repros,
    ) = _merge_repro_scopes(
        requested_task_keys,
        completed_task_keys,
        partial_repros,
    )
    if incomplete_repros and args.merge_into:
        print(
            "[merge-into] preserving unmeasured points for incomplete repros: "
            + ", ".join(sorted(incomplete_repros))
        )

    elapsed_total = time.time() - start_time
    total_failed = failed + preflight_failed
    print(f"\nDone: {done} ok, {total_failed} failed, {skipped} skipped in {elapsed_total:.1f}s "
          f"({elapsed_total/max(done+failed,1):.1f}s/{task_unit} effective)")

    # REGROUP (repro sharding): collapse the per-(repro, shape) sharded payloads
    # — keyed by "<repro.py>::SHAPE::<label>", each carrying one shape — back
    # under their bare repro.py path with every shape merged inside, so the
    # output JSON / perf.json / merge schema is identical to the un-sharded
    # in-worker-loop path. A no-op on bare repro keys (un-sharded). Failures are
    # likewise folded back per repro.py path.
    if shard_repros:
        all_results = _regroup_sharded_repro_results(all_results)
        failures = _regroup_sharded_repro_failures(all_results, failures)

    repro_counts = _repro_status_counts(
        all_results,
        failures,
        total=requested_repro_total,
    )

    # Save perf.json per repro
    if args.update_perf and all_results:
        hardware = args.hardware or gpus[0]["kind"]
        tag = args.tag or "latest"
        for repro_path, results in all_results.items():
            perf_path = Path(repro_path).parent / "perf.json"
            if perf_path.exists():
                perf = json.loads(perf_path.read_text())
            else:
                perf = {}
            if hardware not in perf:
                perf[hardware] = {}
            if tag not in perf[hardware]:
                perf[hardware][tag] = {}
            elif not _tagged_perf_context_allows_overlay(
                perf[hardware][tag],
                results,
                benchmark_config,
            ):
                perf[hardware][tag] = {}
            semantic_config = semantic_benchmark_config(benchmark_config)
            for shape_label, r in _metric_result_items(results):
                entry = {k: v for k, v in r.items()}
                entry["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                entry["benchmark_config"] = semantic_config
                perf[hardware][tag][shape_label] = entry
            perf_path.write_text(json.dumps(perf, indent=2))
        print(f"[perf] Updated perf.json for {len(all_results)} repros (hardware={hardware}, tag={tag})")

    # Summary report
    if all_results:
        gaps = []
        for repro_path, results in all_results.items():
            for label, r in _metric_result_items(results):
                gap = r.get("gap_cd") or r.get("gap_default")
                if gap is not None:
                    gaps.append((gap, Path(repro_path).parent.name, label,
                                 r.get("total_bytes", r.get("naive_io_bytes", 0))))
        if gaps:
            gaps.sort(reverse=True)
            print(f"\n{'='*70}")
            print(f"Top gaps (worst SOL ratio):")
            for gap, name, label, nbytes in gaps[:15]:
                size_str = f"{nbytes/1024:.0f}KB" if nbytes < 1e6 else f"{nbytes/1e6:.1f}MB"
                print(f"  {gap:5.2f}x  {size_str:>8s}  {name}  [{label}]")
            avg_gap = sum(g for g, *_ in gaps) / len(gaps)
            at_sol = sum(1 for g, *_ in gaps if g <= 1.1)
            print(f"\n  Median gap: {sorted(g for g,*_ in gaps)[len(gaps)//2]:.2f}x")
            print(f"  Mean gap:   {avg_gap:.2f}x")
            print(f"  At SOL (<=1.1x): {at_sol}/{len(gaps)} ({at_sol*100//len(gaps)}%)")

    # Optional JSON output — include metadata for staleness detection
    if args.output and args.oracles:
        timed = _write_oracle_timings_output(
            args.output, all_results, failures, hardware_metadata
        )
        n_priced = sum(1 for k in timed if not k.startswith("_"))
        n_failed = len(timed.get("__failures__", {}))
        print(f"[output] Wrote {args.output} "
              f"({n_priced} oracle dirs with valid oracle_us, "
              f"{n_failed} unpriced)")
    elif args.output:
        _write_results_output(
            args.output,
            all_results,
            failures,
            total=total_requested,
            done=done,
            failed=total_failed,
            skipped=skipped,
            elapsed=elapsed_total,
            workload_kind=workload_kind,
            repro_total=repro_counts[0],
            repro_done=repro_counts[1],
            repro_failed=repro_counts[2],
            repro_skipped=repro_counts[3],
            extra_inductor_config=extra_inductor_config,
            config_metadata=benchmark_config,
            hardware_metadata=hardware_metadata,
        )
        print(f"[output] Wrote {args.output}")

    # Merge into existing baseline
    if args.merge_into and args.oracles:
        print("[merge-into] not supported in --oracles mode "
              "(flat timings schema differs from the path-keyed baseline); "
              "skipped.")
    elif args.merge_into:
        _merge_into_baseline(
            args.merge_into,
            all_results,
            failures,
            workload_kind=workload_kind,
            partial_repros=merge_partial_repros,
            complete_repros=merge_complete_repros,
            extra_inductor_config=extra_inductor_config,
            config_metadata=benchmark_config,
            hardware_metadata=hardware_metadata,
        )


def _worker_python_command(script: str, *, no_site: bool | None = None) -> list[str]:
    """Build a worker command that preserves the parent's site-import mode.

    A packaged launcher that runs Python with -S must start workers the same
    way, and may name a different launcher in BETTER_BENCH_PYTHON_LAUNCHER
    (unset or empty: sys.executable).
    """
    if no_site is None:
        no_site = bool(sys.flags.no_site)
    flags = ["-S"] if no_site else []
    executable = os.environ.get("BETTER_BENCH_PYTHON_LAUNCHER") or sys.executable
    return [executable, *flags, "-u", "-c", script]


def _worker_env() -> dict[str, str]:
    """Environment for a worker interpreter (see _worker_python_command).

    A packaged binary (e.g. a buck .par) sets sys.path and the runtime library
    path in its launcher and then clears PYTHONPATH/LD_LIBRARY_PATH, so a bare
    sys.executable cannot import torch. Reuse what Inductor passes to its own
    compile subprocesses: the parent's sys.path and library path.
    """
    from torch._inductor.utils import get_ld_library_path, python_subprocess_env

    env = python_subprocess_env()
    if ld_library_path := get_ld_library_path():
        env["LD_LIBRARY_PATH"] = ld_library_path
    return env


def _locked_worker(gpu: dict, task_queue, result_queue, args_dict):
    """Run persistent worker subprocess on a GPU, respawn on CUDA error.

    No process-level batch GPU lock. Workers serialize timing with
    INDUCTOR_GPU_BENCH_LOCK, while CPU-only module loading can overlap. With
    --strict-gpu-lock, workers also serialize CUDA setup/warmup/capture against
    timing windows via shared/exclusive lock upgrades.
    """
    import collections
    import subprocess
    import threading

    if True:  # was: with gpu_lock(...) — now using inductor-level lock instead
        env = _worker_env()
        env["CUDA_VISIBLE_DEVICES"] = gpu["index"]
        # Enable the per-GPU exclusive lock used by inductor benchmark calls
        # and the direct harness CUDA setup/timing sections below.
        env["INDUCTOR_GPU_BENCH_LOCK"] = "1"
        # Share inductor cache across workers to avoid redundant compilation
        if args_dict.get("share_cache", True):
            env["TORCHINDUCTOR_CACHE_DIR"] = _SHARED_CACHE_DIR

        proc = None
        stderr_tail = collections.deque(maxlen=20)

        def _stderr_summary():
            lines = [line for line in stderr_tail if line]
            if not lines:
                return ""
            return "stderr: " + " | ".join(lines[-3:])[:300]

        def _spawn_worker():
            nonlocal stderr_tail
            stderr_tail = collections.deque(maxlen=20)
            script_factory = args_dict.get("_persistent_worker_script_factory")
            if script_factory is None:
                script = _persistent_worker_script(gpu["index"], args_dict)
            else:
                script = script_factory(gpu["index"], args_dict)
            p = subprocess.Popen(
                _worker_python_command(script),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1,
                env=env, cwd=args_dict["root"],
            )

            def _drain_stderr():
                if p.stderr is None:
                    return
                for stderr_line in p.stderr:
                    stderr_line = stderr_line.rstrip()
                    if stderr_line:
                        stderr_tail.append(stderr_line)

            threading.Thread(
                target=_drain_stderr,
                name=f"bench-worker-stderr-gpu-{gpu['index']}",
                daemon=True,
            ).start()
            return p

        def _kill_worker(p):
            if p is None:
                return
            if p.poll() is None:
                try:
                    if p.stdin is not None:
                        p.stdin.write("EXIT\n")
                        p.stdin.flush()
                except Exception:
                    pass
                try:
                    p.wait(timeout=2)
                except Exception:
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except Exception:
                        p.kill()
                        try:
                            p.wait(timeout=5)
                        except Exception:
                            pass
            for stream in (p.stdin, p.stdout, p.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass

        # Prefetch: keep at most one next repro local so we can send PREFETCH
        # hints while the worker is timing the current repro without starving
        # peer workers at the start of small runs.
        # The worker will pre-import the next module (CPU-bound) while the
        # current do_bench is running (GPU-bound), overlapping the two phases.
        pending_repros = []

        def _grab_next_batch(max_prefetch=2, reserve_for_peers=0):
            """Pull up to max_prefetch items from the queue into pending_repros."""
            while len(pending_repros) < max_prefetch:
                if reserve_for_peers and task_queue.qsize() <= reserve_for_peers:
                    break
                try:
                    pending_repros.append(task_queue.get_nowait())
                except Exception:
                    break

        while True:
            if not pending_repros:
                _grab_next_batch(max_prefetch=1)
                if not pending_repros:
                    break

            repro_path = pending_repros.pop(0)
            _grab_next_batch(
                max_prefetch=2,
                reserve_for_peers=max(0, int(args_dict.get("n_workers", 1)) - 1),
            )

            # Ensure we have a live worker
            if proc is None or proc.poll() is not None:
                _kill_worker(proc)
                proc = _spawn_worker()

            start = time.time()
            try:
                # Send prefetch hint for NEXT repro (worker will pre-import it
                # in a background thread while timing the current one)
                if pending_repros:
                    prefetch_target = str(pending_repros[0])
                    if args_dict.get("workload_kind") == "repro":
                        prefetch_target = _split_shape_task_key(
                            prefetch_target
                        )[0]
                    proc.stdin.write(f"PREFETCH:{prefetch_target}\n")
                    proc.stdin.flush()

                # Send actual benchmark request
                proc.stdin.write(str(repro_path) + "\n")
                proc.stdin.flush()

                line = proc.stdout.readline()
                elapsed = time.time() - start

                if not line:
                    # Worker died
                    returncode = proc.poll()
                    error = f"worker exited without a result (returncode={returncode})"
                    stderr = _stderr_summary()
                    if stderr:
                        error = f"{error}; {stderr}"
                    _kill_worker(proc)
                    proc = None
                    result_queue.put({
                        "repro": str(repro_path),
                        "gpu": gpu["index"],
                        "status": "failed",
                        "elapsed": elapsed,
                        "error": error[:1000],
                    })
                    continue

                line = line.strip()
                if line.startswith("{"):
                    results = json.loads(line)
                    # Validate result-repro alignment: the worker embeds the
                    # repro path it actually benchmarked in "_repro". If this
                    # doesn't match what we sent, the stdout stream is misaligned
                    # (e.g., due to stray prints from module loading polluting
                    # the result pipe before our stdout-redirect fix took effect).
                    result_repro = results.pop("_repro", None)
                    expected = str(repro_path)
                    if result_repro is not None and result_repro != expected:
                        # MISALIGNMENT DETECTED: kill worker to reset the pipe.
                        # Report as failure — we cannot trust this result.
                        error = (
                            f"result misalignment: expected repro "
                            f"'{_task_display_name(expected)}' but worker returned "
                            f"result for '{_task_display_name(result_repro)}'. "
                            f"Killed worker to reset stdout pipe."
                        )
                        _kill_worker(proc)
                        proc = None
                        result_queue.put({
                            "repro": str(repro_path),
                            "gpu": gpu["index"],
                            "status": "failed",
                            "elapsed": elapsed,
                            "error": error[:1000],
                        })
                        continue
                    error_payload = results.pop("__error__", None)
                    if error_payload is not None:
                        result_queue.put({
                            "repro": str(repro_path),
                            "gpu": gpu["index"],
                            "status": "failed",
                            "elapsed": elapsed,
                            "error": str(error_payload.get("error", ""))[:1000],
                            "category": error_payload.get("category", "runtime_error"),
                            "reason": error_payload.get("reason"),
                            "hint": error_payload.get("hint"),
                            "exception_type": error_payload.get("exception_type"),
                            "failure_classification": error_payload.get(
                                "failure_classification"
                            ),
                            "failed_variant": error_payload.get("failed_variant"),
                            "numerics": error_payload.get("numerics"),
                        })
                        continue
                    result_queue.put({
                        "repro": str(repro_path),
                        "gpu": gpu["index"],
                        "status": "ok",
                        "elapsed": elapsed,
                        "results": results,
                    })
                elif "CUDA_ERROR" in line:
                    # Worker will exit, respawn on next iteration
                    error = line[:200]
                    stderr = _stderr_summary()
                    if stderr:
                        error = f"{error}; {stderr}"
                    _kill_worker(proc)
                    proc = None
                    result_queue.put({
                        "repro": str(repro_path),
                        "gpu": gpu["index"],
                        "status": "failed",
                        "elapsed": elapsed,
                        "error": error[:1000],
                    })
                else:
                    error = line[:200]
                    stderr = _stderr_summary()
                    if stderr:
                        error = f"{error}; {stderr}"
                    result_queue.put({
                        "repro": str(repro_path),
                        "gpu": gpu["index"],
                        "status": "failed",
                        "elapsed": elapsed,
                        "error": error[:1000],
                    })
            except Exception as e:
                _kill_worker(proc)
                proc = None
                result_queue.put({
                    "repro": str(repro_path),
                    "gpu": gpu["index"],
                    "status": "failed",
                    "elapsed": time.time() - start,
                    "error": str(e)[:1000],
                    "category": "worker_parent_error",
                    "exception_type": type(e).__name__,
                })

        _kill_worker(proc)


def _oracle_worker_script(gpu_idx: str, args_dict: dict) -> str:
    """Persistent worker that benchmarks v2 oracles, one canonical dir per line.

    Mirrors the `python -m oracle_harness <dir> --bench` CLI loop in
    oracle_harness._runner_main (check first, then bench_oracle per shape
    point, gated on the per-point numerics check). Reuses bench_oracle, which
    already honors INDUCTOR_GPU_BENCH_LOCK via _gpu_exclusive_lock — the env
    var is set by _locked_worker, so the per-GPU exclusive timing lock is
    respected with no extra wiring here.

    The result JSON per dir is:
        {
          "<label>": {"oracle_us": float, "compile_us": float,
                      "ratio": float, "status": str},
          ...,
          "_repro": "<dir path>",   # parent-side alignment check
        }
    Invalid/failing points carry a "status" in oracle_harness._INVALID_STATUSES
    and no oracle_us, so the aggregator excludes them.

    Uses the same fd-isolation as _persistent_worker_script: bench_oracle and
    check_oracle_all_shapes print progress/JSON to stdout; we redirect fd 1 to
    stderr so only our result JSON reaches the parent's result pipe.
    """
    skip_check = bool(args_dict.get("oracle_skip_check", False))
    extra_inductor_config = args_dict.get("extra_inductor_config", {}) or {}
    worker_init_source = _worker_init_source(args_dict)
    return f'''
import sys, json, os, io
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_idx}"

# Isolate the result pipe before imports or --worker-init can write to stdout.
# Keep a private dup of the original stdout for results; point fd 1 (and Python
# stdout) at stderr so native and Python diagnostics cannot corrupt the JSON
# protocol.
_result_fd = os.dup(1)
_result_file = os.fdopen(_result_fd, "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import torch  # noqa: F401  (init CUDA in this subprocess)
from pathlib import Path
from oracle_harness import (
    _load_oracle_module,
    check_oracle_all_shapes,
    bench_oracle,
    get_inputs,
    get_repro_instance,
    _INVALID_STATUSES,
)
from repro_harness import (
    compile_policy_from_config,
    load_shape_configs,
    make_inputs_from_config,
)
import torch._inductor.config as inductor_config
# --inductor-config knobs (dotted names ok; names validated in the parent).
inductor_config.load_config({extra_inductor_config!r})
{worker_init_source}

WARMUP = {args_dict["n_warmup"]}
REP = {args_dict["n_rep"]}
SKIP_CHECK = {skip_check}
SHAPE_SEP = {_SHAPE_TASK_SEP!r}
DEFAULT_SHAPE_TOKEN = {_DEFAULT_SHAPE_TOKEN!r}

def bench_oracle_point(canonical_dir, shape_label):
    """Bench ONE (dir, shape) point — the sharded task unit.

    Runs the numerics gate for just this shape (check_oracle_all_shapes
    point=...) then bench_oracle for it. bench_oracle does its own per-shape
    torch._dynamo.reset() + fresh static compile (commit 4ca6d532b), so a
    single-shape task is identical in measurement to that shape's iteration of
    the per-dir loop — sharding never reuses dynamo state across shapes.

    Returns {{label: <point result>}} so the parent can regroup all of a dir's
    shape points into one per-dir payload identical to the un-sharded path.
    """
    mod, fn, d = _load_oracle_module(canonical_dir)
    repro_id = d.name
    repro_file = d / "repro.py"
    configs = load_shape_configs(str(repro_file))

    if shape_label == DEFAULT_SHAPE_TOKEN or not configs:
        # Dir with no shape configs: single default point.
        instance = get_repro_instance(d)
        compile_policy = compile_policy_from_config(
            next(iter(configs.values()), None)
        )
        check = {{}}
        if not SKIP_CHECK:
            check = check_oracle_all_shapes(fn, d, repro_id, skip_stochastic=True)
        passed = True
        if not SKIP_CHECK:
            passed = all(v not in ("fail", False) for v in check.values())
        if passed:
            inputs = get_inputs(d)
            return {{"default": bench_oracle(
                fn, instance, inputs, repro_id, warmup=WARMUP, rep=REP,
                compile_policy=compile_policy)}}
        return {{"default": {{"repro_id": repro_id,
                             "compile_policy": compile_policy,
                             "status": "UNVERIFIED_NUMERICS"}}}}

    if shape_label not in configs:
        return {{shape_label: {{"repro_id": repro_id + "_" + shape_label,
                               "compile_policy": {{}},
                               "status": "NO_ORACLE_FOR_SHAPE"}}}}

    config = configs[shape_label]
    instance = get_repro_instance(d)
    compile_policy = compile_policy_from_config(config)
    point_id = repro_id + "_" + shape_label
    passed = True
    if not SKIP_CHECK:
        # Narrow the numerics gate to just this shape point.
        check = check_oracle_all_shapes(
            fn, d, repro_id, skip_stochastic=True, point=shape_label)
        passed = all(v not in ("fail", False) for v in check.values())
    if passed:
        inputs = make_inputs_from_config(config)
        return {{shape_label: bench_oracle(
            fn, instance, inputs, point_id, warmup=WARMUP, rep=REP,
            compile_policy=compile_policy, point=config.get("shape_hash"))}}
    return {{shape_label: {{"repro_id": point_id,
                           "compile_policy": compile_policy,
                           "status": "UNVERIFIED_NUMERICS"}}}}

def bench_oracle_dir(canonical_dir):
    mod, fn, d = _load_oracle_module(canonical_dir)
    repro_id = d.name
    repro_file = d / "repro.py"
    configs = load_shape_configs(str(repro_file))

    # Numerics check gate (mirror CLI: --bench implies --check).
    check = {{}}
    if not SKIP_CHECK:
        check = check_oracle_all_shapes(fn, d, repro_id, skip_stochastic=True)

    results = {{}}
    if not configs:
        instance = get_repro_instance(d)
        compile_policy = {{}}
        passed = True
        if not SKIP_CHECK:
            passed = all(v not in ("fail", False) for v in check.values())
        if passed:
            inputs = get_inputs(d)
            results["default"] = bench_oracle(
                fn, instance, inputs, repro_id, warmup=WARMUP, rep=REP,
                compile_policy=compile_policy)
        else:
            results["default"] = {{"repro_id": repro_id,
                                   "compile_policy": compile_policy,
                                   "status": "UNVERIFIED_NUMERICS"}}
        return results

    for label, config in configs.items():
        instance = get_repro_instance(d)
        compile_policy = compile_policy_from_config(config)
        point_id = f"{{repro_id}}_{{label}}"
        passed = True
        if not SKIP_CHECK:
            passed = check.get(label) not in ("fail", False)
        if passed:
            inputs = make_inputs_from_config(config)
            results[label] = bench_oracle(
                fn, instance, inputs, point_id, warmup=WARMUP, rep=REP,
                compile_policy=compile_policy, point=config.get("shape_hash"))
        else:
            results[label] = {{"repro_id": point_id,
                               "compile_policy": compile_policy,
                               "status": "UNVERIFIED_NUMERICS"}}
    return results

for line in sys.stdin:
    line = line.strip()
    if not line or line == "EXIT":
        break
    if line.startswith("PREFETCH:"):
        # No-op for oracles: per-dir module load is cheap relative to bench.
        continue
    try:
        # Sharded task key: "<dir>::SHAPE::<label>" -> bench ONE shape point.
        # A bare dir path (no separator) falls back to the whole-dir loop.
        if SHAPE_SEP in line:
            canonical_dir, shape_label = line.rsplit(SHAPE_SEP, 1)
            results = bench_oracle_point(canonical_dir, shape_label)
        else:
            results = bench_oracle_dir(line)
        results["_repro"] = line
        _result_file.write(json.dumps(results, default=str) + "\\n")
        _result_file.flush()
    except Exception as e:
        if "CUDA" in str(e) or "device-side assert" in str(e):
            _result_file.write(f"CUDA_ERROR: {{str(e)[:1000]}}\\n")
            _result_file.flush()
            sys.exit(1)
        _result_file.write(json.dumps({{
            "_repro": line,
            "__error__": {{
                "status": "failed",
                "category": "runtime_error",
                "exception_type": type(e).__name__,
                "error": str(e)[:1000],
                "reason": "oracle worker failed while benchmarking dir/point",
                "hint": "Run `python -m oracle_harness <dir> --bench` directly.",
            }},
        }}) + "\\n")
        _result_file.flush()
'''


def _persistent_worker_script(gpu_idx: str, args_dict: dict) -> str:
    """Script for a persistent worker that reads repro paths from stdin.

    Supports PREFETCH:<path> commands to pre-import the next repro module
    in a background thread, overlapping CPU-bound module loading with
    GPU-bound timing of the current repro.

    PROTOCOL FIX: each JSON result now includes a "_repro" key identifying
    which repro produced it. The parent validates this matches expectations
    to detect and recover from stdout pipeline misalignment (e.g., if a
    prefetch thread or module import prints to stdout, shifting the result
    stream).
    """
    extra_inductor_config = args_dict.get("extra_inductor_config", {}) or {}
    worker_init_source = _worker_init_source(args_dict)
    shape_selector_source = inspect.getsource(_shape_items_for_task)
    return f'''
import builtins, contextlib, fcntl, gc, io, re, sys, json, os, tempfile, threading, time
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_idx}"

# Dedicated result fd: preserve the original stdout pipe for results, then
# redirect fd 1 before imports or --worker-init can emit diagnostics. Native
# and Python stdout now go to stderr and cannot corrupt the JSON protocol.
_result_fd = os.dup(1)
_result_file = os.fdopen(_result_fd, "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import torch, torch._dynamo
import torch._inductor.config as inductor_config
import torch._inductor.metrics as inductor_metrics
from triton.testing import do_bench
import importlib.util, math
from repro_harness import (
    _unique_graph_count, bench_custom_kernel_point, compile_policy_from_config, custom_kernel_meta, compile_repro, load_shape_configs,
    make_inputs_from_config, make_inputs_safely, preserve_compile_environment,
)
from byte_accounting import analyze_bytes_effective, sol_result_fields
from full_graph_harness import (
    FullGraphNumericsError, load_full_graph, load_full_graph_definition,
    make_inputs_from_full_graph_specs, prepare_full_graph_execution, result_metadata,
    run_numerics_gate, tensor_bytes,
)
from torch._inductor.utils import fresh_cache

STRICT_GPU_LOCK = {args_dict["strict_gpu_lock"]}
WORKLOAD_KIND = {args_dict.get("workload_kind", "repro")!r}
SHAPE_SEP = {_SHAPE_TASK_SEP!r}
_DEFAULT_SHAPE_TOKEN = {_DEFAULT_SHAPE_TOKEN!r}

{shape_selector_source}
PROFILE = {args_dict.get("profile", False)}
PROFILE_DIR = {args_dict.get("profile_dir", "profiles")!r}
PROFILE_DETAILS = {args_dict.get("profile_details", False)}
MEMORY_SNAPSHOT = {args_dict.get("memory_snapshot", False)}
MEMORY_SNAPSHOT_DIR = {args_dict.get("memory_snapshot_dir", "memory_snapshots")!r}
TAG = {args_dict.get("tag", "latest")!r}
COMPILED_NOCUDAGRAPHS = {args_dict.get("compiled_nocudagraphs", False)}
CHECK_NUMERICS = {args_dict.get("check_numerics", False)}
NUMERICS_SEEDS = {args_dict.get("numerics_seeds", 1)}

# --inductor-config knobs (dotted names ok; names validated in the parent).
inductor_config.load_config({extra_inductor_config!r})
{worker_init_source}

# --- Prefetch infrastructure ---
# Pre-imports the next repro module while the current one is being timed.
# Module loading (file I/O, AST parse, exec) is CPU-bound and can overlap
# with the GPU-bound do_bench calls of the previous repro.
_prefetch_cache = {{}}  # path -> repro tuple or FullGraphDefinition
_prefetch_lock = threading.Lock()
_GPU_BENCH_LOCK_STATE_NAME = "_torchinductor_gpu_benchmark_lock_state"
_GPU_BENCH_LOCK_MODES = {{"shared", "exclusive"}}

def _env_flag_enabled(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")

def _safe_lock_component(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()) or "unknown"

def _gpu_bench_lock_state():
    state = getattr(builtins, _GPU_BENCH_LOCK_STATE_NAME, None)
    if state is None:
        state = {{
            "mutex": threading.RLock(),
            "local": threading.local(),
        }}
        setattr(builtins, _GPU_BENCH_LOCK_STATE_NAME, state)
    return state

def _gpu_bench_flock_op(mode):
    if mode == "shared":
        return fcntl.LOCK_SH
    if mode == "exclusive":
        return fcntl.LOCK_EX
    raise ValueError(f"Unsupported GPU benchmark lock mode: {{mode!r}}")

def _write_gpu_lock_metadata(fd, gpu, mode, label):
    try:
        os.ftruncate(fd, 0)
        os.write(fd, (
            f"pid={{os.getpid()}}\\n"
            f"gpu={{gpu}}\\n"
            f"mode={{mode}}\\n"
            f"label={{label}}\\n"
            f"acquired_unix={{time.time():.0f}}\\n"
        ).encode())
        os.fsync(fd)
    except OSError:
        pass

def _release_fd(fd):
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)

@contextlib.contextmanager
def gpu_bench_lock(mode="exclusive"):
    if mode not in _GPU_BENCH_LOCK_MODES:
        raise ValueError(f"Unsupported GPU benchmark lock mode: {{mode!r}}")
    if not (
        _env_flag_enabled("INDUCTOR_GPU_BENCH_LOCK")
        or _env_flag_enabled("TORCHINDUCTOR_GPU_BENCH_LOCK")
    ):
        yield
        return
    lock_dir = (
        os.environ.get("INDUCTOR_GPU_BENCH_LOCK_DIR")
        or os.environ.get("TORCHINDUCTOR_GPU_BENCH_LOCK_DIR")
        or os.environ.get("COMPILE_UTILS_GPU_LOCK_DIR")
        or os.path.join(tempfile.gettempdir(), "compile_utils_gpu_locks")
    )
    os.makedirs(lock_dir, exist_ok=True)
    visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    gpu = _safe_lock_component(visible[0] if visible else "0")
    lock_path = os.path.join(lock_dir, f"gpu_{{gpu}}.lock")
    gate_path = os.path.join(lock_dir, f"gpu_{{gpu}}.gate")
    state = _gpu_bench_lock_state()
    mutex = state["mutex"]
    local = state["local"]
    depth = getattr(local, "depth", 0)
    if depth > 0:
        current_mode = getattr(local, "mode", None)
        fd = getattr(local, "fd", None)
        if current_mode == "exclusive" or current_mode == mode:
            local.depth = depth + 1
            try:
                yield
            finally:
                local.depth -= 1
            return
        if current_mode == "shared" and mode == "exclusive" and fd is not None:
            gate_fd = os.open(gate_path, os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(fd, fcntl.LOCK_UN)
            fcntl.flock(gate_fd, fcntl.LOCK_EX)
            fcntl.flock(fd, _gpu_bench_flock_op("exclusive"))
            _write_gpu_lock_metadata(fd, gpu, "exclusive", "bench_parallel_upgrade")
            local.mode = "exclusive"
            local.gate_fd = gate_fd
            local.depth = depth + 1
            try:
                yield
            finally:
                local.depth -= 1
                fcntl.flock(fd, _gpu_bench_flock_op("shared"))
                _write_gpu_lock_metadata(fd, gpu, "shared", "bench_parallel_setup")
                local.mode = "shared"
                local.gate_fd = None
                _release_fd(gate_fd)
            return
        local.depth = depth + 1
        try:
            yield
        finally:
            local.depth -= 1
        return
    with mutex:
        fd = None
        gate_fd = None
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
            gate_fd = os.open(gate_path, os.O_CREAT | os.O_RDWR, 0o666)
            if mode == "shared":
                # Writer-preferring turnstile: an exclusive waiter holds the
                # gate exclusively while waiting for existing shared holders to
                # drain, which prevents new setup work from entering shared.
                fcntl.flock(gate_fd, fcntl.LOCK_SH)
                fcntl.flock(fd, fcntl.LOCK_SH)
                _release_fd(gate_fd)
                gate_fd = None
            else:
                fcntl.flock(gate_fd, fcntl.LOCK_EX)
                fcntl.flock(fd, fcntl.LOCK_EX)
            label = "bench_parallel_setup" if mode == "shared" else "bench_parallel_do_bench"
            _write_gpu_lock_metadata(fd, gpu, mode, label)
            local.depth = 1
            local.mode = mode
            local.fd = fd
            local.gate_fd = gate_fd
            try:
                yield
            finally:
                local.depth = 0
                local.mode = None
                local.fd = None
                local.gate_fd = None
        finally:
            _release_fd(fd)
            _release_fd(gate_fd)

def _install_inductor_gpu_lock_hook():
    """Register this worker's lock with Inductor internal benchmark calls."""
    if not STRICT_GPU_LOCK:
        return
    try:
        import torch._inductor.runtime.benchmarking as inductor_benchmarking
    except Exception as exc:
        raise RuntimeError("--strict-gpu-lock requires Inductor benchmarking hooks") from exc

    set_context = getattr(inductor_benchmarking, "set_gpu_benchmark_lock_context", None)
    if set_context is None:
        raise RuntimeError(
            "--strict-gpu-lock requires torch._inductor.runtime.benchmarking."
            "set_gpu_benchmark_lock_context"
        )

    @contextlib.contextmanager
    def context_factory():
        with gpu_bench_lock("exclusive"):
            yield

    set_context(context_factory)

_install_inductor_gpu_lock_hook()

@contextlib.contextmanager
def gpu_setup_lock():
    if STRICT_GPU_LOCK:
        with gpu_bench_lock("shared"):
            yield
    else:
        yield

def _prefetch_module(repro_path):
    """Load a repro module into the cache (called from background thread).

    IMPORTANT: redirects stdout to /dev/null during module loading to prevent
    any print statements in the loaded module from polluting the JSON result
    stream on stdout (which would cause result misalignment in the parent).
    """
    try:
        # Redirect stdout in this thread to prevent pollution of the result pipe.
        # stderr is fine (parent drains it separately).
        _real_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            if WORKLOAD_KIND == "full_graph":
                definition = load_full_graph_definition(repro_path)
                with _prefetch_lock:
                    _prefetch_cache[repro_path] = definition
                return
            spec = importlib.util.spec_from_file_location("repro_prefetch", repro_path)
            mod = importlib.util.module_from_spec(spec)
            mod.device = torch.device
            mod.inf = math.inf
            mod.nan = math.nan
            spec.loader.exec_module(mod)
            instance = mod.Repro()
            configs = load_shape_configs(repro_path)
            with _prefetch_lock:
                _prefetch_cache[repro_path] = (mod, instance, configs)
        finally:
            sys.stdout = _real_stdout
    except Exception:
        pass  # prefetch failure is non-fatal; bench_one will load normally

def _get_or_load_module(repro_path):
    """Get module from prefetch cache, or load synchronously."""
    with _prefetch_lock:
        cached = _prefetch_cache.pop(repro_path, None)
    if cached is not None:
        return cached
    # Synchronous fallback
    spec = importlib.util.spec_from_file_location("repro", repro_path)
    mod = importlib.util.module_from_spec(spec)
    mod.device = torch.device
    mod.inf = math.inf
    mod.nan = math.nan
    spec.loader.exec_module(mod)
    instance = mod.Repro()
    configs = load_shape_configs(repro_path)
    return (mod, instance, configs)

def _get_or_load_full_graph(repro_path):
    with _prefetch_lock:
        cached = _prefetch_cache.pop(repro_path, None)
    definition = cached if cached is not None else load_full_graph_definition(repro_path)
    # Synthetic inputs and module attributes draw from the global torch RNG,
    # whose state otherwise depends on which graphs this worker ran before.
    torch.manual_seed(0)
    execution = prepare_full_graph_execution(
        definition,
        default_device="cuda",
        dynamic={None if args_dict.get("dynamic_full_graphs", False) else False},
    )
    inputs = execution.args()
    warm_bindings = (
        execution.warm_bindings() if execution.dynamic else [])
    warm_inputs = [execution.args(binding) for binding in warm_bindings]
    return execution, inputs, warm_bindings, warm_inputs, definition

N_ROUNDS = 5  # interleaved timing rounds for min-of-mins

def _capture_cudagraph(fn, inps, warm_inputs=()):
    """Compile warmup and capture a CUDAGraph.

    Returns ``(graph_or_fn, is_graph, measurement_recompiled)``. If CUDAGraph
    capture fails (some ops unsupported), the callable is returned directly.
    """
    with torch.no_grad():
        for warm in warm_inputs:
            fn(*warm)
        graphs_after_warm = _unique_graph_count()
        for _ in range(3):
            fn(*inps)
        measurement_recompiled = _unique_graph_count() > graphs_after_warm
        torch.cuda.synchronize()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn(*inps)
            torch.cuda.synchronize()
            return g, True, measurement_recompiled
        except Exception:
            return fn, False, measurement_recompiled

def _make_bench_callable(graph_or_fn, is_graph, inps):
    """Return a zero-arg callable suitable for do_bench."""
    if is_graph:
        return lambda: graph_or_fn.replay()
    else:
        return lambda: graph_or_fn(*inps)

def _first_calls(compiled, instance, calls):
    """Compile `compiled` by calling it on each of `calls` (argument lists), leaving the module's buffers as they
    were (a graph can update them)."""
    saved = [(b, b.to("cpu", copy=True)) for b in instance.buffers()]
    with gpu_setup_lock():
        with torch.no_grad():
            for args in calls:
                compiled(*args)
            for b, v in saved:
                b.copy_(v)
        torch.cuda.synchronize()
    del saved

def bench_full_graph_one(repro_path):
    (
        execution,
        inputs,
        warm_bindings,
        warm_inputs,
        _definition,
    ) = _get_or_load_full_graph(repro_path)
    instance = execution.module

    def make_numerics_inputs():
        # The execution's own argument adapter: a dynamic replay module takes
        # mark_dynamic'd inputs or extra live-symbol arguments.
        return list(execution.args())

    # Compile default
    inductor_metrics.reset()
    torch._dynamo.reset()
    # Each compile below runs before the GPU work that would otherwise leave its peak cached in this process (the
    # numerics gate's eager and float64 runs, CUDA graph capture): a compile can take tens of minutes, and processes
    # that share a GPU would see that memory held the whole time. A dynamic graph compiles on its warm bindings (the
    # calls _capture_cudagraph makes first), so a recompile at the measured binding still shows up as one.
    first_calls = warm_inputs or [inputs]
    gc.collect()
    torch.cuda.empty_cache()
    # Opt-in: cold-compile wall time.
    compile_time_s = None
    if {args_dict.get("compile_time", False)}:
        with fresh_cache():
            _t0 = time.perf_counter()
            compiled = execution.compile(fullgraph=CHECK_NUMERICS)
            with torch.no_grad():
                compiled(*inputs)
            torch.cuda.synchronize()
            compile_time_s = time.perf_counter() - _t0
    else:
        compiled = execution.compile(fullgraph=CHECK_NUMERICS)
        _first_calls(compiled, instance, first_calls)
    if not CHECK_NUMERICS:
        with gpu_setup_lock():
            with torch.no_grad():
                eager_out = instance(*inputs)
            torch.cuda.synchronize()
            input_bytes = tensor_bytes(inputs)
            output_bytes = tensor_bytes(eager_out)
            del eager_out
    numerics = None
    if CHECK_NUMERICS:
        # Checking requires fullgraph: graph breaks would leave eager code in the
        # "compiled" artifact being checked.
        with gpu_setup_lock():
            numerics, eager_out = run_numerics_gate(
                instance, compiled, make_numerics_inputs, label="default compiled",
                variant="default", seeds=1)
            torch.cuda.synchronize()
            input_bytes = tensor_bytes(inputs)
            output_bytes = tensor_bytes(eager_out)
            del eager_out
    with gpu_setup_lock():
        with torch.no_grad():
            (
                graph_default,
                default_is_graph,
                default_recompiled,
            ) = _capture_cudagraph(compiled, inputs, warm_inputs)
    n_kernels = inductor_metrics.generated_kernel_count

    # Measure the default compiled artifact before CD resets Dynamo's cache.
    compiled_nocudagraphs_us = None
    if COMPILED_NOCUDAGRAPHS:
        bench_default_nocudagraph = lambda: compiled(*inputs)
        compiled_nocudagraphs_times = []
        with gpu_bench_lock():
            for _ in range(N_ROUNDS):
                with torch.no_grad():
                    t = do_bench(
                        bench_default_nocudagraph,
                        warmup={args_dict["n_warmup"]},
                        rep={args_dict["n_rep"]},
                        return_mode="min",
                    ) * 1000
                compiled_nocudagraphs_times.append(t)
        compiled_nocudagraphs_us = min(compiled_nocudagraphs_times)

    # Opt-in: peak allocated memory of a direct compiled forward.
    peak_memory_bytes = None
    if {args_dict.get("peak_memory", False)}:
        with gpu_setup_lock():
            with torch.no_grad():
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                _pm_out = compiled(*inputs)
                torch.cuda.synchronize()
            peak_memory_bytes = torch.cuda.max_memory_allocated()
            del _pm_out

    # Compile coordinate descent
    do_cd = not {args_dict["no_cd"]}
    graph_cd = None
    cd_is_graph = False
    cd_numerics = None
    if do_cd:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        compiled_cd = execution.compile(
            fullgraph=CHECK_NUMERICS,
            options={{"coordinate_descent_tuning": True}},
        )
        _first_calls(compiled_cd, instance, first_calls)
        with gpu_setup_lock():
            if CHECK_NUMERICS:
                cd_numerics, _ = run_numerics_gate(
                    instance,
                    compiled_cd,
                    make_numerics_inputs,
                    label="coordinate-descent compiled",
                    variant="coordinate_descent",
                    seeds=1,
                )
            with torch.no_grad():
                graph_cd, cd_is_graph, _cd_recompiled = _capture_cudagraph(
                    compiled_cd, inputs, warm_inputs)

    bench_default = _make_bench_callable(graph_default, default_is_graph, inputs)
    bench_cd = _make_bench_callable(graph_cd, cd_is_graph, inputs) if do_cd else None

    with gpu_bench_lock():
        for _ in range(25):
            bench_default()
            if bench_cd:
                bench_cd()
        torch.cuda.synchronize()

        default_times = []
        cd_times = []
        for _ in range(N_ROUNDS):
            t = do_bench(
                bench_default,
                warmup={args_dict["n_warmup"]},
                rep={args_dict["n_rep"]},
                return_mode="min",
            ) * 1000
            default_times.append(t)
            if bench_cd:
                t = do_bench(
                    bench_cd,
                    warmup={args_dict["n_warmup"]},
                    rep={args_dict["n_rep"]},
                    return_mode="min",
                ) * 1000
                cd_times.append(t)

    compiled_us = min(default_times)
    cd_us = min(cd_times) if cd_times else None

    # Opt-in: torch.profiler trace (separate run).
    profile_trace = None
    if PROFILE:
        try:
            from torch.profiler import profile as _tprof, ProfilerActivity
            _prof_kw = dict(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            if PROFILE_DETAILS:
                _prof_kw.update(record_shapes=True, profile_memory=True,
                                with_stack=True, with_modules=True)
            with gpu_setup_lock():
                with torch.no_grad():
                    for _ in range(3):
                        compiled(*inputs)
                    torch.cuda.synchronize()
                    with _tprof(**_prof_kw) as _prof:
                        for _ in range(3 if PROFILE_DETAILS else 10):
                            compiled(*inputs)
                        torch.cuda.synchronize()
            _rel = os.path.relpath(repro_path, {args_dict.get("models_root", "repros/models")!r})
            if _rel.startswith(".."):
                _rel = os.path.relpath(os.path.abspath(repro_path), os.sep)
            profile_trace = os.path.join(PROFILE_DIR, TAG, os.path.splitext(_rel)[0] + ".json")
            os.makedirs(os.path.dirname(profile_trace) or ".", exist_ok=True)
            _prof.export_chrome_trace(profile_trace)
        except Exception as _pe:
            print(f"WARNING: --profile failed for {{repro_path}}: {{_pe}}", file=sys.stderr)
            profile_trace = None

    # Opt-in: CUDA memory snapshot (separate run).
    memory_snapshot = None
    if MEMORY_SNAPSHOT:
        try:
            _rel = os.path.relpath(repro_path, {args_dict.get("models_root", "repros/models")!r})
            if _rel.startswith(".."):
                _rel = os.path.relpath(os.path.abspath(repro_path), os.sep)
            memory_snapshot = os.path.join(MEMORY_SNAPSHOT_DIR, TAG, os.path.splitext(_rel)[0] + ".pickle")
            os.makedirs(os.path.dirname(memory_snapshot) or ".", exist_ok=True)
            with gpu_setup_lock():
                with torch.no_grad():
                    for _ in range(3):
                        compiled(*inputs)
                    torch.cuda.synchronize()
                    torch.cuda.memory._record_memory_history(max_entries=100000)
                    try:
                        for _ in range(3):
                            compiled(*inputs)
                        torch.cuda.synchronize()
                        torch.cuda.memory._dump_snapshot(memory_snapshot)
                    finally:
                        torch.cuda.memory._record_memory_history(enabled=None)
        except Exception as _me:
            print(f"WARNING: --memory-snapshot failed for {{repro_path}}: {{_me}}", file=sys.stderr)
            memory_snapshot = None

    result = {{
        "__graph__": result_metadata(_definition),
        "default": {{
            "compiled_us": compiled_us,
            "coord_descent_us": cd_us,
            "memcopy_sol_us": None,
            "input_bytes": input_bytes,
            "output_bytes": output_bytes,
            "naive_io_bytes": input_bytes + output_bytes,
            "n_kernels": n_kernels,
            "num_inputs": len(inputs),
            "mode": "dynamic" if execution.dynamic else "static",
            "binding": _definition.metadata.get("symbol_bindings"),
            "compile_bindings": (
                warm_bindings if execution.dynamic else None),
            "recompiled": (
                default_recompiled if execution.dynamic else None),
            "gap_default": None,
            "gap_cd": None,
        }}
    }}
    if numerics is not None:
        result["default"]["numerics"] = numerics
    if cd_numerics is not None:
        result["default"]["coord_descent_numerics"] = cd_numerics
    if COMPILED_NOCUDAGRAPHS:
        result["default"]["compiled_nocudagraphs_us"] = compiled_nocudagraphs_us
    if {args_dict.get("compile_time", False)}:
        result["default"]["compile_time_s"] = compile_time_s
    if {args_dict.get("peak_memory", False)}:
        result["default"]["peak_memory_bytes"] = peak_memory_bytes
    if PROFILE:
        result["default"]["profile_trace"] = profile_trace
    if MEMORY_SNAPSHOT:
        result["default"]["memory_snapshot"] = memory_snapshot
    return result

@preserve_compile_environment()
def bench_one(task_key):
    if SHAPE_SEP in task_key:
        repro_path, selected_shape = task_key.rsplit(SHAPE_SEP, 1)
    else:
        repro_path, selected_shape = task_key, None

    if WORKLOAD_KIND == "full_graph":
        if selected_shape is not None:
            raise ValueError("full-graph tasks cannot select canonical shapes")
        return bench_full_graph_one(repro_path)

    mod, instance, configs = _get_or_load_module(repro_path)

    all_shapes = {args_dict["all_shapes"]}
    shape_items = _shape_items_for_task(configs, selected_shape, all_shapes)

    all_results = {{}}
    if custom_kernel_meta(repro_path) is not None:
        # One launch of a kernel Inductor does not generate: no compile, no
        # coordinate descent, no memcopy SOL (see repro_harness).
        def bench(fn):
            return do_bench(fn, warmup={args_dict["n_warmup"]}, rep={args_dict["n_rep"]}, return_mode="min")

        for shape_name, shape_config in shape_items:
            label = shape_name if shape_config is not None else "default"
            all_results[label] = bench_custom_kernel_point(
                mod.Repro, shape_config or next(iter(configs.values())), bench=bench,
                rounds=N_ROUNDS, setup_lock=gpu_setup_lock, bench_lock=gpu_bench_lock)
        return all_results

    for shape_name, shape_config in shape_items:
        compile_policy = compile_policy_from_config(
            shape_config
            if shape_config is not None
            else next(iter(configs.values()), None)
        )
        def make_point_inputs(shape_config=shape_config):
            if shape_config is not None:
                return make_inputs_from_config(shape_config)
            make_inputs_fn = mod.make_inputs if hasattr(mod, "make_inputs") else mod._default_make_inputs
            return make_inputs_safely(make_inputs_fn)

        label = shape_name if shape_config is not None else "default"
        with gpu_setup_lock():
            inputs = make_point_inputs()

            with torch.no_grad():
                eager_out = instance(*inputs)
            torch.cuda.synchronize()
            accounting = analyze_bytes_effective(instance, inputs)
            total_bytes = accounting.total_bytes
            torch.cuda.synchronize()

        # --- Phase 1: Compile all configs and capture CUDAGraphs (no exclusive lock) ---
        copy_elems = max(total_bytes // 8, 256)

        # Compile default
        inductor_metrics.reset()
        torch._dynamo.reset()
        compiled = compile_repro(
            instance,
            compile_policy=compile_policy,
        )
        numerics = None
        with gpu_setup_lock():
            if CHECK_NUMERICS:
                numerics, _ = run_numerics_gate(
                    instance, compiled, make_point_inputs, label="default compiled",
                    variant="default", seeds=NUMERICS_SEEDS)
            with torch.no_grad():
                graph_default, default_is_graph, _ = _capture_cudagraph(compiled, inputs)
        n_kernels = inductor_metrics.generated_kernel_count

        # Measure the default compiled artifact before CD resets Dynamo's cache.
        compiled_nocudagraphs_us = None
        if COMPILED_NOCUDAGRAPHS:
            bench_default_nocudagraph = lambda: compiled(*inputs)
            compiled_nocudagraphs_times = []
            with gpu_bench_lock():
                for _ in range(N_ROUNDS):
                    with torch.no_grad():
                        t = do_bench(bench_default_nocudagraph, warmup={args_dict["n_warmup"]}, rep={args_dict["n_rep"]}, return_mode="min") * 1000
                    compiled_nocudagraphs_times.append(t)
            compiled_nocudagraphs_us = min(compiled_nocudagraphs_times)

        # Compile coordinate descent
        do_cd = not {args_dict["no_cd"]}
        graph_cd = None
        cd_is_graph = False
        cd_numerics = None
        if do_cd:
            torch._dynamo.reset()
            compiled_cd = compile_repro(
                instance,
                compile_policy=compile_policy,
                options={{"coordinate_descent_tuning": True}},
            )
            with gpu_setup_lock():
                if CHECK_NUMERICS:
                    cd_numerics, _ = run_numerics_gate(
                        instance, compiled_cd, make_point_inputs,
                        label="coordinate-descent compiled",
                        variant="coordinate_descent", seeds=NUMERICS_SEEDS)
                with torch.no_grad():
                    graph_cd, cd_is_graph, _ = _capture_cudagraph(
                        compiled_cd,
                        inputs,
                    )

        # Build callables for timing
        bench_default = _make_bench_callable(graph_default, default_is_graph, inputs)
        bench_cd = _make_bench_callable(graph_cd, cd_is_graph, inputs) if do_cd else None

        # --- Phase 2: Time ALL configs under a single exclusive lock hold ---
        with gpu_bench_lock():
            # Memcopy speed-of-light measurement
            src = torch.empty(copy_elems, dtype=torch.float32, device="cuda")
            dst = torch.empty_like(src)
            sol_us = do_bench(
                lambda: torch.add(src, 1, out=dst),
                warmup={args_dict["n_warmup"]},
                rep={args_dict["n_rep"]},
                return_mode="min",
            ) * 1000
            torch.cuda.synchronize()
            del src, dst

            # Warm up all graphs
            for _ in range(25):
                bench_default()
                if bench_cd:
                    bench_cd()
            torch.cuda.synchronize()

            # Interleaved timing rounds
            default_times = []
            cd_times = []
            for _ in range(N_ROUNDS):
                t = do_bench(bench_default, warmup={args_dict["n_warmup"]}, rep={args_dict["n_rep"]}, return_mode="min") * 1000
                default_times.append(t)
                if bench_cd:
                    t = do_bench(bench_cd, warmup={args_dict["n_warmup"]}, rep={args_dict["n_rep"]}, return_mode="min") * 1000
                    cd_times.append(t)

            compiled_us = min(default_times)
            cd_us = min(cd_times) if cd_times else None

        all_results[label] = {{
            "compile_policy": compile_policy,
            "compiled_us": compiled_us,
            "coord_descent_us": cd_us,
            "memcopy_sol_us": sol_us,
            "n_kernels": n_kernels,
            "gap_default": compiled_us / sol_us if sol_us > 0 else None,
            "gap_cd": cd_us / sol_us if (cd_us and sol_us > 0) else None,
            **sol_result_fields(
                accounting,
                proxy_bytes=copy_elems * 8,
                proxy_op="torch.add.float32_scalar_out",
                sol_us=sol_us,
            ),
        }}
        if COMPILED_NOCUDAGRAPHS:
            all_results[label]["compiled_nocudagraphs_us"] = compiled_nocudagraphs_us
        if numerics is not None:
            all_results[label]["numerics"] = numerics
        if cd_numerics is not None:
            all_results[label]["coord_descent_numerics"] = cd_numerics

    return all_results

# Main loop: read repro paths from stdin, write JSON results to stdout.
# Supports PREFETCH:<path> to pre-import the next module in background.
#
# PROTOCOL: each JSON result includes "_repro" key so the parent can verify
# the result belongs to the expected repro path. This prevents misattribution
# when stdout gets polluted by stray prints from module loading or torch internals.
#
for line in sys.stdin:
    line = line.strip()
    if not line or line == "EXIT":
        break
    if line.startswith("PREFETCH:"):
        # Start background thread to pre-import the next repro module.
        # This overlaps CPU-bound module loading with the GPU-bound timing
        # of the current repro (which follows immediately after).
        prefetch_path = line[len("PREFETCH:"):]
        t = threading.Thread(target=_prefetch_module, args=(prefetch_path,), daemon=True)
        t.start()
        continue
    try:
        results = bench_one(line)
        # Include the repro path in the result for parent-side validation
        results["_repro"] = line
        _result_file.write(json.dumps(results) + "\\n")
        _result_file.flush()
    except Exception as e:
        if "CUDA" in str(e) or "device-side assert" in str(e):
            _result_file.write(f"CUDA_ERROR: {{str(e)[:1000]}}\\n")
            _result_file.flush()
            sys.exit(1)  # die so parent respawns
        _category = (
            "numerics_failed" if isinstance(e, FullGraphNumericsError) else "runtime_error"
        )
        _hint = (
            "Inspect eager and compiled outputs before benchmarking this workload."
            if _category == "numerics_failed"
            else "Inspect worker stderr or rerun this workload directly."
        )
        _result_file.write(json.dumps({{
            "_repro": line,
            "__error__": {{
                "status": "failed",
                "category": _category,
                "exception_type": type(e).__name__,
                "error": str(e)[:1000],
                "reason": "worker failed while benchmarking workload",
                "hint": _hint,
                "failure_classification": getattr(e, "classification", None),
                "failed_variant": getattr(e, "failed_variant", None),
                "numerics": getattr(e, "numerics", None),
            }},
        }}) + "\\n")
        _result_file.flush()
'''


def _worker_script(repro_path: str, gpu_idx: str, args_dict: dict) -> str:
    """Generate a self-contained benchmark script for one repro."""
    extra_inductor_config = args_dict.get("extra_inductor_config", {}) or {}
    worker_init_source = _worker_init_source(args_dict)
    return f'''
import sys, json, os
os.environ["CUDA_VISIBLE_DEVICES"] = "{gpu_idx}"

# Preserve stdout for the JSON result, then redirect worker diagnostics before
# imports or --worker-init can write to the protocol pipe.
_result_fd = os.dup(1)
_result_file = os.fdopen(_result_fd, "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import torch, torch._dynamo
import torch._inductor.config as inductor_config
import torch._inductor.metrics as inductor_metrics
from triton.testing import do_bench
import importlib.util, math

# --inductor-config knobs (dotted names ok; names validated in the parent).
inductor_config.load_config({extra_inductor_config!r})
{worker_init_source}

spec = importlib.util.spec_from_file_location("repro", "{repro_path}")
mod = importlib.util.module_from_spec(spec)
mod.device = torch.device
mod.inf = math.inf
mod.nan = math.nan
spec.loader.exec_module(mod)

from repro_harness import compile_policy_from_config, compile_repro, load_shape_configs, make_inputs_from_config, make_inputs_safely
from byte_accounting import analyze_bytes_effective, sol_result_fields

instance = mod.Repro()

# Determine which shapes to run
all_shapes = {args_dict["all_shapes"]}
configs = load_shape_configs("{repro_path}")
if all_shapes and configs:
    shape_items = list(configs.items())
else:
    shape_items = [(None, None)]

N_ROUNDS = 5  # interleaved timing rounds for min-of-mins

def _capture_cudagraph(fn, inps):
    with torch.no_grad():
        for _ in range(3):
            fn(*inps)
        torch.cuda.synchronize()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn(*inps)
            torch.cuda.synchronize()
            return g, True
        except Exception:
            return fn, False

def _make_bench_callable(graph_or_fn, is_graph, inps):
    if is_graph:
        return lambda: graph_or_fn.replay()
    else:
        return lambda: graph_or_fn(*inps)

all_results = {{}}
for shape_name, shape_config in shape_items:
    compile_policy = compile_policy_from_config(
        shape_config
        if shape_config is not None
        else next(iter(configs.values()), None)
    )
    if shape_config is not None:
        inputs = make_inputs_from_config(shape_config)
        label = shape_name
    else:
        make_inputs_fn = mod.make_inputs if hasattr(mod, "make_inputs") else mod._default_make_inputs
        inputs = make_inputs_safely(make_inputs_fn)
        label = "default"

    with torch.no_grad():
        eager_out = instance(*inputs)

    accounting = analyze_bytes_effective(instance, inputs)
    total_bytes = accounting.total_bytes

    # --- Phase 1: Compile all configs and capture CUDAGraphs ---
    copy_elems = max(total_bytes // 8, 256)

    # Compile default
    inductor_metrics.reset()
    torch._dynamo.reset()
    compiled = compile_repro(
        instance,
        compile_policy=compile_policy,
    )
    with torch.no_grad():
        graph_default, default_is_graph = _capture_cudagraph(compiled, inputs)
    n_kernels = inductor_metrics.generated_kernel_count

    # Compile coordinate descent
    do_cd = not {args_dict["no_cd"]}
    graph_cd = None
    cd_is_graph = False
    if do_cd:
        torch._dynamo.reset()
        compiled_cd = compile_repro(
            instance,
            compile_policy=compile_policy,
            options={{"coordinate_descent_tuning": True}},
        )
        with torch.no_grad():
            graph_cd, cd_is_graph = _capture_cudagraph(
                compiled_cd,
                inputs,
            )

    # Build callables for timing
    bench_default = _make_bench_callable(graph_default, default_is_graph, inputs)
    bench_cd = _make_bench_callable(graph_cd, cd_is_graph, inputs) if do_cd else None

    # --- Phase 2: Time ALL configs together ---
    # Memcopy speed-of-light
    src = torch.empty(copy_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    sol_us = do_bench(
        lambda: dst.copy_(src),
        warmup={args_dict["n_warmup"]},
        rep={args_dict["n_rep"]},
        return_mode="min",
    ) * 1000
    del src, dst

    # Warm up all graphs
    for _ in range(25):
        bench_default()
        if bench_cd:
            bench_cd()
    torch.cuda.synchronize()

    # Interleaved timing rounds
    default_times = []
    cd_times = []
    for _ in range(N_ROUNDS):
        t = do_bench(bench_default, warmup=5, rep={args_dict["n_rep"]}, return_mode="min") * 1000
        default_times.append(t)
        if bench_cd:
            t = do_bench(bench_cd, warmup=5, rep={args_dict["n_rep"]}, return_mode="min") * 1000
            cd_times.append(t)

    compiled_us = min(default_times)
    cd_us = min(cd_times) if cd_times else None

    all_results[label] = {{
        "compile_policy": compile_policy,
        "compiled_us": compiled_us,
        "coord_descent_us": cd_us,
        "memcopy_sol_us": sol_us,
        "n_kernels": n_kernels,
        "gap_default": compiled_us / sol_us if sol_us > 0 else None,
        "gap_cd": cd_us / sol_us if (cd_us and sol_us > 0) else None,
        **sol_result_fields(
            accounting,
            proxy_bytes=copy_elems * 8,
            proxy_op="torch.copy_.float32",
            sol_us=sol_us,
        ),
    }}

_result_file.write(json.dumps(all_results) + "\\n")
_result_file.flush()
'''


def _run_compare(paths: list[Path], tag_a: str, tag_b: str):
    """Compare two tagged runs across all repros."""
    repros = find_repros(paths)
    if not repros:
        print("No repro.py files found.")
        return

    diffs = []
    for repro in repros:
        perf_path = repro.parent / "perf.json"
        if not perf_path.exists():
            continue
        perf = json.loads(perf_path.read_text())
        name = repro.parent.name

        for hardware, hw_data in perf.items():
            a_data = hw_data.get(tag_a, {})
            b_data = hw_data.get(tag_b, {})

            for shape in set(list(a_data.keys()) + list(b_data.keys())):
                a = a_data.get(shape, {})
                b = b_data.get(shape, {})

                a_gap = a.get("gap_cd") or a.get("gap_default")
                b_gap = b.get("gap_cd") or b.get("gap_default")
                a_us = a.get("coord_descent_us") or a.get("compiled_us")
                b_us = b.get("coord_descent_us") or b.get("compiled_us")

                if a_us and b_us:
                    a_context = {
                        "compile_policy": a.get("compile_policy", {}),
                        "benchmark_config": a.get("benchmark_config", {}),
                    }
                    b_context = {
                        "compile_policy": b.get("compile_policy", {}),
                        "benchmark_config": b.get("benchmark_config", {}),
                    }
                    if a_context != b_context:
                        raise ValueError(
                            "Cannot compare tagged results with different "
                            f"compile policy/config: {name}[{shape}]"
                        )
                    speedup = a_us / b_us
                    diffs.append({
                        "name": name,
                        "shape": shape,
                        "hardware": hardware,
                        "a_us": a_us,
                        "b_us": b_us,
                        "speedup": speedup,
                        "a_gap": a_gap,
                        "b_gap": b_gap,
                    })

    if not diffs:
        print(f"No comparable results found for tags '{tag_a}' and '{tag_b}'")
        return

    diffs.sort(key=lambda d: d["speedup"])

    print(f"Comparing '{tag_a}' vs '{tag_b}' ({len(diffs)} shapes)")
    print(f"{'='*70}")

    # Regressions (b slower than a)
    regressions = [d for d in diffs if d["speedup"] > 1.05]
    improvements = [d for d in diffs if d["speedup"] < 0.95]
    unchanged = [d for d in diffs if 0.95 <= d["speedup"] <= 1.05]

    if improvements:
        print(f"\nImprovements ({len(improvements)}):")
        for d in improvements[:15]:
            print(f"  {d['speedup']:.2f}x  {d['a_us']:7.1f} -> {d['b_us']:7.1f} us  "
                  f"gap {d['a_gap']:.2f}x -> {d['b_gap']:.2f}x  {d['name']}[{d['shape']}]")

    if regressions:
        print(f"\nRegressions ({len(regressions)}):")
        for d in reversed(regressions[-15:]):
            print(f"  {d['speedup']:.2f}x  {d['a_us']:7.1f} -> {d['b_us']:7.1f} us  "
                  f"gap {d['a_gap']:.2f}x -> {d['b_gap']:.2f}x  {d['name']}[{d['shape']}]")

    print(f"\nSummary: {len(improvements)} improved, {len(regressions)} regressed, "
          f"{len(unchanged)} unchanged")
    geomean = 1.0
    for d in diffs:
        geomean *= d["speedup"]
    geomean = geomean ** (1.0 / len(diffs))
    print(f"Geometric mean speedup ({tag_a} -> {tag_b}): {geomean:.3f}x")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
