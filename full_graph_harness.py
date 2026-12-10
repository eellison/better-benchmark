"""Helpers for executing saved full_graph_*.py artifacts.

The saved full graphs are print_readable-style Python modules.  They contain a
torch.nn.Module subclass with tensor metadata in forward annotations, but no
canonical make_inputs() helper.  This module reconstructs runnable inputs from
those annotations so the benchmark runner can time the whole graph directly.
Dynamic sidecars delegate to ``dynamic_shape_replay``—the same contract
planner used by partition repros—rather than maintaining a second replay path.
"""

from __future__ import annotations

import ast
import contextlib
import math
import operator
import re
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from jagged_inputs import JAGGED_KINDS, resolve_max_len, resolve_total
from jagged_inputs import make_jagged_tensor as make_synthetic_jagged_tensor


FULL_GRAPH_NUMERICS_SEED = 0
NUMERICS_METHOD = "torch._dynamo.utils.same"
# One graph-wide ``tol`` (dynamo's higher-tolerance tier): output dtype does not
# reveal internal low-precision casts, and the check targets flagrant errors.
NUMERICS_TOLERANCE = 1e-2
_MAX_NUMERICS_DETAILS = 8


class UserTritonKernelReplayError(RuntimeError):
    """A saved full graph calls user-defined Triton kernels it cannot resolve."""


def full_graph_calls_user_triton(definition: "FullGraphDefinition") -> bool:
    from replay_dependencies import full_graph_calls_user_triton as _calls

    return _calls(
        definition.graph_cls, (definition.metadata or {}).get("sidecar") or {}
    )


class FullGraphNumericsError(RuntimeError):
    """Raised when compiled outputs do not match eager outputs."""

    def __init__(
        self,
        message: str,
        *,
        classification: str | None = None,
        seed_record: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.classification = classification
        self.seed_record = seed_record
        self.numerics: dict[str, Any] | None = None
        self.failed_variant: str | None = None


def _float64_inputs(inputs: Any, dtype: Any = None) -> Any:
    """Float64 (or ``dtype``) copies of the narrower float tensors in ``inputs`` with the same layout.

    Each storage is upcast once and every view keeps its size, stride and
    storage offset, so views of one storage stay aliased and a padded or
    offset view stays one (the dynamic replay checks those relations)."""
    import torch
    from torch.utils._pytree import tree_map

    storages: dict[tuple, Any] = {}
    copies: dict[int, Any] = {}  # a tensor passed twice stays one tensor

    from numerics import narrower_float

    target = dtype or torch.float64

    def upcast(value: Any) -> Any:
        if not (isinstance(value, torch.Tensor) and narrower_float(value.dtype, target)):
            return value
        if id(value) in copies:
            return copies[id(value)]
        storage = value.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes(), value.dtype)
        if key not in storages:
            flat = torch.empty(0, dtype=value.dtype, device=value.device)
            flat.set_(storage, 0, (storage.nbytes() // value.element_size(),), (1,))
            storages[key] = flat.to(target)
        copies[id(value)] = storages[key].as_strided(value.size(), value.stride(), value.storage_offset())
        return copies[id(value)]

    return tree_map(upcast, inputs)



def _run_seeded(fn: Any, make_inputs: Any, seed: int, *, upcast: Any = False) -> Any:
    """Run ``fn`` on fresh inputs from ``make_inputs`` and return a copy of its outputs.

    ``upcast`` (True: float64, or a dtype) runs on copies of the float inputs in that precision.
    Inputs and the run are both seeded with ``seed``. Outputs are cloned so a
    later run cannot overwrite them through state they alias.
    """
    import torch
    from torch.utils._pytree import tree_map

    torch.manual_seed(seed)
    inputs = make_inputs()
    if upcast is not False:
        inputs = _float64_inputs(inputs, None if upcast is True else upcast)
    torch.manual_seed(seed)
    with torch.no_grad():
        out = fn(*inputs)
    return tree_map(
        lambda v: v.clone() if isinstance(v, torch.Tensor) else v, out
    )


def rng_dependent_output_leaves(
    fn: Any,
    make_inputs: Any,
    seed: int = FULL_GRAPH_NUMERICS_SEED,
    rng_state: set[int] | None = None,
) -> set[int] | None:
    """Return flattened output leaf indices that depend on an RNG op.

    Eager and compiled code use different RNG implementations even for the
    same seed, so these leaves cannot be compared. Dependence is tracked
    dynamically during one eager run because FX tracing constant-folds RNG
    ops whose arguments are not graph inputs. Returns ``None`` when the
    detection run fails. Leaves that are an attention op's RNG state (philox
    seed/offset, returned even with dropout off) are also added to
    ``rng_state``: they carry no values, so skipping them is justified.
    Allocations nothing wrote (``torch.empty``) are skipped too but not
    justified, since a write the dispatcher does not see looks the same.
    """
    import torch

    from numerics import scan_rng_dependence

    torch.manual_seed(seed)
    inputs = make_inputs()
    torch.manual_seed(seed)
    return scan_rng_dependence(fn, inputs, rng_state)


def _offload(value: Any) -> tuple[Any, list[Any]]:
    """``value`` with its tensors copied to host memory, and the devices to restore them to."""
    import torch
    from torch.utils._pytree import tree_flatten, tree_unflatten

    leaves, spec = tree_flatten(value)
    devices = [leaf.device if isinstance(leaf, torch.Tensor) else None for leaf in leaves]
    leaves = [leaf.cpu() if isinstance(leaf, torch.Tensor) else leaf for leaf in leaves]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return tree_unflatten(leaves, spec), devices



def _restore(value: Any, devices: list[Any]) -> Any:
    from torch.utils._pytree import tree_flatten, tree_unflatten

    leaves, spec = tree_flatten(value)
    return tree_unflatten([leaf if d is None else leaf.to(d) for leaf, d in zip(leaves, devices)], spec)


def _fp64_reference(
    fn: Any, make_inputs: Any, seed: int, dtype: Any = None, keep_float8: bool = False,
    islanded: set[str] | None = None,
) -> tuple[Any | None, str | None]:
    """Run a float64 (or ``dtype``) copy of ``fn`` on such copies of the narrower float inputs.

    Casts to narrower float dtypes inside ``fn`` also produce float64 (or
    ``dtype``); a float32 reference keeps the graph's float64 values.
    Returns ``(output, None)``, or ``(None, error)`` when the run fails
    (unsupported dtype, OOM, ...).
    """
    import copy

    import torch

    from numerics import float64_casts_mode, narrower_float

    try:
        dtype = dtype or torch.float64
        fn64 = copy.deepcopy(fn)
        if isinstance(fn64, torch.nn.Module):
            fn64 = fn64._apply(lambda t: t.to(dtype) if narrower_float(t.dtype, dtype) else t)

        def run(*inputs: Any) -> Any:
            # only the run: under the mode, make_inputs' randn(dtype=float32) would draw different float64 values
            with float64_casts_mode(dtype, keep_float8=keep_float8, islanded=islanded):
                return fn64(*inputs)

        return _run_seeded(run, make_inputs, seed, upcast=dtype), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"[:300]


def upcast_reference(
    fn: Any,
    make_inputs: Any,
    seed: int,
    target: Any,
    errors: list[str] | None = None,
    islanded: set[str] | None = None,
) -> Any | None:
    """The ``target``-precision reference of ``_fp64_reference`` (float inputs, parameters, casts and factory
    dtypes narrower than ``target`` upcast), with casts to float8 keeping their quantization. Returns ``None``
    when the run fails (unsupported dtype, OOM, ...), appending the error to ``errors``. Ops run in float32 for lack
    of a kernel at ``target`` are added to ``islanded``."""
    out, error = _fp64_reference(fn, make_inputs, seed, dtype=target, keep_float8=True, islanded=islanded)
    if error is not None and errors is not None:
        errors.append(error)
    return out


def _has_low_precision_leaf(value: Any) -> bool:
    import torch
    from torch.utils._pytree import tree_flatten

    return any(isinstance(v, torch.Tensor) and v.dtype in (torch.float16, torch.bfloat16)
               for v in tree_flatten(value)[0])


def _comparable(value: Any) -> Any:
    """``value`` as a real float tensor that supports isfinite/isinf: complex
    becomes its real view and float8 becomes float32."""
    import torch

    if value.is_complex():
        return torch.view_as_real(value.resolve_conj())
    if value.element_size() == 1:
        return value.float()
    return value


def _reference_covers_eager(
    reference: Any, baseline: Any, skip_leaves: set[int] | frozenset[int]
) -> bool:
    """True unless the fp64 run cannot anchor eager's float outputs.

    That is when a float output's shape differs (e.g. a bitcast view of an
    upcast input) or a value finite in eager is nonfinite in the fp64 run
    (e.g. fp64 NaN from cancellation that eager rounds away).
    """
    import torch
    from torch.utils._pytree import tree_flatten

    reference_leaves, reference_spec = tree_flatten(reference)
    baseline_leaves, baseline_spec = tree_flatten(baseline)
    if reference_spec != baseline_spec:
        return False
    for index, (ref, expected) in enumerate(zip(reference_leaves, baseline_leaves)):
        if index in skip_leaves or not (
            isinstance(expected, torch.Tensor)
            and (expected.is_floating_point() or expected.is_complex())
        ):
            continue
        if not isinstance(ref, torch.Tensor) or ref.shape != expected.shape:
            return False
        if (_comparable(expected).isfinite() & ~_comparable(ref).isfinite()).any():
            return False
    return True


def _float_leaf_mismatch(
    reference: Any | None, baseline: Any, candidate: Any
) -> tuple[str | None, dict[str, float]]:
    """Return ``(mismatch, errors)`` for one float leaf; ``mismatch`` is None on pass."""
    import torch
    from torch._dynamo.utils import rmse, same

    baseline, candidate = _comparable(baseline), _comparable(candidate)
    if reference is not None:
        reference = _comparable(reference)
        if (baseline.isfinite() & ~reference.isfinite()).any():
            return "fp64 reference is nonfinite where eager is finite", {}
        # Where eager overflows but fp64 is finite, eager is the inaccurate one
        # (e.g. fp16 intermediates that compiled code keeps in fp32).
        keep = baseline.isfinite() | ~reference.isfinite()
        if not keep.all():
            baseline, candidate, reference = (
                baseline[keep], candidate[keep], reference[keep]
            )

    if not (
        torch.equal(candidate.isnan(), baseline.isnan())
        and torch.equal(candidate.isinf(), baseline.isinf())
        and torch.equal(candidate[candidate.isinf()], baseline[baseline.isinf()])
    ):
        return "nonfinite values differ from eager", {}
    # Nonfinite positions already match eager exactly; ``same`` fails any leaf
    # whose RMSE is NaN, so it only sees the finite positions.
    finite = baseline.isfinite()
    if not finite.any():
        return None, {}
    if not finite.all():
        baseline = baseline[finite]
        candidate = candidate[finite]
        if reference is not None:
            reference = reference[finite]
    if reference is None:
        if same(baseline, candidate, tol=NUMERICS_TOLERANCE):
            return None, {}
        diff = (candidate.double() - baseline.double()).abs().max().item()
        return (
            f"max_abs_diff_vs_eager={diff:.3e} (tol={NUMERICS_TOLERANCE:g})",
            {"max_abs_diff_vs_eager": diff},
        )
    reference = reference.double()
    if same(baseline, candidate, fp64_ref=reference, tol=NUMERICS_TOLERANCE):
        return None, {}
    err_compiled = rmse(reference, candidate.double()).item()
    err_eager = rmse(reference, baseline.double()).item()
    return (
        f"rmse_vs_fp64={err_compiled:.3e} "
        f"(eager_rmse_vs_fp64={err_eager:.3e}, tol={NUMERICS_TOLERANCE:g})",
        {"err_compiled": err_compiled, "err_eager": err_eager},
    )


# A reference leaf that does not anchor its output (a float32 reference for a float32/float64 output is eager's
# own precision): that leaf is judged against eager alone.
_UNANCHORED = object()


# A failing leaf judged against eager alone is only "unjudged" (a reference could have rescued it) when it misses
# eager by at most this much: relative RMS difference, and every element's difference relative to |eager| + eager's
# RMS, below min(_UNJUDGED_MAX_RELATIVE, _UNJUDGED_MAX_TOLERANCES * rtol of its dtype). Being right with a bigger
# miss would need eager to be about as wrong.
_UNJUDGED_MAX_RELATIVE = 0.1
_UNJUDGED_MAX_TOLERANCES = 32


def _unjudged_tolerance(dtype: Any) -> tuple[float, float]:
    """``(rtol, atol)`` of a few ulps of a float ``dtype`` (``torch.testing``'s for bf16/fp16)."""
    import torch

    real = torch.empty(0, dtype=dtype).real.dtype if dtype.is_complex else dtype
    if real == torch.bfloat16:
        return 1.6e-2, 1e-5
    if real == torch.float16:
        return 1e-3, 1e-5
    if real.itemsize == 1:
        finfo = torch.finfo(real)
        return 2 * finfo.eps, finfo.smallest_normal * finfo.eps
    return 1e-4, 1e-4


def _close_to_eager(expected: Any, got: Any) -> bool:
    """Whether ``got`` misses ``expected`` (finite where it is) by little enough that a reference could judge it."""
    import torch

    if expected.dtype == torch.float64:
        return False  # its reference would be eager itself
    e, c = _comparable(expected).double(), _comparable(got).double()
    finite = e.isfinite()
    if not torch.equal(finite, c.isfinite()):
        return False
    e, diff = e[finite], (c - e)[finite].abs()
    rms = float(e.square().mean().sqrt()) if e.numel() else 0.0
    if not rms:
        return False
    rtol, atol = _unjudged_tolerance(expected.dtype)
    relative = max(float(diff.norm() / e.norm()), float((diff / (e.abs() + rms + atol)).max()))
    return relative <= min(_UNJUDGED_MAX_RELATIVE, _UNJUDGED_MAX_TOLERANCES * rtol)


def _full_graph_leaf_check(
    skip_leaves: set[int] | frozenset[int], reference_given: bool
):
    """Per-leaf rule for :func:`numerics.anchored_gate` (candidate = compiled)."""
    import torch

    def fail(detail: str, errors: dict[str, float] | None = None, ratio=math.inf):
        return {**(errors or {}), "pass": False, "detail": detail}, ratio

    def check(index: int, got: Any, expected: Any, ref: Any):
        has_reference = reference_given and ref is not _UNANCHORED
        ref = ref if has_reference else None
        if isinstance(expected, torch.Tensor) != isinstance(got, torch.Tensor):
            return fail("tensor/non-tensor mismatch")
        if not isinstance(expected, torch.Tensor):
            both_nan = (
                isinstance(expected, float)
                and isinstance(got, float)
                and math.isnan(expected)
                and math.isnan(got)
            )
            if expected != got and not both_nan:
                return fail(f"{got!r} != {expected!r}")
            return {"pass": True}, None
        if expected.shape != got.shape:
            return fail(f"shape {list(got.shape)} != {list(expected.shape)}")
        if expected.dtype != got.dtype:
            return fail(f"dtype {got.dtype} != {expected.dtype}")
        if index in skip_leaves:
            return {"skip": "stochastic"}, None
        if not (expected.is_floating_point() or expected.is_complex()):
            if torch.equal(expected, got):
                return {"pass": True}, None
            if (
                has_reference
                and isinstance(ref, torch.Tensor)
                and ref.shape == expected.shape
                and ref.dtype == expected.dtype
            ):
                # Masks and ids computed from float values (relu masks, comparisons, floor) flip at a threshold.
                # Judge flipped entries against the reference like `same` judges float error,
                # flips(compiled) <= 2 * flips(eager), while compiled mostly agrees with it (an RNG mask does
                # not). Integer math has eager equal to the reference, so it stays exact.
                flips, eager_flips = int((got != ref).sum()), int((expected != ref).sum())
                fields = {"flips_vs_reference": flips, "eager_flips_vs_reference": eager_flips}
                # A flipped id is off by about what eager is off by (floor at an integer boundary), not garbage.
                near = expected.dtype == torch.bool or bool(
                    ((got.long() - ref.long()).abs() <= max(1, int((expected.long() - ref.long()).abs().max()))).all()
                )
                if near and flips <= 2 * eager_flips and flips * 100 <= expected.numel():
                    return {"pass": True, **fields}, None
                return fail(
                    f"{expected.dtype} values differ: {flips} entries differ from the reference (eager {eager_flips})",
                    fields,
                )
            if has_reference:
                return fail(f"{expected.dtype} values differ")
            # Without a reference, only what could be a threshold flip waits for one: a few bool flips, or ints
            # off by one (floor at an integer boundary).
            flip_like = expected.dtype == torch.bool or bool(((got.long() - expected.long()).abs() <= 1).all())
            unjudged = flip_like and int((got != expected).sum()) * 100 <= expected.numel()
            return fail(f"{expected.dtype} values differ", {"unjudged": unjudged})
        if has_reference and (
            not isinstance(ref, torch.Tensor) or ref.shape != expected.shape
        ):
            return fail("fp64 reference shape differs from eager")
        mismatch, errors = _float_leaf_mismatch(ref, expected, got)
        if mismatch is None:
            return {"pass": True}, None
        if not has_reference:
            try:
                unjudged = "max_abs_diff_vs_eager" in errors and _close_to_eager(expected, got)
            except torch.OutOfMemoryError:
                unjudged = False
            errors = {**errors, "unjudged": unjudged}
        if "err_compiled" in errors:
            ratio = errors["err_compiled"] / max(errors["err_eager"], 1e-30)
        else:
            ratio = errors.get("max_abs_diff_vs_eager", math.inf) / NUMERICS_TOLERANCE
        return fail(
            f"{mismatch} shape={list(expected.shape)} dtype={expected.dtype}",
            errors,
            ratio,
        )

    return check


def compare_output_records(
    reference: Any | None,
    baseline: Any,
    candidate: Any,
    *,
    skip_leaves: set[int] | frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Per-leaf records for :func:`compare_outputs`, in the oracle gate's format.

    Returns :func:`numerics.anchored_gate`'s dict (``pass``, ``per_output``,
    ``worst_output_idx``, ``ref_precision``: ``"f64"`` or ``"eager"``). Failing
    records carry a ``detail`` message, plus ``err_compiled``/``err_eager``
    (RMSE vs fp64) or ``max_abs_diff_vs_eager``. A structure mismatch has no
    per-leaf records and a top-level ``detail``.
    """
    from torch.utils._pytree import tree_flatten

    from numerics import anchored_gate

    ref_precision = "eager" if reference is None else "f64"

    def structure_failure(detail: str) -> dict[str, Any]:
        return {
            "pass": False,
            "per_output": [],
            "worst_output_idx": None,
            "ref_precision": ref_precision,
            "detail": detail,
        }

    baseline_leaves, baseline_spec = tree_flatten(baseline)
    candidate_leaves, candidate_spec = tree_flatten(candidate)
    if candidate_spec != baseline_spec:
        return structure_failure(f"output structure differs: {str(candidate_spec)[:500]}")
    if reference is None:
        reference_leaves = [None] * len(baseline_leaves)
    else:
        reference_leaves, reference_spec = tree_flatten(reference)
        if reference_spec != baseline_spec:
            return structure_failure("fp64 reference output structure differs from eager")
    return anchored_gate(
        candidate_leaves,
        baseline_leaves,
        reference_leaves,
        frozenset(),
        leaf_check=_full_graph_leaf_check(skip_leaves, reference is not None),
        ref_precision=ref_precision,
    )


def _details(records: dict[str, Any]) -> list[str]:
    details = [records["detail"]] if "detail" in records else []
    details += [
        f"leaf {entry['idx']}: {entry['detail']}"
        for entry in records["per_output"]
        if entry.get("pass") is False
    ]
    if len(details) > _MAX_NUMERICS_DETAILS:
        extra = len(details) - _MAX_NUMERICS_DETAILS
        details = details[:_MAX_NUMERICS_DETAILS] + [f"... {extra} more"]
    return details


def _failing_records(records: dict[str, Any]) -> list[dict[str, Any]]:
    failing = [e for e in records["per_output"] if e.get("pass") is False]
    return failing[:_MAX_NUMERICS_DETAILS]


def compare_outputs(
    reference: Any | None,
    baseline: Any,
    candidate: Any,
    *,
    skip_leaves: set[int] | frozenset[int] = frozenset(),
) -> tuple[bool, list[str]]:
    """Compare nested outputs the way ``torch._dynamo.utils.same`` does.

    ``reference`` is a float64 eager run, ``baseline`` the native-precision
    eager run and ``candidate`` the compiled run. Float leaves pass
    ``same(baseline, candidate, fp64_ref=reference, tol=NUMERICS_TOLERANCE)``
    or, with ``reference=None``, ``same(baseline, candidate,
    tol=NUMERICS_TOLERANCE)``. A nonfinite fp64 value where eager is finite is
    a mismatch, nonfinite values must match eager exactly, and ``same`` only
    sees positions finite in eager. Non-float leaves must equal eager exactly.
    Structure, shape and dtype must match eager. Leaf indices in
    ``skip_leaves`` are only checked for shape and dtype.

    Returns ``(matches, details)`` where ``details`` is bounded to a few
    messages so failure records stay small for large graphs.
    """
    records = compare_output_records(
        reference, baseline, candidate, skip_leaves=skip_leaves
    )
    return records["pass"], _details(records)


def validate_full_graph_numerics(
    eager_fn: Any,
    compiled_fn: Any,
    make_inputs: Any,
    *,
    label: str = "compiled",
    seed: int = FULL_GRAPH_NUMERICS_SEED,
    skip_output_leaves: set[int] | frozenset[int] = frozenset(),
) -> tuple[Any, str, str | None, list[int]]:
    """Compare the outputs of one seeded eager/compiled sample.

    Every run (eager, float64 reference, compiled, eager rerun) gets fresh
    inputs from ``make_inputs`` under ``seed``. Outputs are compared against
    the float64 eager run; when no usable float64 reference exists (the
    float64 run fails, or is nonfinite where eager is finite) the comparison
    falls back to eager alone. On mismatch, eager is rerun: output leaves that
    eager itself does not reproduce (atomics, uninitialized memory in custom-op
    stand-ins, values at the edge of overflow) cannot be judged and are
    skipped, and the check fails only if an eager-stable leaf mismatches.
    ``skip_output_leaves`` indexes the flattened outputs, e.g. from RNG
    detection.

    Returns ``(eager_output, reference, fp64_error, unstable_leaves)`` where
    ``reference`` is ``"fp64"``, ``"fp32"`` or ``"eager"``, ``fp64_error``
    says why there is no usable float64 reference (``None`` when there is
    one) and ``unstable_leaves`` lists the skipped eager-unstable leaves.
    A failure's seed record also lists why reference runs failed
    (``reference_errors``). A failure whose failing leaves all missed eager
    by an amount a reference could judge (finite and close to eager overall
    and per element, see ``_UNJUDGED_MAX_RELATIVE``; integer leaves that
    look like threshold flips) while the reference runs failed is classified
    ``reference_unavailable``.
    """
    import torch
    from torch.utils._pytree import tree_flatten, tree_unflatten

    eager = _run_seeded(eager_fn, make_inputs, seed)
    skip = frozenset(skip_output_leaves)
    # Park eager's outputs in host memory while the float64 run, which needs about twice eager's memory, runs.
    eager, eager_devices = _offload(eager)
    reference, fp64_error = _fp64_reference(eager_fn, make_inputs, seed)
    reference_kind = "fp64"
    reference_errors = [f"torch.float64: {fp64_error}"] if fp64_error else []
    if reference is None and _has_low_precision_leaf(eager):
        # a float32 reference still anchors bf16/fp16 outputs, e.g. when the float64 run does not fit in memory
        reference, fp32_error = _fp64_reference(eager_fn, make_inputs, seed, torch.float32)
        reference_kind = "fp32"
        if fp32_error:
            reference_errors.append(f"torch.float32: {fp32_error}")
    eager = _restore(eager, eager_devices)
    if reference is not None and not _reference_covers_eager(reference, eager, skip):
        reference = None
        fp64_error = fp64_error or (
            f"{reference_kind} output does not cover eager's (shape, or nonfinite where eager is finite)"
        )
    if reference is None:
        reference_kind = "eager"
    elif reference_kind == "fp32":
        # it anchors the low-precision (16- and 8-bit) outputs it is there for; float32/float64 outputs are judged
        # against eager alone
        leaves, spec = tree_flatten(reference)
        reference = tree_unflatten([
            _UNANCHORED if isinstance(e, torch.Tensor) and (e.is_floating_point() or e.is_complex())
            and e.element_size() // (2 if e.is_complex() else 1) >= 4 else r
            for r, e in zip(leaves, tree_flatten(eager)[0])
        ], spec)
    compiled = _run_seeded(compiled_fn, make_inputs, seed)
    records = compare_output_records(reference, eager, compiled, skip_leaves=skip)
    unstable: list[int] = []
    if not records["pass"]:
        eager_repeat = _run_seeded(eager_fn, make_inputs, seed)
        repeat = compare_output_records(
            reference, eager, eager_repeat, skip_leaves=skip
        )
        eager_stable = repeat["pass"]
        eager_leaves = tree_flatten(eager)[0]
        unstable = sorted(
            e["idx"]
            for e in repeat["per_output"]
            if e.get("pass") is False and isinstance(eager_leaves[e["idx"]], torch.Tensor)
        )
        if unstable:
            records = compare_output_records(
                reference, eager, compiled, skip_leaves=skip | frozenset(unstable)
            )
    if not records["pass"]:
        failing = [e for e in records["per_output"] if e.get("pass") is False]
        # With unstable leaves skipped, the leaves still failing are eager-stable. When none of them could be
        # judged against a reference (its runs failed, e.g. out of memory), eager alone decides nothing.
        failing_stable = eager_stable or bool(unstable)
        if failing and reference_errors and all(e.get("unjudged") for e in failing):
            classification = "reference_unavailable"
        elif failing_stable:
            classification = "stable_eager_vs_compiled_mismatch"
        else:
            classification = "eager_self_instability"
        details = _details(records)
        unavailable = f", fp64 reference unavailable: {fp64_error}" if fp64_error else ""
        raise FullGraphNumericsError(
            f"{label} output mismatch (seed={seed}, dynamo same vs "
            f"{reference_kind}{unavailable}, {classification}): {'; '.join(details)}",
            classification=classification,
            seed_record={
                "seed": seed,
                "pass": False,
                "reference": reference_kind,
                "fp64_reference_error": fp64_error,
                "reference_errors": reference_errors,
                "failure_classification": classification,
                # whether eager reproduces the leaves that still fail
                "eager_self_check": {"pass": failing_stable},
                "diagnostics": details,
                "worst_output_idx": records["worst_output_idx"],
                "per_output": _failing_records(records),
                "eager_unstable_leaves": unstable,
            },
        )
    return eager, reference_kind, fp64_error, unstable


def run_numerics_gate(
    eager_fn: Any,
    compiled_fn: Any,
    make_inputs: Any,
    *,
    label: str,
    variant: str,
    seeds: int,
    non_semantic_output_leaves: set[int] | frozenset[int] = frozenset(),
) -> tuple[dict[str, Any], Any]:
    """Validate ``compiled_fn`` against eager (``torch._dynamo.utils.same``) for seeds ``0..seeds-1``.

    Graphs that launch rewritten user-Triton kernels are judged by :func:`_ut_run_numerics_gate` instead (fp32
    reference, pass / pass_precision / fail labels).

    ``make_inputs`` is called, after seeding the global RNG, for every run.
    Every seed runs even after a failure so the summary always holds one
    record per seed. Returns ``(summary, first_eager_output)``; on failure
    raises the first ``FullGraphNumericsError`` with ``numerics`` and
    ``failed_variant`` attached.

    Seeds without a usable float64 reference are compared against eager
    alone; ``reference`` in the summary records which anchor was used and
    ``fp64_reference_error`` why the float64 run was not usable.
    Status is ``numerics_unavailable`` rather than ``pass`` when RNG-dependent
    output leaves are not listed in ``non_semantic_output_leaves`` (an
    explicit output contract), RNG detection failed, or output leaves were
    skipped because eager does not reproduce them.

    Status is ``reference_unavailable`` rather than ``fail`` when every
    failing seed is ``reference_unavailable``: outputs differ from eager by
    an amount only a reference could judge, and the reference runs failed
    (out of memory, an op without a kernel at that precision), so whether
    compiled is wrong is unknown. Nothing is raised then, so the graph is
    still timed. Otherwise the raised error is the first seed's that is not
    ``reference_unavailable``.
    """
    from user_triton import launches_user_triton

    if launches_user_triton(eager_fn):
        # Janani's rule for user-Triton graphs: fp32 reference, pass/pass_precision/fail labels (see _ut_run_numerics_gate).
        return _ut_run_numerics_gate(
            eager_fn, compiled_fn, make_inputs, label=label, variant=variant, seeds=seeds,
            non_semantic_output_leaves=non_semantic_output_leaves,
        )
    records: list[dict[str, Any]] = []
    first_error: FullGraphNumericsError | None = None
    first_eager_out = None
    rng_state: set[int] = set()
    rng_leaves = rng_dependent_output_leaves(eager_fn, make_inputs, rng_state=rng_state)
    non_semantic_output_leaves = frozenset(non_semantic_output_leaves) | rng_state
    reference_kinds: set[str] = set()
    unstable_leaves: set[int] = set()
    for seed in range(seeds):
        try:
            eager_out, reference_kind, fp64_error, unstable = validate_full_graph_numerics(
                eager_fn,
                compiled_fn,
                make_inputs,
                label=label,
                seed=seed,
                skip_output_leaves=rng_leaves or frozenset(),
            )
        except FullGraphNumericsError as exc:
            records.append(exc.seed_record)
            reference_kinds.add(exc.seed_record["reference"])
            unstable_leaves.update(exc.seed_record.get("eager_unstable_leaves") or ())
            # A failing gate raises a real mismatch, not a seed that could not be judged.
            if first_error is None or first_error.classification == "reference_unavailable":
                first_error = exc
            continue
        reference_kinds.add(reference_kind)
        unstable_leaves.update(unstable)
        if first_eager_out is None:
            first_eager_out = eager_out
        del eager_out
        records.append(
            {
                "seed": seed,
                "pass": True,
                "reference": reference_kind,
                "fp64_reference_error": fp64_error,
                "failure_classification": None,
                "eager_self_check": {"pass": False} if unstable else None,
                "diagnostics": [],
                "worst_output_idx": None,
                "per_output": [],
                "eager_unstable_leaves": unstable,
            }
        )
    skipped = sorted(rng_leaves or ())
    unjustified = [leaf for leaf in skipped if leaf not in non_semantic_output_leaves]
    unjudged = first_error is not None and first_error.classification == "reference_unavailable"
    if unjudged:
        status = "reference_unavailable"
        # Not raised: drop it first, since its traceback holds the seeds' outputs (and this frame) in a cycle.
        first_error = None
        if first_eager_out is None:
            first_eager_out = _run_seeded(eager_fn, make_inputs, 0)
    elif first_error:
        status = "fail"
    elif unjustified or rng_leaves is None or unstable_leaves:
        status = "numerics_unavailable"
    else:
        status = "pass"
    summary = {
        "status": status,
        "seeds": records,
        "method": NUMERICS_METHOD,
        "tolerance": NUMERICS_TOLERANCE,
        "reference": (
            next(iter(reference_kinds)) if len(reference_kinds) == 1 else "mixed"
        ),
        "fp64_reference_available": reference_kinds == {"fp64"},
        # Why a seed fell back to the eager comparison, if one did.
        "fp64_reference_error": next(
            (r["fp64_reference_error"] for r in records if r.get("fp64_reference_error")), None),
        "rng_detection_ok": rng_leaves is not None,
        "skipped_rng_output_leaves": skipped,
        "unjustified_skipped_output_leaves": unjustified,
        "eager_unstable_output_leaves": sorted(unstable_leaves),
    }
    if first_error is not None:
        first_error.numerics = summary
        first_error.failed_variant = variant
        raise first_error
    return summary, first_eager_out



# ---------------------------------------------------------------------------
# User-Triton graphs: the repro checker's rule (Janani, 11/03-11/10): an fp32
# reference (upcast_reference) with pass / pass_precision / fail labels, the same
# tolerance as check_eager_numerics; eager only when a kernel cannot run in fp32.
# run_numerics_gate dispatches here for graphs that launch rewritten user kernels;
# every other graph keeps upstream's gate.
# ---------------------------------------------------------------------------
def _ut_reference_lookup(reference: Any, baseline_spec: Any):
    """``lookup(index, dtype)``: the reference leaf for output ``index`` of
    ``dtype``, from ``reference`` (a tree, or a callable taking the reference
    dtype, called at most once per dtype), or ``None``."""
    import torch
    from torch.utils._pytree import tree_flatten

    from numerics import reference_dtype

    cache: dict[Any, list[Any] | None] = {}

    def leaves(target: Any) -> list[Any] | None:
        if target not in cache:
            tree = reference(target) if callable(reference) else reference
            flat, spec = tree_flatten(tree) if tree is not None else (None, None)
            cache[target] = flat if spec == baseline_spec else None
        return cache[target]

    def lookup(index: int, dtype: Any) -> Any | None:
        if reference is None:
            return None
        target = reference_dtype(dtype)
        flat = leaves(target)
        if flat is None and target == torch.float64 and callable(reference):
            # No float64 run (e.g. user Triton kernels have no float64 MMA):
            # the float32 run still removes the graph's low-precision casts.
            flat = leaves(torch.float32)
        ref = flat[index] if flat is not None else None
        return ref if isinstance(ref, torch.Tensor) else None

    return lookup


def _ut_leaf_check(skip_leaves: set[int] | frozenset[int], lookup: Any):
    """Per-leaf rule for :func:`numerics.anchored_gate` (candidate = compiled)."""
    import torch

    from numerics import judge_float_leaf

    def fail(detail: str, fields: dict[str, Any] | None = None, ratio=math.inf):
        return {**(fields or {}), "pass": False, "detail": detail}, ratio

    def check(index: int, got: Any, expected: Any, _ref: Any):
        if isinstance(expected, torch.Tensor) != isinstance(got, torch.Tensor):
            return fail("tensor/non-tensor mismatch")
        if not isinstance(expected, torch.Tensor):
            both_nan = (
                isinstance(expected, float)
                and isinstance(got, float)
                and math.isnan(expected)
                and math.isnan(got)
            )
            if expected != got and not both_nan:
                return fail(f"{got!r} != {expected!r}")
            return {"pass": True}, None
        if expected.shape != got.shape:
            return fail(f"shape {list(got.shape)} != {list(expected.shape)}")
        if expected.dtype != got.dtype:
            return fail(f"dtype {got.dtype} != {expected.dtype}")
        if index in skip_leaves:
            return {"skip": "stochastic"}, None
        if not (expected.is_floating_point() or expected.is_complex()):
            if not torch.equal(expected, got):
                return fail(f"{expected.dtype} values differ")
            return {"pass": True}, None
        def reference() -> Any | None:
            ref = lookup(index, expected.dtype)
            # A same-precision fallback run identical to eager (nothing was
            # upcast) carries no information: judge against eager alone.
            if ref is not None and ref.dtype == expected.dtype and torch.equal(ref, expected):
                return None
            return ref

        record = judge_float_leaf(expected, got, reference)
        if record["label"] != "fail":
            return {**record, "pass": True}, None
        return fail(
            f"{record.get('detail', 'outside tolerance')} vs {record['reference']} "
            f"(max_ratio={record['max_ratio']:.3g}) shape={list(expected.shape)} "
            f"dtype={expected.dtype}",
            record,
            record["max_ratio"],
        )

    return check


def _ut_reference_kind(per_output: list[dict[str, Any]]) -> str:
    """``"eager"`` when an output that missed eager had no reference to judge
    it against, ``"none"`` when no output needed one, else the reference runs
    used (``"fp32"``, ``"fp64"`` or ``"fp32+fp64"``)."""
    if any(e.get("needs_reference") for e in per_output):
        return "eager"
    kinds = sorted({e["reference"] for e in per_output if e.get("reference") not in (None, "eager")})
    return "+".join(kinds) or "none"


def _ut_output_records(
    reference: Any | None,
    baseline: Any,
    candidate: Any,
    *,
    skip_leaves: set[int] | frozenset[int] = frozenset(),
) -> dict[str, Any]:
    """Per-leaf records for :func:`_ut_compare_outputs`, in the oracle gate's format.

    Returns :func:`numerics.anchored_gate`'s dict (``pass``, ``per_output``,
    ``worst_output_idx``, ``ref_precision``) plus ``reference``
    (:func:`_ut_reference_kind`). Float records carry
    :func:`numerics.judge_float_leaf`'s fields (``label``, ``reference``,
    ``max_ratio``, RMSEs); failing records also a ``detail`` message. A
    structure mismatch has no per-leaf records and a top-level ``detail``.
    """
    from torch.utils._pytree import tree_flatten

    from numerics import anchored_gate

    baseline_leaves, baseline_spec = tree_flatten(baseline)
    candidate_leaves, candidate_spec = tree_flatten(candidate)
    if candidate_spec != baseline_spec:
        return {
            "pass": False,
            "per_output": [],
            "worst_output_idx": None,
            "ref_precision": "none",
            "reference": "none",
            "detail": f"output structure differs: {str(candidate_spec)[:500]}",
        }
    records = anchored_gate(
        candidate_leaves,
        baseline_leaves,
        [None] * len(baseline_leaves),
        frozenset(),
        leaf_check=_ut_leaf_check(
            skip_leaves, _ut_reference_lookup(reference, baseline_spec)
        ),
        ref_precision="eager",
    )
    records["reference"] = records["ref_precision"] = _ut_reference_kind(
        records["per_output"]
    )
    return records






def _ut_compare_outputs(
    reference: Any | None,
    baseline: Any,
    candidate: Any,
    *,
    skip_leaves: set[int] | frozenset[int] = frozenset(),
) -> tuple[bool, list[str]]:
    """Compare nested outputs with the repro checker's rule.

    ``baseline`` is the eager run and ``candidate`` the compiled run. Float
    leaves pass unless :func:`numerics.judge_float_leaf` labels them
    ``fail`` (``pass_precision`` passes). ``reference`` is the upcast eager
    run: a tree, ``None`` (eager only), or a callable taking the reference
    dtype (``numerics.reference_dtype``) and returning that run or ``None``.
    Non-float leaves must equal eager exactly. Structure, shape and dtype must
    match eager. Leaf indices in ``skip_leaves`` are only checked for shape
    and dtype.

    Returns ``(matches, details)`` where ``details`` is bounded to a few
    messages so failure records stay small for large graphs.
    """
    records = _ut_output_records(
        reference, baseline, candidate, skip_leaves=skip_leaves
    )
    return records["pass"], _details(records)


def _ut_validate_numerics(
    eager_fn: Any,
    compiled_fn: Any,
    make_inputs: Any,
    *,
    label: str = "compiled",
    seed: int = FULL_GRAPH_NUMERICS_SEED,
    skip_output_leaves: set[int] | frozenset[int] = frozenset(),
    info: dict[str, Any] | None = None,
) -> tuple[Any, str]:
    """Compare the outputs of one seeded eager/compiled sample.

    Every run (eager, compiled, upcast references, eager rerun) gets fresh
    inputs from ``make_inputs`` under ``seed``. Outputs are judged with
    :func:`_ut_compare_outputs`; the float32 / float64 reference runs happen only
    when an output misses eager. On mismatch, eager is rerun to distinguish
    eager nondeterminism from a stable compiled mismatch. ``skip_output_leaves``
    indexes the flattened outputs, e.g. from RNG detection.

    Returns ``(eager_output, reference)`` where ``reference`` is
    :func:`_ut_reference_kind`'s. ``info`` gets ``label``, the worst
    float-output label of a passing sample (``pass`` or ``pass_precision``),
    and ``ref_num_stages`` = 1 when a replayed user-Triton kernel ran the
    upcast reference with one pipeline stage (its captured configs did not
    fit in shared memory at the reference precision).
    """
    import functools

    eager = _run_seeded(eager_fn, make_inputs, seed)
    skip = frozenset(skip_output_leaves)

    from user_triton import SINGLE_STAGE_RETRIES

    @functools.cache
    def reference(target: Any) -> Any | None:
        retries = len(SINGLE_STAGE_RETRIES)
        islanded: set[str] = set()
        ref = upcast_reference(eager_fn, make_inputs, seed, target, islanded=islanded)
        if info is not None and len(SINGLE_STAGE_RETRIES) > retries:
            info["ref_num_stages"] = 1
        if info is not None and islanded:
            info.setdefault("reference_float32_islands", set()).update(islanded)
        return ref

    compiled = _run_seeded(compiled_fn, make_inputs, seed)
    records = _ut_output_records(reference, eager, compiled, skip_leaves=skip)
    reference_kind = records["reference"]
    if info is not None and records["pass"]:
        info["label"] = (
            "pass_precision"
            if any(e.get("label") == "pass_precision" for e in records["per_output"])
            else "pass"
        )
    if not records["pass"]:
        eager_repeat = _run_seeded(eager_fn, make_inputs, seed)
        eager_stable, _ = _ut_compare_outputs(
            reference, eager, eager_repeat, skip_leaves=skip
        )
        classification = (
            "stable_eager_vs_compiled_mismatch"
            if eager_stable
            else "eager_self_instability"
        )
        details = _details(records)
        raise FullGraphNumericsError(
            f"{label} output mismatch (seed={seed}, reference "
            f"{reference_kind}, {classification}): {'; '.join(details)}",
            classification=classification,
            seed_record={
                "seed": seed,
                "pass": False,
                "reference": reference_kind,
                "failure_classification": classification,
                "eager_self_check": {"pass": eager_stable},
                "diagnostics": details,
                "worst_output_idx": records["worst_output_idx"],
                "per_output": _failing_records(records),
            },
        )
    return eager, reference_kind


def _ut_run_numerics_gate(
    eager_fn: Any,
    compiled_fn: Any,
    make_inputs: Any,
    *,
    label: str,
    variant: str,
    seeds: int,
    non_semantic_output_leaves: set[int] | frozenset[int] = frozenset(),
) -> tuple[dict[str, Any], Any]:
    """Validate ``compiled_fn`` against eager (:func:`_ut_compare_outputs`) for seeds ``0..seeds-1``.

    ``make_inputs`` is called, after seeding the global RNG, for every run.
    Every seed runs even after a failure so the summary always holds one
    record per seed. Returns ``(summary, first_eager_output)``; on failure
    raises the first ``FullGraphNumericsError`` with ``numerics`` and
    ``failed_variant`` attached.

    ``reference`` in the summary records which reference runs were used
    (:func:`_ut_reference_kind`; ``eager`` when an output needed the upcast
    reference and that run failed, so it was judged against eager alone) and
    ``label`` the worst of ``pass`` / ``pass_precision`` / ``fail``. Graphs
    with user-defined Triton kernels get the same rule: the kernels run in
    the float32 reference too. Status is ``unanchored_user_kernel`` rather
    than ``fail`` only when such a graph has no usable reference at all: no
    upcast run, and eager does not reproduce itself.

    Status is ``numerics_unavailable`` rather than ``pass`` when RNG-dependent
    output leaves are not listed in ``non_semantic_output_leaves`` (an
    explicit output contract) or RNG detection failed.
    """
    records: list[dict[str, Any]] = []
    first_error: FullGraphNumericsError | None = None
    first_eager_out = None
    rng_leaves = rng_dependent_output_leaves(eager_fn, make_inputs)
    reference_kinds: set[str] = set()
    labels: list[str] = []
    ref_num_stages = None
    islands: set[str] = set()
    for seed in range(seeds):
        info: dict[str, Any] = {}
        try:
            eager_out, reference_kind = _ut_validate_numerics(
                eager_fn,
                compiled_fn,
                make_inputs,
                label=label,
                seed=seed,
                skip_output_leaves=rng_leaves or frozenset(),
                info=info,
            )
        except FullGraphNumericsError as exc:
            ref_num_stages = ref_num_stages or info.get("ref_num_stages")
            islands.update(info.get("reference_float32_islands", ()))
            records.append(exc.seed_record)
            reference_kinds.add(exc.seed_record["reference"])
            first_error = first_error or exc
            continue
        ref_num_stages = ref_num_stages or info.get("ref_num_stages")
        islands.update(info.get("reference_float32_islands", ()))
        labels.append(info["label"])
        reference_kinds.add(reference_kind)
        if first_eager_out is None:
            first_eager_out = eager_out
        del eager_out
        records.append(
            {
                "seed": seed,
                "pass": True,
                "reference": reference_kind,
                "failure_classification": None,
                "eager_self_check": None,
                "diagnostics": [],
                "worst_output_idx": None,
                "per_output": [],
            }
        )
    skipped = sorted(rng_leaves or ())
    unjustified = [leaf for leaf in skipped if leaf not in non_semantic_output_leaves]
    from user_triton import launches_user_triton

    unanchored = (
        first_error is not None
        and launches_user_triton(eager_fn)
        and all(
            r["reference"] == "eager" and not r["eager_self_check"]["pass"]
            for r in records
            if not r["pass"]
        )
    )
    if unanchored:
        status = "unanchored_user_kernel"
        if first_eager_out is None:
            first_eager_out = _run_seeded(eager_fn, make_inputs, 0)
    elif first_error:
        status = "fail"
    elif unjustified or rng_leaves is None:
        status = "numerics_unavailable"
    else:
        status = "pass"
    summary = {
        "status": status,
        "seeds": records,
        "method": "numerics.judge_float_leaf",
        "tolerance": "numerics.precision_tolerance",
        "reference": (
            next(iter(reference_kinds)) if len(reference_kinds) == 1 else "mixed"
        ),
        "reference_available": "eager" not in reference_kinds,
        "label": (
            "fail"
            if first_error is not None
            else "pass_precision" if "pass_precision" in labels else "pass"
        ),
        **({"ref_num_stages": ref_num_stages} if ref_num_stages else {}),
        **({"reference_float32_islands": sorted(islands)} if islands else {}),
        # A pass_precision judged against a reference that rounds at float32
        # somewhere is a weaker verdict than one against a full float64 run.
        **({"weak_anchor": True} if islands and "pass_precision" in labels else {}),
        "rng_detection_ok": rng_leaves is not None,
        "skipped_rng_output_leaves": skipped,
        "unjustified_skipped_output_leaves": unjustified,
    }
    if unanchored:
        summary["label"] = None
        return summary, first_eager_out
    if first_error is not None:
        first_error.numerics = summary
        first_error.failed_variant = variant
        raise first_error
    return summary, first_eager_out


class UnboundGraphSymbolsError(ValueError):
    """Replay needs explicit bindings for symbols without an observed point."""


@dataclass(frozen=True)
class FullGraphDefinition:
    path: Path
    graph_cls: type
    input_specs: list[dict[str, Any]]
    tensor_attrs: dict[str, dict[str, Any]]
    forward_takes_no_inputs: bool
    metadata: dict[str, Any]


@dataclass
class FullGraphExecution:
    """One saved full graph prepared for static or dynamic execution.

    ``module`` is the callable to compile. ``args(binding)`` materializes the
    exact inputs for one symbol binding and applies the same replay adapter
    used by individual repros, including mark_dynamic placement, lifted
    SymInt reconstruction, ranges, guards, and metadata relations.
    """

    module: Any
    definition: FullGraphDefinition
    symbols: dict[str, dict]
    guards: list[str]
    dynamic: bool
    frozen: dict[str, int]
    default_device: str
    _plan_kind: str | None = None
    _plan: Any = None
    _live_names: tuple[str, ...] = ()
    _original_input_count: int = 0
    _prepared: Any = None

    def args(self, binding: dict[str, int] | None = None) -> tuple[Any, ...]:
        explicit = dict(binding or {})
        conflicts = sorted(
            name for name, value in explicit.items()
            if name in self.frozen and self.frozen[name] != value
        )
        if conflicts:
            raise ValueError(
                f"full-graph binding {explicit} contradicts frozen values "
                f"{self.frozen} on {conflicts}")
        effective_request = {**explicit, **self.frozen}
        definition = load_full_graph_definition(
            self.definition.path,
            symbol_bindings=effective_request or None,
        )
        inputs = make_inputs_from_full_graph_specs(
            definition.input_specs,
            default_device=self.default_device,
        )
        if not self.dynamic:
            return inputs
        effective = definition.metadata.get("symbol_bindings") or {}
        if self._prepared is not None:
            from dynamic_shape_replay import _dynamic_replay_args

            return tuple(_dynamic_replay_args(
                inputs, effective, self._prepared))
        if self._plan_kind == "backed":
            from dynamic_shape_replay import _backed_args
            return tuple(_backed_args(list(inputs), self._plan, effective))
        if self._plan_kind == "shape_env":
            return (
                *inputs[:self._original_input_count],
                *(effective[name] for name in self._live_names),
            )
        raise AssertionError(f"unknown full-graph replay plan {self._plan_kind!r}")

    def compile(self, **kwargs):
        """Compile with the scoped settings required by typed SymFloat roots."""
        import torch
        from dynamic_shape_replay import _dynamic_replay_config

        compiled = torch.compile(self.module, **kwargs)

        def invoke(*args, **call_kwargs):
            prepared = self._prepared or {}
            with _dynamic_replay_config(prepared):
                return compiled(*args, **call_kwargs)

        return invoke

    def warm_bindings(self, n: int = 2) -> list[dict[str, int]]:
        """Guard-valid bindings that force the general dynamic artifact."""
        if not self.dynamic:
            return [dict(self.definition.metadata.get("symbol_bindings") or {})]
        from dynamic_shape_replay import (
            _distinct_dynamic_bindings_for_contract,
        )
        seed = self.definition.metadata.get("symbol_bindings") or {}
        return _distinct_dynamic_bindings_for_contract(
            self.symbols,
            self.guards,
            [seed],
            n=n,
            frozen=self.frozen,
        )


_DTYPE_SHORT_NAMES = {
    "f32": "float32",
    "f16": "float16",
    "bf16": "bfloat16",
    "i64": "int64",
    "i32": "int32",
    "i16": "int16",
    "i8": "int8",
    "u8": "uint8",
    "u16": "uint16",
    "u32": "uint32",
    "u64": "uint64",
    "b8": "bool",
    "f64": "float64",
    "c64": "complex64",
    "c128": "complex128",
    "f8e4m3fn": "float8_e4m3fn",
    "f8e4m3fnuz": "float8_e4m3fnuz",
    "f8e4m3b11fnuz": "float8_e4m3b11fnuz",
    "f8e5m2": "float8_e5m2",
    "f8e5m2fnuz": "float8_e5m2fnuz",
    "f8e8m0fnu": "float8_e8m0fnu",
    # the rest of torch's dtype_abbrs (fp4, complex32, bits types)
    "f4e2m1fnx2": "float4_e2m1fn_x2",
    "c32": "complex32",
    "bc32": "bcomplex32",
    "b1x8": "bits1x8",
    "b2x4": "bits2x4",
    "b4x2": "bits4x2",
    "b8x1": "bits8",
    "b16x1": "bits16",
}


def _torch_dtype(dtype_name: str):
    import torch

    dtype = getattr(torch, dtype_name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported torch dtype: {dtype_name}")
    return dtype


def _dtype_name(dtype: Any) -> str:
    text = str(dtype)
    return text.removeprefix("torch.")


def _default_generator_for_dtype(
    dtype_name: str,
    shape: tuple[int, ...] | list[int] = (),
) -> dict[str, Any]:
    if dtype_name == "bool":
        return {"kind": "randint", "low": 0, "high": 2}
    if dtype_name.startswith("int") or dtype_name.startswith("uint"):
        high = max([int(dim) for dim in shape], default=100)
        return {"kind": "index", "low": 0, "high": max(high, 1)}
    return {"kind": "randn"}


def _is_integer_or_bool_dtype_name(dtype_name: str) -> bool:
    return (
        dtype_name == "bool"
        or dtype_name.startswith("int")
        or dtype_name.startswith("uint")
    )


def _default_generator_for_attr_dtype(dtype_name: str) -> dict[str, Any]:
    # Annotation-only tensor constants have no payload. Zero is safer than
    # random bounded indices for constants that feed indexing/scatter paths.
    if _is_integer_or_bool_dtype_name(dtype_name):
        return {"kind": "constant", "value": 0}
    return {"kind": "randn"}


def _concrete_int(value: Any, *, default: int = 32) -> int:
    import torch

    if isinstance(value, torch.SymFloat):
        _raise_unsupported_symfloat("integer metadata reconstruction")
    try:
        if hasattr(value, "node") and hasattr(value.node, "hint"):
            if value.node.hint is None and getattr(value.node.expr, "is_Integer", False):
                return int(value.node.expr)
            return int(value.node.hint)
        return int(value)
    except Exception:
        return default


def _concrete_float(value: Any, *, default: float = 1.0) -> float:
    try:
        if hasattr(value, "node") and hasattr(value.node, "hint"):
            hint = value.node.hint
            return default if hint is None else float(hint)
        return float(value)
    except Exception:
        return default


def _symfloat_observed_value(value: Any) -> float | None:
    node = getattr(value, "node", None)
    hint = getattr(node, "hint", None)
    if hint is not None:
        return float(hint)
    shape_env = getattr(node, "shape_env", None)
    expr = getattr(node, "expr", None)
    real_vals = (
        getattr(shape_env, "real_tensor_prop_unbacked_vals", {}) or {}
        if shape_env is not None else {}
    )
    if expr is not None and real_vals:
        replaced = expr.xreplace(real_vals)
        if (
            isinstance(replaced, (int, float))
            and not isinstance(replaced, bool)
        ) or getattr(replaced, "is_number", False):
            return float(replaced)
    return None


def _symfloat_replay_dtype() -> str:
    """Capture the producer's unbacked-float lowering precision as data."""
    import torch

    return (
        "float64"
        if torch._inductor.config._use_fp64_for_unbacked_floats
        else "float32"
    )


def _raise_unsupported_symfloat(context: str) -> None:
    """Reject a SymFloat only where an integer shape is semantically required."""
    raise NotImplementedError(
        f"non-integral SymFloat cannot be used for {context}; "
        "the typed SymFloat scalar replay path is required"
    )


# ---------------------------------------------------------------------------
# SymNode -> exact sympy expression (THE shared extractor)
#
# Both capture paths (region partitions in capture_hook, full-graph sidecars
# here) read symbolic shapes/strides from LIVE SymNodes at capture time. The
# expr is exact data — never regex an int out of printed annotation text, and
# never collapse a stride to a hint. Store the expr string (re-parseable via
# sympy.sympify against the symbol table); evaluate to a concrete int only
# when an input must actually be allocated, via evaluate_symbolic_entry /
# instantiate_point in input_codec.
# ---------------------------------------------------------------------------

def _canonical_expr_str(expr) -> str:
    """ONE canonical string rendering of a symbolic expr, so the SAME
    mathematical expression always serializes to the SAME string regardless
    of how it was constructed/rendered (live SymNode str() vs print_readable
    annotation text). Render = str(sympify(...)): commutative orderings and
    //-cancellation collapse (64*s0*s53 and s0*s53*64 both -> '64*s0*s53';
    64*s0*s53//64 -> 's0*s53'). Because both the sidecar and the annotation
    normalize through this at WRITE/parse time, the round-trip has no skew and
    downstream equality is plain string ==, no sympy-equivalence reasoning.
    Accepts a sympy expr or an expr string; ints/plain strings pass through.

    BOTH branches route through _sympify_expr so _canonical_expr_str is a fixed
    point (idempotent). A raw str(expr) on the expr branch is NOT idempotent:
    torch prints FloorDiv as '(s0//8)', but re-parsing that string yields
    'floor(s0/8)' — so the sidecar form stored via a live expr would differ
    from the re-canonicalized annotation string under the plain '==' this
    contract promises. Normalizing the expr through the same sympify pass makes
    the two agree (and str(expr) is a self-generated shape expr, so it clears
    the _sympify_expr safe-grammar gate)."""
    from input_codec import _sympify_expr
    if isinstance(expr, str):
        return str(_sympify_expr(expr))
    return str(_sympify_expr(str(expr)))


def _sym_expr_str(x: Any) -> str | None:
    """Canonical sympy-printed expr for a live SymInt/SymFloat, else None.

    A bare symbol prints as its name ('s0'); a derived node prints compound
    ('64*s0*s53'). Returns None when there is no symbol to preserve (plain
    int, or a SymInt whose expr is a constant — the hint already captures
    it). Routed through _canonical_expr_str so it matches the annotation
    rendering of the same expr. THE extractor; capture_hook imports it."""
    import torch

    if not isinstance(x, (torch.SymInt, torch.SymFloat)):
        return None
    node = getattr(x, "node", None)
    expr = getattr(node, "expr", None)
    if expr is None:
        return None
    if getattr(expr, "is_number", False):
        return None
    return _canonical_expr_str(expr)


def _shape_env_of(x: Any) -> Any:
    """ShapeEnv backing a live SymInt/SymFloat, or None."""
    node = getattr(x, "node", None)
    return getattr(node, "shape_env", None)


@contextlib.contextmanager
def graph_guards_suppressed(gm: Any):
    """Suppress guard recording on the ShapeEnv behind gm's placeholders.

    Capture-side analyses read symbolic sizes as ints (int(SymInt) records an
    Eq guard): unsuppressed, that specializes the symbol in the model's own
    compile and drops it from the captured region."""
    import torch

    se = None
    for node in gm.graph.find_nodes(op="placeholder"):
        val = (node.meta or {}).get("val")
        dims = []
        if torch.is_tensor(val):
            dims = [*val.shape, *val.stride(), val.storage_offset()]
        elif isinstance(val, (torch.SymInt, torch.SymFloat)):
            dims = [val]
        se = next((e for e in map(_shape_env_of, dims) if e is not None), None)
        if se is not None:
            break
    if se is None:
        yield
    else:
        with se.suppress_guards():
            yield


def _symbolic_block_from_value(value: Any) -> dict | None:
    """Per-tensor {shape_exprs?, stride_exprs?} from a live tensor's SymNodes,
    or None if fully static. Each list is per-slot: the exact expr string
    where the slot is symbolic, None where it is a plain int. Shared by both
    the region capture and the full-graph sidecar so symbolic shape/stride is
    recorded ONE way."""
    import torch

    if not torch.is_tensor(value):
        return None
    shape_exprs = [_sym_expr_str(s) for s in value.shape]
    stride_exprs = [_sym_expr_str(s) for s in value.stride()]
    block: dict[str, Any] = {}
    if any(e is not None for e in shape_exprs):
        block["shape_exprs"] = shape_exprs
    if any(e is not None for e in stride_exprs):
        block["stride_exprs"] = stride_exprs
    # A VIEW can have a symbolic storage_offset (e.g. a slice at a symbolic
    # start). Record its expr too, else a rebind as_strides at the frozen
    # hint offset.
    off_expr = _sym_expr_str(value.storage_offset())
    if off_expr is not None:
        block["offset_expr"] = off_expr
    return block or None


def _jsonable_range_bound(v: Any, *, is_float: bool = False) -> int | float | None:
    """A ValueRanges bound -> JSON number, or None for unbounded (sympy
    oo/int_oo/-oo). No exceptions: we inspect our own sympy objects."""
    if v is None:
        return None
    if "oo" in str(v):  # int_oo, oo, -oo
        return None
    return float(v) if is_float else int(v)


def _harvest_shape_env(shape_env: Any) -> dict | None:
    """Graph-level {symbols, guards, captured_dynamic} from a live ShapeEnv.

    THE shared harvester (capture_hook + full-graph sidecar both call it).
    symbols: name -> {hint, range} for free backed symbols. Unbacked symbols
    add {unbacked: true}, optional "observed_value", and optional, independent
    "optimization_hint". A backed symbol specialized to one value (range
    [k,k]) is a baked-in constant, skipped.
    guards: sympy-printed residual guard exprs, kept only when every free
    symbol is in the table (a guard over a dropped symbol can't be
    evaluated by the consumer). None if nothing is dynamic."""
    if shape_env is None:
        return None
    import sympy
    from torch.utils._sympy.symbol import SymT, symbol_is_type

    var_to_val = getattr(shape_env, "backed_var_to_val", None)
    if var_to_val is None:  # compatibility with older torch ShapeEnv
        var_to_val = getattr(shape_env, "var_to_val", {})
    var_to_val = var_to_val or {}
    var_to_range = getattr(shape_env, "var_to_range", {}) or {}

    # Symbols specialized to one value (range [k,k]) -> {sympy.Symbol: int}.
    # They are dropped from the free table, but a guard may REFERENCE one
    # (e.g. Eq(s0*s53, s77) with s77==64 IS the constraint s0*s53==64).
    # Substituting them back into guards before the drop-filter preserves
    # that constraint instead of silently losing it.
    specialized: dict = {}

    hint_overrides = getattr(shape_env, "var_to_hint_override", {}) or {}

    def _record(sym, hint=None, *, unbacked):
        is_float = symbol_is_type(
            sym, (SymT.FLOAT, SymT.UNBACKED_FLOAT))
        rng = var_to_range.get(sym)
        lo = (
            _jsonable_range_bound(
                getattr(rng, "lower", None), is_float=is_float)
            if rng is not None else None
        )
        hi = (
            _jsonable_range_bound(
                getattr(rng, "upper", None), is_float=is_float)
            if rng is not None else None
        )
        if not unbacked and lo is not None and hi is not None and lo == hi:
            specialized[sym] = lo   # remember the baked-in constant
            return  # backed symbol specialized to a constant — not free
        entry = {"range": [lo, hi]}
        if is_float:
            entry["kind"] = "symfloat"
        if hint is not None:
            point_value = float(hint) if is_float else int(hint)
            if not is_float and point_value != hint:
                raise ValueError(
                    f"symbol {sym} has non-integer observed value {hint!r}")
            entry["observed_value" if unbacked else "hint"] = point_value
        if is_float:
            entry["dtype"] = _symfloat_replay_dtype()
        if unbacked:
            # Backing, an observed runtime point, and a perf-only optimization
            # hint are three separate facts. Never turn a range boundary or an
            # optimizer hint into a captured benchmark point.
            entry["unbacked"] = True
            optimization_hint = hint_overrides.get(sym)
            if optimization_hint is not None:
                expected_type = (int, float) if is_float else int
                if (not isinstance(optimization_hint, expected_type)
                        or isinstance(optimization_hint, bool)):
                    raise ValueError(
                        f"symbol {sym} has invalid optimization hint "
                        f"{optimization_hint!r}")
                entry["optimization_hint"] = (
                    float(optimization_hint)
                    if is_float else int(optimization_hint)
                )
        symbols[str(sym)] = entry

    symbols = {}
    for sym, val in var_to_val.items():
        _record(sym, val, unbacked=False)

    # Unbacked symbols (u0, u1 — from data-dependent ops: nonzero/item/unique/
    # masked-index) have no guarding hint. Real-tensor propagation may provide
    # the value that actually occurred; when it does not, keep the symbol and
    # range but omit "hint", requiring an explicit benchmark binding later.
    is_unbacked = getattr(shape_env, "is_unbacked_symint", None)
    real_vals = getattr(shape_env, "real_tensor_prop_unbacked_vals", {}) or {}
    if is_unbacked is not None:
        for sym in list(var_to_range):
            is_float = symbol_is_type(
                sym, (SymT.FLOAT, SymT.UNBACKED_FLOAT))
            if (sym in var_to_val
                    or not (is_float or is_unbacked(sym))):
                continue
            _record(sym, real_vals.get(sym), unbacked=True)

    if not symbols:
        return None

    known = set(symbols)
    guards = []
    for g in (getattr(shape_env, "guards", []) or []):
        expr = getattr(g, "expr", g)
        # Substitute specialized symbols with their constant value FIRST, so a
        # guard like Eq(s0*s53, s77) (s77==64) becomes Eq(s0*s53, 64) — the
        # real constraint — instead of being dropped for referencing s77.
        if specialized:
            try:
                expr = expr.subs(specialized)
            except Exception:
                pass
        if expr == sympy.true:
            continue   # trivially satisfied after substitution
        free = {str(s) for s in expr.free_symbols}
        if free and free.issubset(known):
            guards.append(str(expr))

    return {"symbols": symbols, "guards": guards, "captured_dynamic": True}


def input_bound_symbol_values(gm: Any) -> dict:
    """{symbol: value} for graph inputs that are (or have dims that are) a bare symbol, from the concrete input specs
    the ingest loader recorded (``gm.meta["better_benchmark_input_specs"]``)."""
    import torch

    specs = (gm.meta or {}).get("better_benchmark_input_specs") or []
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    values: dict = {}
    if len(specs) != len(placeholders):
        return values
    for node, spec in zip(placeholders, specs):
        if not isinstance(spec, dict):
            continue
        val = node.meta.get("val")
        # Only concrete observations: a value recorded next to a symbolic expression (a saved symbol family's point
        # or optimization hint) is not one, and upstream must keep requiring an explicit binding for it.
        if isinstance(val, torch.SymInt) and spec.get("kind") == "symint":
            if spec.get("symbolic_expr") or spec.get("expr"):
                continue
            pairs = [(val, spec.get("value", spec.get("hint")))]
        elif isinstance(val, torch.Tensor) and "shape" in spec:
            symbolic = {int(d["dim"]) for d in spec.get("symbolic_dims") or []}
            pairs = [p for i, p in enumerate(zip(val.shape, spec["shape"])) if i not in symbolic]
        else:
            continue
        for sym, concrete in pairs:
            expr = getattr(getattr(sym, "node", None), "expr", None)
            if expr is not None and expr.is_Symbol and isinstance(concrete, int) and not isinstance(concrete, bool):
                values[expr] = concrete
    return values


def _input_derived_unbacked_symbols(gm: Any) -> tuple[set, set]:
    """``(input_bound, derived)``: unbacked symbols graph inputs carry, and those first introduced by a view or a
    shape read (sym_size/sym_stride/sym_numel/sym_storage_offset) whose arguments carry only such symbols."""
    import torch
    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
    from torch.utils import _pytree as pytree

    def unbacked(values) -> set:
        return {
            s for v in pytree.tree_leaves(values)
            if isinstance(v, (torch.Tensor, torch.SymInt, torch.SymFloat, torch.SymBool))
            for s in free_unbacked_symbols(v)
        }

    shape_reads = {
        torch.ops.aten.sym_size.int, torch.ops.aten.sym_stride.int,
        torch.ops.aten.sym_numel.default, torch.ops.aten.sym_storage_offset.default,
    }
    seen: set = set()
    bound: set = set()
    derived: set = set()
    for node in gm.graph.nodes:
        produced = unbacked(node.meta.get("val")) - seen
        seen |= produced
        if node.op == "placeholder":
            bound |= produced
            continue
        if node.op != "call_function" or not produced:
            continue
        target = node.target
        args = unbacked([a.meta.get("val") if isinstance(a, torch.fx.Node) else a
                         for a in pytree.tree_leaves((node.args, node.kwargs))])
        is_view = isinstance(target, torch._ops.OpOverload) and target.is_view
        if (is_view or target in shape_reads) and args <= bound | derived:
            derived |= produced
    return bound, derived


def _bind_input_unbacked_symbols(gm: Any, block: dict) -> dict | None:
    """``block`` with the recorded values of input-bound unbacked symbols as ``observed_value`` and without the
    unbacked symbols that are functions of the inputs alone (see :func:`_input_derived_unbacked_symbols`)."""
    values = {str(s): v for s, v in input_bound_symbol_values(gm).items()}
    _, derived = _input_derived_unbacked_symbols(gm)
    derived = {str(s) for s in derived}
    symbols = {}
    for name, definition in block["symbols"].items():
        if definition.get("unbacked") and name in derived:
            continue
        if definition.get("unbacked") and name in values and "observed_value" not in definition:
            definition = {**definition, "observed_value": values[name]}
        symbols[name] = definition
    if not symbols:
        return None
    import re as _re

    guards = [g for g in block["guards"] if not (set(_re.findall(r"\bu\d+\b", g)) & derived)]
    return {**block, "symbols": symbols, "guards": guards}


def _shape_env_from_gm(gm: Any) -> Any:
    """The live ShapeEnv backing symbolic tensor layouts, capacity or scalar inputs."""
    import torch

    for node in gm.graph.nodes:
        val = (node.meta or {}).get("val")
        if torch.is_tensor(val):
            for s in (*val.shape, *val.stride(), val.storage_offset(), val.untyped_storage().nbytes()):
                se = _shape_env_of(s)
                if se is not None:
                    return se
        elif isinstance(val, (torch.SymInt, torch.SymFloat)):
            se = _shape_env_of(val)
            if se is not None:
                return se
    return None


def placeholder_info_from_gm(gm: Any) -> dict[str, dict]:
    """Build the placeholder_info shape/dtype map used for input generators."""
    import torch

    placeholder_info = {}
    for node in gm.graph.nodes:
        if node.op != "placeholder":
            continue
        val = (node.meta or {}).get("val")
        if torch.is_tensor(val):
            placeholder_info[node.name] = {
                "shape": [_concrete_int(s) for s in val.shape],
                "stride": [_concrete_int(s) for s in val.stride()]
                if not val.is_contiguous()
                else [],
                "dtype": str(val.dtype),
                "device": str(val.device),
            }
        elif isinstance(val, (torch.SymInt, torch.SymFloat)):
            placeholder_info[node.name] = {
                "shape": [],
                "stride": [],
                "dtype": (
                    "symfloat"
                    if isinstance(val, torch.SymFloat)
                    else "symint"
                ),
                "device": "cpu",
                "hint": (
                    _concrete_float(val)
                    if isinstance(val, torch.SymFloat)
                    else _concrete_int(val)
                ),
            }
    return placeholder_info


# Bound for an int64 input that any value is safe for; values over the whole
# range keep every bit field of a hashed id uniform.
_ANY_INDEX = 2**62


def _masked_to_index_range(node: Any, passthrough_ops: set) -> bool:
    """True when every use of an integer input reaches indexing only through
    a non-negative constant mask (``bitwise_and``) that fits the indexed dim.

    ``x & m`` lies in [0, m] for every int64 ``x``, negative or not, so such
    an input (e.g. a hashed id split into bit fields that each index a table)
    is safe for any value. Before the mask only constant shifts and offsets
    are followed (comparisons and graph outputs are harmless uses); after it
    only value-preserving ops, ``cat`` (paired with the ``select`` that reads
    the value's slice back) and index consumers.
    Any other use, or a path not fully explored, gives False.
    """
    import torch

    aten = torch.ops.aten
    pre_mask_ops = {
        aten.add.Tensor,
        aten.sub.Tensor,
        aten.__rshift__.Scalar,
        aten.bitwise_right_shift.Tensor_Scalar,
    }
    masks = {aten.bitwise_and.Scalar, aten.__and__.Scalar}
    # A comparison yields booleans whatever the input's range.
    comparisons = {
        aten.eq.Scalar, aten.ne.Scalar, aten.lt.Scalar,
        aten.le.Scalar, aten.gt.Scalar, aten.ge.Scalar,
    }
    value_ops = passthrough_ops - {aten.where.self, aten._to_copy.default}

    def dim_size(value, dim):
        if not isinstance(value, torch.Tensor) or not -value.dim() <= dim < value.dim():
            return None
        size = value.shape[dim]
        return int(size) if isinstance(size, int) else None

    def cat_slot(cat, n):
        tensors = cat.args[0]
        dim = cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0)
        if not isinstance(dim, int) or sum(t is n for t in tensors) != 1:
            return None
        start = 0
        for t in tensors:
            size = dim_size(getattr(t, "meta", {}).get("val"), dim)
            if size is None:
                return None
            if t is n:
                return dim, start, start + size
            start += size
        return None

    def index_fits(user, n, high):
        """n (values in [0, high]) is an index operand of user that fits."""
        if user.target == aten.embedding.default:
            return (
                len(user.args) > 1 and user.args[1] is n
                and user.args[0] is not n
                and (dim_size(user.args[0].meta.get("val"), 0) or 0) > high
            )
        if user.target in (aten.index.Tensor, aten._unsafe_index.Tensor):
            indices = user.args[1] if len(user.args) > 1 else None
            if user.args[0] is n or not isinstance(indices, (list, tuple)):
                return False
            # A bool/uint8 mask index spans several dims, so list positions
            # no longer map to dims.
            if any(
                index is not None
                and getattr(getattr(index, "meta", {}).get("val"), "dtype", None)
                in (torch.bool, torch.uint8)
                for index in indices
            ):
                return False
            value = user.args[0].meta.get("val")
            return all(
                (dim_size(value, dim) or 0) > high
                for dim, index in enumerate(indices)
                if index is n
            ) and sum(index is n for index in indices) > 0
        return False

    budget = [256]
    indexed = [False]

    def after_mask(n, high, slot=None) -> bool:
        budget[0] -= 1
        if budget[0] < 0:
            return False
        for user in n.users:
            if user.op == "output":
                continue
            if user.op != "call_function":
                return False
            target = user.target
            if slot is not None and target == aten.select.int and len(user.args) > 2:
                dim, index = user.args[1], user.args[2]
                size = dim_size(n.meta.get("val"), slot[0])
                if not isinstance(dim, int) or not isinstance(index, int) or size is None:
                    return False
                value = n.meta["val"]
                if dim % value.dim() == slot[0] % value.dim():
                    if not slot[1] <= index % size < slot[2]:
                        continue  # reads another input's slice
            if target in value_ops and user.args and user.args[0] is n:
                if not after_mask(user, high):
                    return False
            elif target == aten.cat.default:
                slot_of_n = cat_slot(user, n)
                if slot_of_n is None or not after_mask(user, high, slot_of_n):
                    return False
            elif index_fits(user, n, high):
                indexed[0] = True
            else:
                return False
        return True

    def before_mask(n) -> bool:
        budget[0] -= 1
        if budget[0] < 0:
            return False
        for user in n.users:
            if user.op == "output":
                continue
            if user.op != "call_function" or not user.args or user.args[0] is not n:
                return False
            if user.target in comparisons:
                continue
            other = user.args[1] if len(user.args) > 1 else None
            target = user.target
            if target in masks and type(other) is int and other >= 0:
                if not after_mask(user, other):
                    return False
            elif target in pre_mask_ops and type(other) is int:
                if not before_mask(user):
                    return False
            elif target in value_ops:
                if not before_mask(user):
                    return False
            else:
                return False
        return True

    return before_mask(node) and indexed[0]


def infer_index_bounds_from_gm(
    gm: Any, placeholder_info: dict[str, dict], **kwargs
) -> dict[str, int]:
    with graph_guards_suppressed(gm):
        return _infer_index_bounds_from_gm(gm, placeholder_info, **kwargs)


def _infer_index_bounds_from_gm(
    gm: Any,
    placeholder_info: dict[str, dict],
    constants_out: dict[str, int] | None = None,
    exprs_out: dict[str, str] | None = None,
) -> dict[str, int]:
    """Infer valid index bounds for integer placeholders by inspecting consumers.

    `exprs_out` (optional dict, filled in place) receives the bound as an
    expression over the graph's size symbols when some consumer's bound is a
    symbolic dim (an index into a batch-sized tensor): the integer bound only
    holds at the captured sizes.

    `constants_out` (optional dict, filled in place) receives placeholders
    whose only safe generation is a CONSTANT value rather than a range —
    e.g. maxpool offset tensors, where the window-center offset is the one
    value in-bounds for every window under padding (random offsets put edge
    windows out of range -> device-side assert in the consuming scatter).
    """
    import torch

    index_consumers = {
        torch.ops.aten.scatter.src: (0, 1),
        torch.ops.aten.scatter.value: (0, 1),
        torch.ops.aten.scatter_add.default: (0, 1),
        torch.ops.aten.scatter.reduce: (0, 1),
        torch.ops.aten.scatter.value_reduce: (0, 1),
        torch.ops.aten.scatter_reduce.two: (0, 1),
        torch.ops.aten.index_add.default: (0, 1),
        torch.ops.aten.index_copy.default: (0, 1),
        torch.ops.aten.index_fill.int_Scalar: (0, 1),
        torch.ops.aten.index_fill.int_Tensor: (0, 1),
        torch.ops.aten.gather.default: (0, 1),

        torch.ops.aten.index_select.default: (0, 1),
        torch.ops.aten.embedding.default: (0, None),
    }
    # Only the INDEX argument is bounded: a scatter_add's src (a float value
    # converted from a bf16 input) reaching the consumer must stay random.
    index_arg_pos = {
        torch.ops.aten.scatter.src: 2,
        torch.ops.aten.scatter.value: 2,
        torch.ops.aten.scatter_add.default: 2,
        torch.ops.aten.scatter.reduce: 2,
        torch.ops.aten.scatter.value_reduce: 2,
        torch.ops.aten.scatter_reduce.two: 2,
        torch.ops.aten.index_add.default: 2,
        torch.ops.aten.index_copy.default: 2,
        torch.ops.aten.index_fill.int_Scalar: 2,
        torch.ops.aten.index_fill.int_Tensor: 2,
        torch.ops.aten.gather.default: 2,
        torch.ops.aten.index_select.default: 2,
        torch.ops.aten.embedding.default: 1,
    }
    passthrough_ops = {
        torch.ops.aten.clone.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.view.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.select.int,
        torch.ops.aten.permute.default,
        torch.ops.aten.contiguous.default,
        torch.ops.aten.t.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.where.self,
        # A lifted tensor constant (e.g. a small table of row ids) reaches
        # index() through lift_fresh_copy.
        torch.ops.aten.lift_fresh_copy.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.detach.default,
        # cat/stack keep each input's values: an index built as
        # cat(x[:, 0], x[:, 1] + 100, ...) must bound x by the tightest
        # branch (rows - 100), or the offset columns index out of bounds.
        torch.ops.aten.cat.default,
        torch.ops.aten.stack.default,
        # unbind/split + getitem hand each column to its own consumer: a
        # feature tensor whose columns index tables of different sizes must
        # be bounded by the smallest table, or the small lookup asserts OOB.
        torch.ops.aten.unbind.int,
        torch.ops.aten.split.Tensor,
        torch.ops.aten.split_with_sizes.default,
        operator.getitem,
        # An index cast to another integer dtype keeps its values.
        torch.ops.aten._to_copy.default,
    }

    bounds = {}
    constants = constants_out if constants_out is not None else {}
    ph_nodes = {n.name: n for n in gm.graph.nodes if n.op == "placeholder"}

    def _node_shape(n):
        if not hasattr(n, "meta"):
            return None
        val = n.meta.get("val")
        if isinstance(val, torch.Tensor):
            return list(val.shape)
        if n.op == "call_function" and n.target in {
            torch.ops.aten.empty.memory_format,
            torch.ops.aten.full.default,
        }:
            if n.args:
                shape_arg = n.args[0]
                if isinstance(shape_arg, (list, tuple)):
                    return list(shape_arg)
                # Canonical (lifted) graphs replace the literal shape list with
                # a _shape_param_N placeholder NODE whose meta['val'] holds the
                # concrete list (capture_hook.lift_shape_params). Resolve it —
                # otherwise index_put(full(_shape_param), [None,None,i,j], ..)
                # loses its target shape and the index args fall through to the
                # degenerate [0,1) default (the sum_sum_sum pytorch_unet class:
                # arg3/arg6 should be [0,320), arg4/arg5 [0,479), not [0,1)).
                if hasattr(shape_arg, "meta"):
                    mv = shape_arg.meta.get("val")
                    if isinstance(mv, (list, tuple)):
                        return list(mv)
        return None

    for name, node in ph_nodes.items():
        info = placeholder_info.get(name, {})
        dtype = info.get("dtype", "")
        is_float = "float" in dtype or "bfloat" in dtype
        if "int" not in dtype and not is_float:
            continue

        if "int8" in dtype:
            # Maxpool OFFSET tensors (offset-within-window). Random offsets
            # are NOT uniformly valid: offsets_to_indices converts them to
            # flat indices relative to each window's position, and under
            # padding the edge windows go negative / past the dim for most
            # values (offset 0 at a padded edge -> index -113) — the
            # consuming scatter_add then device-side-asserts and poisons
            # the CUDA context (the wave-1 torchbench train assert class).
            # The WINDOW-CENTER offset is in-bounds for every window
            # (measured: 3x3 pad1 on 112x112 -> [0, 12430] vs dim 12544),
            # so emit it via constants_out as a constant-value generator.
            for user in node.users:
                if user.op != "call_function":
                    continue
                target_name = str(user.target)
                if "max_pool_offsets_to_indices" not in target_name:
                    continue
                kernel_size = user.args[1] if len(user.args) >= 2 else None
                # In canonical (lifted) graphs the kernel size is a
                # _shape_param placeholder NODE whose meta["val"] holds the
                # list — resolve it (vgg16: literal-only check fell through
                # to the 3x3 default const 4 on a 2x2 kernel -> offset 4
                # invalid -> scatter assert).
                if (kernel_size is not None
                        and not isinstance(kernel_size, (list, tuple))
                        and hasattr(kernel_size, "meta")):
                    mv = kernel_size.meta.get("val")
                    if isinstance(mv, (list, tuple)):
                        kernel_size = mv
                if isinstance(kernel_size, (list, tuple)) and kernel_size:
                    if len(kernel_size) >= 2:
                        kh, kw = int(kernel_size[0]), int(kernel_size[1])
                        center = (kh // 2) * kw + (kw // 2)
                    else:
                        center = int(kernel_size[0]) // 2
                    constants[name] = center
                    break
            if name not in constants:
                # Offset 0 (first element of the window) is valid for any
                # kernel WITHOUT padding; under padding only interior
                # offsets are — but an unknown kernel size gives no better
                # choice, and 0 is right far more often than a 3x3 center.
                constants[name] = 0
            continue

        def _find_bound(start_node, max_hops=16):
            # A cross-entropy label (f64 -> nan_to_num where-chain -> int64 ->
            # ignore_index where -> unsqueeze -> gather) is 9 hops deep.
            # Collect EVERY bound the value reaches and return the MIN: a
            # value consumed by several index ops must satisfy all of them
            # (Electra: ids flow through gather into the 2-row token-type
            # embedding — first-found returned the 512 gather bound and the
            # 2-row table asserted OOB, poisoning the CUDA context).
            #
            # The walk follows VALUE flow through int arithmetic too, and
            # INVERTS each transform when a consumption bound is found
            # (Longformer: position ids = (ids * mask + 1) indexes a
            # 4098-row table — the leaf bound is isqrt(4097), not 4098):
            #   add/sub const c   ->  bound - |c|
            #   mul const c>0    ->  bound // c
            #   mul TENSOR       ->  isqrt(bound) (both operands generated
            #                        by us; each < sqrt(B) keeps product < B)
            #   add TENSOR       ->  bound // 2  (same reasoning)
            #   convert/clone/.. ->  unchanged
            import math as _math

            found: list[int] = []
            found_exprs: list[str] = []
            symbolic = [False]

            def _concrete(size):
                # An unbacked table size has no value at capture: bound
                # by its smallest possible value; the expression is kept.
                if not isinstance(size, torch.SymInt) or size.node.has_hint():
                    return int(size)
                lower = size.node.shape_env.bound_sympy(size.node.expr).lower
                return int(lower) if lower.is_finite and lower >= 1 else 1

            def _found(size, chain):
                b = _invert(_concrete(size), chain)
                found.append(b)
                expr = _sym_expr_str(size)
                if expr is None and any(kind == "adds" for kind, _ in chain):
                    expr = str(_concrete(size))
                if expr is None:
                    found_exprs.append(str(b))
                    return
                symbolic[0] = True
                for kind, arg in reversed(chain):
                    if kind == "addc":
                        expr = f"{expr} - {abs(int(arg))}"
                    elif kind == "adds":
                        expr = f"{expr} - ({arg[1]})"
                    elif kind == "mulc" and abs(int(arg)) > 1:
                        expr = f"floor(({expr})/{abs(int(arg))})"
                    elif kind == "mult":
                        expr = f"floor(sqrt(Max({expr} - 1, 1)))"
                    elif kind == "addt":
                        expr = f"floor(({expr})/2)"
                    expr = f"Max({expr}, 1)"
                found_exprs.append(_canonical_expr_str(expr))

            def _invert(bound: int, chain) -> int:
                b = bound
                for kind, arg in reversed(chain):
                    if kind == "addc":
                        b = b - abs(int(arg))
                    elif kind == "adds":
                        b = b - arg[0]
                    elif kind == "mulc":
                        c = abs(int(arg))
                        b = b // c if c > 1 else b
                    elif kind == "mult":
                        b = int(_math.isqrt(max(b - 1, 1)))
                    elif kind == "addt":
                        b = b // 2
                    b = max(b, 1)
                return b

            _INT_ARITH = {
                torch.ops.aten.add.Tensor: "add",
                torch.ops.aten.sub.Tensor: "add",   # same inversion class
                torch.ops.aten.mul.Tensor: "mul",
            }
            _VALUE_PRESERVING = {
                torch.ops.prims.convert_element_type.default,
            }
            _STATIC_PASSTHROUGH = {
                torch.ops.aten.view.default,
                torch.ops.aten.reshape.default,
                torch.ops.aten.expand.default,
                torch.ops.aten.unsqueeze.default,
                torch.ops.aten.clone.default,
                torch.ops.prims.convert_element_type.default,
            }

            def _static_max(m, depth=0):
                # Max value of an operand computed only from iota, constants
                # and sizes, as (value at the captured sizes, expression over
                # the symbols or None when constant), else None. Inductor's
                # split scatter indexes P*N rows with idx + (iota & (P-1)) * N:
                # idx is bounded by N = rows - (P-1)*N, not rows // 2. On a
                # symbolic graph N is a SymInt (a placeholder or sym_size).
                if isinstance(m, torch.fx.Node):
                    val = m.meta.get("val")
                    if isinstance(val, torch.SymInt):
                        value = _concrete(val)
                        return (value, _sym_expr_str(val)) if value >= 0 else None
                elif isinstance(m, torch.SymInt):
                    value = _concrete(m)
                    return (value, _sym_expr_str(m)) if value >= 0 else None
                else:
                    return (int(m), None) if isinstance(m, int) and m >= 0 else None
                if m.op != "call_function" or depth > 8:
                    return None

                def combine(kind, x, y):
                    value = {"+": x[0] + y[0], "*": x[0] * y[0],
                             "Max": max(x[0], y[0]), "Min": min(x[0], y[0])}[kind]
                    if x[1] is None and y[1] is None:
                        return value, None
                    ex, ey = x[1] or str(x[0]), y[1] or str(y[0])
                    return value, (f"{kind}({ex}, {ey})" if kind in ("Max", "Min")
                                   else f"({ex}) {kind} ({ey})")

                t = m.target
                if t == torch.ops.prims.iota.default:
                    parts = [_static_max(v, depth + 1) for v in
                             (m.args[0], m.kwargs.get("start", 0), m.kwargs.get("step", 1))]
                    if any(p is None for p in parts):
                        return None
                    length, start, step = parts
                    last = combine("Max", combine("+", length, (-1, None)), (0, None))
                    return combine("+", start, combine("*", last, step))
                if t == torch.ops.aten.full.default and len(m.args) > 1:
                    return _static_max(m.args[1], depth + 1)
                if t == torch.ops.aten.bitwise_and.Scalar:
                    mask = m.args[1]
                    if isinstance(mask, int) and mask >= 0:
                        inner = _static_max(m.args[0], depth + 1)
                        return (mask, None) if inner is None else combine("Min", (mask, None), inner)
                    return None
                if t in (torch.ops.aten.mul.Tensor, torch.ops.aten.add.Tensor):
                    a = _static_max(m.args[0], depth + 1)
                    b = _static_max(m.args[1], depth + 1)
                    if a is None or b is None:
                        return None
                    return combine("*" if t == torch.ops.aten.mul.Tensor else "+", a, b)
                if t in _STATIC_PASSTHROUGH and m.args:
                    return _static_max(m.args[0], depth + 1)
                return None

            frontier = [(start_node, ())]
            for _hop in range(max_hops):
                next_frontier = []
                for n, chain in frontier:
                    for user in n.users:
                        if user.op != "call_function":
                            continue
                        target = user.target

                        if target == torch.ops.aten.embedding.default:
                            # only when n is the INDICES arg (args[1])
                            if len(user.args) > 1 and user.args[1] is n:
                                weight_arg = user.args[0] if user.args else None
                                if weight_arg and hasattr(weight_arg, "meta"):
                                    val = weight_arg.meta.get("val")
                                    if isinstance(val, torch.Tensor) and len(val.shape) > 0:
                                        _found(val.shape[0], chain)
                                        continue

                        if (target == torch.ops.aten.embedding_dense_backward.default
                                and len(user.args) > 2 and user.args[1] is n
                                and isinstance(user.args[2], int)):
                            _found(int(user.args[2]), chain)
                            continue

                        # The masked variants take (self, mask, indices, ...).
                        indices_pos = (
                            2 if target in (
                                torch.ops.aten._unsafe_masked_index.default,
                                torch.ops.aten._unsafe_masked_index_put_accumulate.default,
                            ) else 1
                        )
                        if (target in (torch.ops.aten.index.Tensor,
                                       torch.ops.aten.index_put.default,
                                       torch.ops.aten.index_put_.default,
                                       torch.ops.aten._unsafe_index.Tensor,
                                       torch.ops.aten._unsafe_index_put.default,
                                       torch.ops.aten._unsafe_masked_index.default,
                                       torch.ops.aten._unsafe_masked_index_put_accumulate.default)
                                and len(user.args) > indices_pos):
                            # indices list position maps to DIM, INCLUDING
                            # None slots (index_put([None, None, i, j]):
                            # i indexes dim 2, j dim 3 — Yitu: bounding j
                            # by shape[0]=32 against dim3 size 1 asserted).
                            # index_put_ (in-place) shares the schema; both
                            # take (self, indices_list, values, ...).
                            target_shape = _node_shape(user.args[0])
                            indices = user.args[indices_pos]
                            if target_shape and isinstance(indices, (list, tuple)):
                                for dim, index_node in enumerate(indices):
                                    if index_node is n and dim < len(target_shape):
                                        _found(target_shape[dim], chain)

                        if target == torch.ops.aten.gather.default:
                            if user.args and user.args[0] is n:
                                # n is gather's DATA source: values flow on.
                                next_frontier.append((user, chain))
                                continue

                        if target in index_consumers:
                            target_arg_idx, dim_arg_idx = index_consumers[target]
                            pos = index_arg_pos[target]
                            if len(user.args) > max(target_arg_idx, pos) and user.args[pos] is n:
                                target_node = user.args[target_arg_idx]
                                target_shape = _node_shape(target_node)
                                if target_shape and target_node is not n:
                                    if dim_arg_idx is not None and len(user.args) > dim_arg_idx:
                                        dim = user.args[dim_arg_idx]
                                        if isinstance(dim, int) and dim < len(target_shape):
                                            _found(target_shape[dim], chain)
                                    else:
                                        _found(target_shape[0], chain)

                        if (target == torch.ops.aten._to_copy.default
                                and isinstance(user.kwargs.get("dtype"), torch.dtype)
                                and user.kwargs["dtype"].is_floating_point
                                and user.kwargs["dtype"].itemsize < 4):
                            # fp16/bf16 round large ints up (4099 -> 4100 in
                            # fp16), so a value below the bound can land on it.
                            continue
                        if target in passthrough_ops or target in _VALUE_PRESERVING:
                            next_frontier.append((user, chain))
                        elif target in _INT_ARITH:
                            kind = _INT_ARITH[target]
                            other = None
                            for a in user.args[:2]:
                                if a is not n:
                                    other = a
                            static = (_static_max(other)
                                      if kind == "add" and not isinstance(other, (int, float))
                                      else None)
                            if isinstance(other, (int, float)):
                                next_frontier.append(
                                    (user, chain + ((kind + "c", other),)))
                            elif static is not None and static[1] is None:
                                next_frontier.append(
                                    (user, chain + (("addc", static[0]),)))
                            elif static is not None:
                                next_frontier.append(
                                    (user, chain + (("adds", static),)))
                            else:
                                next_frontier.append(
                                    (user, chain + ((kind + "t", None),)))
                # unbind/split -> getitem -> cat/stack fan-out and fan-in reach a node along many paths;
                # identical (node, chain) entries give identical bounds.
                frontier = list(dict.fromkeys(next_frontier))
                if not frontier:
                    break
            if not found:
                return None, None
            if not symbolic[0]:
                return min(found), None
            exprs = sorted(set(found_exprs))
            return min(found), (exprs[0] if len(exprs) == 1
                                else f"Min({', '.join(exprs)})")

        if dtype == "torch.int64" and _masked_to_index_range(node, passthrough_ops):
            bounds[name] = _ANY_INDEX
            continue
        bound, bound_expr = _find_bound(node)
        if bound_expr is not None and exprs_out is not None:
            exprs_out[name] = bound_expr
        if bound is not None:
            if is_float:
                # FLOAT placeholder whose VALUES flow (via convert chains)
                # into index consumption — OPT: position ids derive from a
                # float attention mask, (mask - 1).to(int64) + 2 indexes a
                # 2050-row table. randn would go negative/OOB; generate
                # bounded non-negative values instead.
                info.setdefault("gen", {"kind": "index", "low": 0,
                                        "high": bound})
            bounds[name] = bound

    return bounds


def infer_sorted_inputs_from_gm(gm: Any, placeholder_info: dict[str, dict]) -> None:
    """Attach a sorted generator to float placeholders used as bucketize
    boundaries or searchsorted's sorted sequence. Unsorted random boundaries
    send most values to a few buckets, so a downstream index_put(accumulate)
    serializes on atomics the model never contends on."""
    import torch

    sorted_arg = {
        torch.ops.aten.bucketize.Tensor: 1,
        torch.ops.aten.searchsorted.Tensor: 0,
        torch.ops.aten.searchsorted.Scalar: 0,
    }
    views = {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.contiguous.default,
        torch.ops.aten.clone.default,
        torch.ops.prims.convert_element_type.default,
    }
    for node in gm.graph.nodes:
        if node.op != "placeholder":
            continue
        info = placeholder_info.get(node.name)
        dtype = (info or {}).get("dtype", "")
        if info is None or not ("float" in dtype or "bfloat" in dtype):
            continue
        frontier = [node]
        for n in frontier:
            for user in n.users:
                if user.op != "call_function":
                    continue
                pos = sorted_arg.get(user.target)
                if pos is not None and len(user.args) > pos and user.args[pos] is n:
                    info.setdefault("gen", {"kind": "sorted"})
                elif user.target in views and user.args and user.args[0] is n:
                    frontier.append(user)


def infer_permutation_indices_from_gm(
    gm: Any,
    placeholder_info: dict[str, dict],
    exprs_out: dict[str, str] | None = None,
) -> dict[str, int]:
    """Find integer placeholders that must be valid permutations.

    Returns {name: size at the captured sizes}; `exprs_out` receives the size
    as an expression when it is symbolic."""
    import torch

    permutation_sizes = {}

    def _dim(x):
        """(hint, expr) of a size that is an int, a SymInt, or a node whose
        value is one; (None, None) otherwise."""
        if hasattr(x, "meta"):
            x = x.meta.get("val")
        if isinstance(x, int):
            return x, None
        if isinstance(x, torch.SymInt):
            hint = getattr(x.node, "hint", None)
            return (None if hint is None else int(hint)), _sym_expr_str(x)
        return None, None

    def _record(name, target_dim, iota_len):
        (t_hint, t_expr), (i_hint, i_expr) = _dim(target_dim), _dim(iota_len)
        if t_hint is None or t_hint != i_hint:
            return
        if t_expr is not None and i_expr is not None and t_expr != i_expr:
            return
        permutation_sizes[name] = i_hint
        expr = i_expr or t_expr
        if expr is not None and exprs_out is not None:
            exprs_out[name] = expr
    ph_nodes = {n.name: n for n in gm.graph.nodes if n.op == "placeholder"}

    def _shape_from_alloc(n):
        if n.op != "call_function":
            return None
        if n.target not in {
            torch.ops.aten.empty.memory_format,
            torch.ops.aten.full.default,
        }:
            return None
        if not n.args:
            return None
        shape_arg = n.args[0]
        # Canonical graphs lift alloc shapes to _shape_param placeholder
        # NODES — resolve via meta['val'] (gpt-oss MoE: empty(_shape_param)
        # blinded the permutation detection; the scatter ordering indices
        # then generated as random Index -> duplicate positions -> assert).
        if not isinstance(shape_arg, (list, tuple)) and hasattr(shape_arg, "meta"):
            mv = shape_arg.meta.get("val")
            if isinstance(mv, (list, tuple)):
                shape_arg = mv
        if not isinstance(shape_arg, (list, tuple)):
            return None
        return list(shape_arg)

    iota_passthrough_ops = {
        torch.ops.aten.reshape.default,
        torch.ops.aten.view.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
    }

    def _iota_size(n, max_hops=4):
        if n.op != "call_function":
            return None
        if n.target != torch.ops.prims.iota.default:
            if max_hops > 0 and n.target in iota_passthrough_ops and n.args:
                return _iota_size(n.args[0], max_hops - 1)
            return None
        if not n.args:
            return None
        return n.args[0]

    for name, node in ph_nodes.items():
        info = placeholder_info.get(name, {})
        dtype = info.get("dtype", "")
        if "int" not in dtype:
            continue
        for user in node.users:
            if user.op != "call_function" or user.target != torch.ops.aten.index_put.default:
                continue
            if len(user.args) < 3:
                continue
            indices = user.args[1]
            if not isinstance(indices, (list, tuple)) or node not in indices:
                continue
            target_shape = _shape_from_alloc(user.args[0])
            iota_size = _iota_size(user.args[2])
            if target_shape and iota_size is not None:
                _record(name, target_shape[0], iota_size)

        for user in node.users:
            if user.op != "call_function" or user.target != torch.ops.aten.scatter.src:
                continue
            if len(user.args) < 4 or user.args[2] is not node:
                continue
            target_shape = _shape_from_alloc(user.args[0])
            iota_size = _iota_size(user.args[3])
            dim = user.args[1]
            if target_shape and iota_size is not None and isinstance(dim, int):
                if dim < 0:
                    dim += len(target_shape)
                if 0 <= dim < len(target_shape):
                    _record(name, target_shape[dim], iota_size)
    return permutation_sizes


def _tensor_spec_from_value(
    name: str,
    value: Any,
    *,
    gen_override: dict[str, Any] | None = None,
    include_exact: bool = False,
) -> dict[str, Any]:
    import torch

    dtype_name = _dtype_name(value.dtype)
    shape = [_concrete_int(dim) for dim in value.shape]
    generator = gen_override or _default_generator_for_dtype(dtype_name, shape)
    spec = {
        "kind": "tensor",
        "name": name,
        "shape": shape,
        "dtype": dtype_name,
        "stride": [_concrete_int(dim) for dim in value.stride()],
        "device": "cuda" if str(value.device).startswith("cuda") else str(value.device),
        "storage_offset": _concrete_int(value.storage_offset(), default=0),
        "generator": generator,
    }
    # Preserve the producer allocation, not just the minimum span implied by
    # shape/stride/offset. Enlarged backing storage affects legal downstream
    # views, locality, and mutation/alias behavior.
    storage_nbytes = value.untyped_storage().nbytes()
    if isinstance(storage_nbytes, torch.SymFloat):
        _raise_unsupported_symfloat("tensor storage capacity")
    if isinstance(storage_nbytes, torch.SymInt):
        hint = getattr(storage_nbytes.node, "hint", None)
        if hint is not None:
            spec["storage_nbytes"] = int(hint)
        expr = _sym_expr_str(storage_nbytes)
        if expr is not None:
            spec["storage_nbytes_expr"] = expr
        if hint is None and expr is None:
            if getattr(storage_nbytes.node.expr, "is_Integer", False):
                spec["storage_nbytes"] = int(storage_nbytes.node.expr)
            else:
                raise ValueError(
                    f"tensor {name!r} has an unresolved symbolic storage "
                    "capacity")
    else:
        spec["storage_nbytes"] = int(storage_nbytes)
    # Symbolic shape/stride from the LIVE SymNodes (dynamic capture): the
    # exact exprs, recorded the same way as region capture so the sidecar
    # stride is '64*s0*s53', not a hint int or a regex-mangled number. None
    # for static tensors. compact_from_spec overlays these into the entry.
    symbolic = _symbolic_block_from_value(value)
    if symbolic:
        spec["symbolic"] = symbolic
    if generator.get("kind") in {"index", "permutation", "runs", *JAGGED_KINDS}:
        spec["gen"] = generator
        spec["constraint_source"] = "graph_inference" if gen_override else "dtype_shape_default"
    exact = _exact_tensor_payload(value) if include_exact else None
    if exact is not None:
        spec.update(exact)
    else:
        spec["exact"] = False
        if include_exact and _is_integer_or_bool_dtype_name(dtype_name):
            spec["requires_exact"] = True
    return spec


def _is_fake_or_meta_tensor(value: Any) -> bool:
    if getattr(value, "is_meta", False):
        return True
    try:
        from torch._subclasses.fake_tensor import FakeTensor

        if isinstance(value, FakeTensor):
            return True
    except Exception:
        pass
    return "fake_tensor" in type(value).__module__


def _exact_tensor_payload(value: Any, *, max_numel: int = 4096) -> dict[str, Any] | None:
    if _is_fake_or_meta_tensor(value):
        return None
    dtype_name = _dtype_name(value.dtype)
    if value.numel() > max_numel:
        return None
    if not (
        dtype_name == "bool"
        or dtype_name.startswith("int")
        or dtype_name.startswith("uint")
        or value.numel() <= 16
    ):
        return None
    try:
        detached = value.detach().cpu().contiguous()
    except Exception:
        return None
    return {
        "exact": True,
        "data": detached.reshape(-1).tolist(),
    }


def _scalar_spec_from_value(name: str, value: Any) -> dict[str, Any]:
    import torch

    if isinstance(value, torch.Generator):
        device = value.device
        return {
            "kind": "generator",
            "name": name,
            "device_type": device.type,
            "device_index": device.index or 0,
        }
    if isinstance(value, torch.SymFloat):
        spec = {
            "kind": "symfloat",
            "name": name,
            "value": _symfloat_observed_value(value),
            "dtype": _symfloat_replay_dtype(),
        }
        expr = _sym_expr_str(value)
        if expr is not None:
            spec["expr"] = expr
        return spec
    if isinstance(value, torch.SymInt):
        spec = {"kind": "symint", "name": name, "value": _concrete_int(value)}
        # Keep the exact expr for a live symint input ('s53', 's0*s53') so the
        # sidecar can rebind, same as the region path's ['I', hint, expr].
        # None for a constant-valued symint (the hint already captures it).
        expr = _sym_expr_str(value)
        if expr is not None:
            spec["expr"] = expr
        return spec
    if isinstance(value, (int, float, bool)):
        return {"kind": "scalar", "name": name, "value": value}
    return {"kind": "scalar", "name": name, "value": 1}


def _index_gen_for_placeholder(bound: int, value: Any, observed: dict | None):
    """Index generator for an integer placeholder: ``runs`` when the observed
    real values are run-structured (input_codec.index_gen_from_observed),
    else uniform ids in [0, bound). Float placeholders feeding index math
    keep the uniform spec."""
    from input_codec import index_gen_from_observed

    if value.dtype.is_floating_point or _dtype_name(value.dtype) == "bool":
        return {"kind": "index", "low": 0, "high": bound}
    return index_gen_from_observed(bound, observed)


def graph_constraints_from_gm(
    gm: Any,
    *,
    index_bounds: dict[str, int] | None = None,
    index_bound_exprs: dict[str, str] | None = None,
    permutation_indices: dict[str, int] | None = None,
    permutation_exprs: dict[str, str] | None = None,
    observed_stats: dict[str, dict] | None = None,
    jagged_specs: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Extract replay constraints from an FX GraphModule.

    The exporter writes this next to full_graph_*.py so newly added model
    graphs do not depend solely on parsing print_readable annotations.

    Bound hierarchy (settled 2026-06-10):
      1. graph_inference: known consumer patterns (embedding, gather, scatter)
      2. observed: fallback from real execution stats (high = observed.max + 1)
      3. default_unobserved: ONLY when observation was impossible (should not
         occur for new captures)
    """
    import torch

    index_bounds = index_bounds or {}
    permutation_indices = permutation_indices or {}
    observed_stats = observed_stats or {}
    jagged_specs = jagged_specs or {}
    inputs = []
    outputs = []
    tensor_attrs = {}
    for node in gm.graph.nodes:
        value = (node.meta or {}).get("val")
        if node.op == "placeholder":
            if torch.is_tensor(value):
                gen_override = None
                constraint_source = None
                if node.name in jagged_specs:
                    gen_override = jagged_specs[node.name]
                    constraint_source = "jagged_inputs"
                elif node.name in permutation_indices:
                    gen_override = {
                        "kind": "permutation",
                        "size": int(permutation_indices[node.name]),
                    }
                    if (permutation_exprs or {}).get(node.name):
                        gen_override["size_expr"] = permutation_exprs[node.name]
                    constraint_source = "graph_inference"
                elif node.name in index_bounds:
                    # Same rule as region capture, so region and full-graph
                    # benchmarks feed this input the same id distribution.
                    gen_override = _index_gen_for_placeholder(
                        int(index_bounds[node.name]), value,
                        observed_stats.get(node.name))
                    if (index_bound_exprs or {}).get(node.name):
                        gen_override["high_expr"] = index_bound_exprs[node.name]
                    constraint_source = "graph_inference"
                elif node.name in observed_stats:
                    # Observed-value fallback: use observed max + 1 as bound
                    obs = observed_stats[node.name]
                    dtype_name = _dtype_name(value.dtype)
                    if _is_integer_or_bool_dtype_name(dtype_name):
                        gen_override = _index_gen_for_placeholder(
                            int(obs["max"]) + 1, value, obs)
                        constraint_source = "observed"
                else:
                    # No inference bound and no observation
                    dtype_name = _dtype_name(value.dtype)
                    if _is_integer_or_bool_dtype_name(dtype_name):
                        constraint_source = "default_unobserved"

                spec = _tensor_spec_from_value(
                    node.name,
                    value,
                    gen_override=gen_override,
                )
                # Override constraint_source with the hierarchy decision
                if constraint_source is not None:
                    spec["constraint_source"] = constraint_source
                # Attach observed stats alongside (regardless of which source won)
                if node.name in observed_stats:
                    spec["observed"] = observed_stats[node.name]
                    # Note potential permutation: n_unique == numel on 1-D int tensor
                    obs = observed_stats[node.name]
                    shape = spec.get("shape", [])
                    if (
                        len(shape) == 1
                        and shape[0] > 0
                        and obs.get("n_unique") == shape[0]
                        and _is_integer_or_bool_dtype_name(spec.get("dtype", ""))
                        and spec.get("dtype", "") != "bool"
                    ):
                        spec["maybe_permutation"] = True
                inputs.append(spec)
            else:
                inputs.append(_scalar_spec_from_value(node.name, value))
        elif node.op == "get_attr":
            attr_value = _fetch_attr(gm, node.target)
            if torch.is_tensor(attr_value):
                tensor_attrs[str(node.target)] = _tensor_spec_from_value(
                    str(node.target),
                    attr_value,
                    include_exact=True,
                )
        elif node.op == "output":
            for idx, leaf in enumerate(_iter_tree_leaves(node.args)):
                if isinstance(leaf, torch.fx.Node):
                    leaf_value = (leaf.meta or {}).get("val")
                    if torch.is_tensor(leaf_value):
                        outputs.append(_tensor_spec_from_value(f"output_{idx}", leaf_value))
                    elif leaf_value is not None:
                        outputs.append(_scalar_spec_from_value(f"output_{idx}", leaf_value))

    payload = {
        "schema_version": 1,
        "inputs": inputs,
        "outputs": outputs,
        "tensor_attrs": tensor_attrs,
    }
    # Dynamic shapes: the graph-level symbol table + guards from the live
    # ShapeEnv, so the sidecar's symbolic shape/stride exprs can be evaluated
    # at the hint (or any valid binding) by a consumer. None for static.
    shape_env_block = _harvest_shape_env(_shape_env_from_gm(gm))
    if shape_env_block is not None:
        shape_env_block = _bind_input_unbacked_symbols(gm, shape_env_block)
    if shape_env_block is not None:
        payload["symbols"] = shape_env_block["symbols"]
        payload["guards"] = shape_env_block["guards"]
        payload["captured_dynamic"] = True
    storage_groups = _placeholder_storage_groups(gm)
    if storage_groups:
        # Inputs that are VIEWS OF ONE STORAGE (packed-qkv saved views in
        # backward graphs etc). Regenerating them as independent storages
        # changes footprint/locality and is wrong under mutation — replay
        # must allocate one buffer per group and as_strided each member.
        # Detectable ONLY at capture (live fake vals share a storage; any
        # later retrace re-fabricates inputs and the identity is gone).
        payload["storage_groups"] = storage_groups
        by_name = {spec.get("name"): spec for spec in inputs}
        for group, names in enumerate(storage_groups):
            members = []
            for name in names:
                spec = by_name.get(name)
                if spec is None:
                    raise ValueError(
                        f"storage group {group} references unknown input "
                        f"{name!r}")
                spec["alias_group"] = group
                members.append(spec)
            capacity_contracts = {
                (
                    spec.get("storage_nbytes"),
                    spec.get("storage_nbytes_expr"),
                )
                for spec in members
            }
            if (len(capacity_contracts) != 1
                    or next(iter(capacity_contracts)) == (None, None)):
                raise ValueError(
                    f"storage group {group} has inconsistent captured "
                    "capacities")
    return payload


def _source_symbol_observations(source_specs):
    """Independent symbol values recorded by a runnable's InputWriter."""
    observed = {}
    for spec in source_specs:
        values = list((spec.get("_symbol_bindings") or {}).items())
        if spec.get("symbolic_storage_offset"):
            values.append((spec["symbolic_storage_offset"], spec.get("storage_offset")))
        if spec.get("kind") == "symint" and spec.get("symbolic_expr"):
            values.append((spec["symbolic_expr"], spec.get("value", spec.get("hint"))))
        for symbolic_key, concrete_key in (
            ("symbolic_dims", "shape"), ("symbolic_stride_dims", "stride"),
        ):
            concrete = spec.get(concrete_key) or []
            for entry in spec.get(symbolic_key, []):
                dim = int(entry["dim"])
                if dim < len(concrete):
                    expression_key = "symbol" if symbolic_key == "symbolic_dims" else "expr"
                    values.append((entry[expression_key], concrete[dim]))
        for expression, value in values:
            if not str(expression).isidentifier() or not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if observed.setdefault(expression, value) != value:
                raise ValueError(f"reader inputs disagree on observed symbol {expression!r}")
    return observed


def _reconcile_source_symbols(payload, source_specs, gm):
    """Use source symbol names consistently in retained graphs and sidecars."""
    import sympy
    from input_codec import _sympify_expr

    shape_env = _shape_env_from_gm(gm)
    replacements = getattr(shape_env, "replacements", {}) or {}
    replaced = {str(symbol) for symbol in replacements}
    if payload.get("symbols") and replaced:
        symbol_definitions = payload["symbols"]
        payload["symbols"] = {name: definition for name, definition in payload["symbols"].items()
                              if name not in replaced}
        canonical_replacements = {_sympify_expr(str(symbol), symbol_definitions): _sympify_expr(str(value), symbol_definitions)
                                  for symbol, value in replacements.items()}
        guards = []
        for guard in payload.get("guards", []):
            expression = _sympify_expr(guard, symbol_definitions).subs(canonical_replacements)
            if expression is True or expression is sympy.true:
                continue
            if expression is False or expression is sympy.false:
                raise ValueError("symbol replacements contradict a captured guard")
            guards.append(str(expression))
        payload["guards"] = guards
    pairs = []
    for generated, source in zip(payload["inputs"], source_specs):
        if generated.get("expr") and source.get("symbolic_expr"):
            pairs.append((generated["expr"], source["symbolic_expr"]))
        symbolic = generated.get("symbolic") or {}
        if symbolic.get("offset_expr") and source.get("symbolic_storage_offset"):
            pairs.append((symbolic["offset_expr"], source["symbolic_storage_offset"]))
        for source_key, generated_key, concrete_key in (
            ("symbolic_dims", "shape_exprs", "shape"),
            ("symbolic_stride_dims", "stride_exprs", "stride"),
        ):
            expressions = symbolic.get(generated_key) or []
            concrete = generated.get(concrete_key) or []
            for entry in source.get(source_key, []):
                dim = int(entry["dim"])
                expression = expressions[dim] if dim < len(expressions) else None
                if expression is None and concrete_key == "shape" and dim < len(concrete):
                    expression = concrete[dim]
                if expression is not None:
                    expression_key = "symbol" if source_key == "symbolic_dims" else "expr"
                    pairs.append((expression, entry[expression_key]))
    input_symbols = set().union(*(_sympify_expr(str(source)).free_symbols for _, source in pairs))
    for generated, source in zip(payload["inputs"], source_specs):
        capacity = source.get("storage_nbytes_expr")
        if capacity and generated.get("storage_nbytes_expr") and not _sympify_expr(capacity).free_symbols <= input_symbols:
            pairs.append((generated["storage_nbytes_expr"], capacity))
    renames = {}
    source_symbols = {}
    source_guards = []
    observations = _source_symbol_observations(source_specs)
    pairs.sort(key=lambda pair: (
        isinstance(_sympify_expr(str(pair[1])), sympy.Symbol)
        and not isinstance(_sympify_expr(str(pair[0])), sympy.Symbol),
        len(_sympify_expr(str(pair[1])).free_symbols),
    ))
    for generated, source in pairs:
        target = _sympify_expr(str(source))
        traced = _sympify_expr(re.sub(
            r"\b\w+\b", lambda match: renames.get(match[0], match[0]), str(generated)))
        if traced == target:
            for symbol in _sympify_expr(str(generated)).free_symbols:
                renames.setdefault(symbol.name, symbol.name)
            continue
        wilds = {symbol: sympy.Wild(symbol.name, properties=[lambda value: isinstance(value, sympy.Symbol)])
                 for symbol in target.free_symbols if symbol.name not in renames.values()}
        known = set(renames.values())
        already_named_root = (isinstance(target, sympy.Symbol) and target.name not in known
                              and all(symbol.name in renames for symbol in _sympify_expr(str(generated)).free_symbols))
        matched = None if already_named_root else traced.match(target.xreplace(wilds))
        if matched is None:
            if not traced.free_symbols:
                for symbol in target.free_symbols:
                    if symbol.name not in known:
                        source_symbols[symbol.name] = {"kind": "symint", "unbacked": False,
                                                       "hint": observations.get(symbol.name), "range": [None, None]}
                source_guards.append(f"Eq({target}, {traced})")
                continue
            if all(symbol.name in known for symbol in traced.free_symbols) and (
                isinstance(target, sympy.Symbol) or all(symbol.name in known for symbol in target.free_symbols)
            ):
                if isinstance(target, sympy.Symbol) and target.name not in known:
                    source_symbols[target.name] = {
                        "kind": "symint", "unbacked": False,
                        "hint": observations.get(target.name), "range": [None, None],
                    }
                source_guards.append(f"Eq({target}, {traced})")
                continue
            raise ValueError(f"cannot reconcile traced symbol expression {generated!r} with source {source!r}")
        for symbol, wild in wilds.items():
            value = matched.get(wild)
            if value is None:
                continue
            previous = renames.setdefault(str(value), symbol.name)
            if previous != symbol.name:
                raise ValueError("source and traced symbolic inputs disagree")
    def rename(value, expression=False):
        if isinstance(value, str):
            if expression:
                return re.sub(r"\b\w+\b", lambda match: renames.get(match[0], match[0]), value)
            return value
        if isinstance(value, list):
            return [rename(item, expression) for item in value]
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key == "symbols":
                    result[key] = {renames.get(name, name): rename(definition)
                                   for name, definition in item.items()}
                else:
                    is_expression = isinstance(key, str) and (key in {"expr", "symbol", "shape", "stride", "guards"} or key.endswith(("_expr", "_exprs")))
                    result[key] = rename(item, is_expression)
            return result
        return value

    payload = rename(payload) if renames else payload
    if source_symbols:
        payload["symbols"] = {**payload.get("symbols", {}), **source_symbols}
    if source_guards:
        payload["guards"] = [*payload.get("guards", []), *source_guards]
    saved_contract = (gm.meta or {}).get("better_benchmark_saved_symbol_contract")
    if saved_contract:
        payload["symbols"] = {**payload.get("symbols", {}), **saved_contract["symbols"]}
        payload["guards"] = list(dict.fromkeys([*payload.get("guards", []), *saved_contract["guards"]]))
    for spec in source_specs:
        capacity = spec.get("storage_nbytes_expr")
        if capacity:
            for symbol in _sympify_expr(capacity).free_symbols:
                if symbol.name not in payload.get("symbols", {}):
                    observed = observations.get(symbol.name)
                    definition = {"kind": "symint", "unbacked": observed is None, "range": [None, None]}
                    if observed is not None:
                        definition["hint"] = observed
                    payload.setdefault("symbols", {})[symbol.name] = definition
    recorded_observations = (gm.meta or {}).get("better_benchmark_source_symbol_observations")
    if recorded_observations is None:
        recorded_observations = observations if (gm.meta or {}).get("better_benchmark_reader_inputs_observed") else {}
    for name, value in recorded_observations.items():
        definition = payload.get("symbols", {}).get(name)
        if definition is not None:
            key = "observed_value" if definition.get("unbacked") else "hint"
            definition[key] = value
    return payload


def _merge_source_input_constraints(
    generated: list[dict[str, Any]],
    source: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    if len(generated) != len(source):
        raise ValueError(
            "source input count does not match captured graph placeholders: "
            f"{len(source)} != {len(generated)}"
        )

    merged = []
    captured_dynamic = False
    for index, (generated_spec, source_spec) in enumerate(zip(generated, source)):
        fake_generator = (
            generated_spec.get("kind") == "scalar"
            and source_spec.get("kind") == "generator"
        )
        specialized_float = generated_spec.get("kind") == "scalar" and source_spec.get("kind") == "symfloat"
        if generated_spec.get("kind") != source_spec.get("kind") and not (fake_generator or specialized_float):
            raise ValueError(
                f"source input kind does not match captured placeholder {index}"
            )
        spec = dict(generated_spec)
        if fake_generator:
            spec.pop("value", None)
            spec["kind"] = "generator"
        if specialized_float:
            spec["kind"] = "symfloat"
        if spec.get("kind") == "symfloat" and source_spec.get("dtype") is not None:
            spec["dtype"] = source_spec["dtype"]
        if spec.get("kind") in {"scalar", "symint", "symfloat"} and "value" in source_spec:
            spec["value"] = source_spec["value"]
        if spec.get("kind") in {"symint", "symfloat"} and not spec.get("expr") and source_spec.get("symbolic_expr"):
            spec["expr"] = source_spec["symbolic_expr"]
        if spec.get("kind") == "generator":
            spec["device_type"] = source_spec.get("device_type", "cpu")
            spec["device_index"] = int(source_spec.get("device_index", 0))
        for key in ("shape", "stride", "device", "storage_offset", "alias_group", "storage_nbytes"):
            if source_spec.get(key) is not None:
                spec[key] = source_spec[key]
        if source_spec.get("storage_nbytes") is not None and "storage_nbytes_expr" not in source_spec:
            if spec.get("storage_nbytes_expr") is not None:
                spec["storage_nbytes_expr"] = f"Max({spec['storage_nbytes_expr']}, {source_spec['storage_nbytes']})"
        for key in (
            "symbolic_expr",
            "symbolic_dims",
            "symbolic_stride_dims",
            "symbolic_storage_offset",
            "storage_nbytes_expr",
        ):
            if key in source_spec:
                spec[key] = source_spec[key]
                captured_dynamic = True
        symbolic = dict(spec.get("symbolic") or {})
        for source_key, target_key, layout_key in (
            ("symbolic_dims", "shape_exprs", "shape"),
            ("symbolic_stride_dims", "stride_exprs", "stride"),
        ):
            entries = source_spec.get(source_key) or []
            if not entries:
                continue
            expressions = list(symbolic.get(target_key) or [None] * len(spec[layout_key]))
            expression_key = "symbol" if source_key == "symbolic_dims" else "expr"
            for entry in entries:
                expressions[int(entry["dim"])] = entry[expression_key]
            symbolic[target_key] = expressions
        if source_spec.get("symbolic_storage_offset") is not None:
            symbolic["offset_expr"] = source_spec["symbolic_storage_offset"]
        if symbolic:
            spec["symbolic"] = symbolic
        merged.append(spec)
    return merged, captured_dynamic


def _placeholder_storage_groups(gm: Any) -> list[list[str]]:
    """Group placeholder names whose meta vals share one untyped storage."""
    import torch

    groups: dict[int, list[str]] = {}
    for node in gm.graph.nodes:
        if node.op != "placeholder":
            continue
        val = (node.meta or {}).get("val")
        if not torch.is_tensor(val):
            continue
        try:
            storage = val.untyped_storage()
            key = int(getattr(storage, "_cdata"))
        except Exception:
            continue
        groups.setdefault(key, []).append(node.name)
    return [names for names in groups.values() if len(names) > 1]


def _fetch_attr(module: Any, target: Any) -> Any:
    value = module
    for atom in str(target).split("."):
        value = getattr(value, atom)
    return value


def _iter_tree_leaves(value: Any):
    if isinstance(value, dict):
        for item in value.values():
            yield from _iter_tree_leaves(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tree_leaves(item)
    else:
        yield value


def write_full_graph_metadata(
    graph_path: str | Path,
    gm: Any,
    *,
    extra: dict[str, Any] | None = None,
    index_bounds: dict[str, int] | None = None,
    index_bound_exprs: dict[str, str] | None = None,
    permutation_indices: dict[str, int] | None = None,
    permutation_exprs: dict[str, str] | None = None,
    observed_stats: dict[str, dict] | None = None,
    source_input_specs: list[dict[str, Any]] | None = None,
    jagged_specs: dict[str, dict] | None = None,
) -> Path:
    graph_path = Path(graph_path)
    payload = graph_constraints_from_gm(
        gm,
        index_bounds=index_bounds,
        index_bound_exprs=index_bound_exprs,
        permutation_indices=permutation_indices,
        permutation_exprs=permutation_exprs,
        observed_stats=observed_stats,
        jagged_specs=jagged_specs,
    )
    source_attrs = (gm.meta or {}).get("better_benchmark_source_tensor_attrs")
    if source_attrs is not None:
        # A fake ingest records a recreated attribute by its spec (constant generator), not by fake data.
        payload["tensor_attrs"] = {name: dict(value) if isinstance(value, dict)
                                   else _tensor_spec_from_value(name, value, include_exact=True)
                                   for name, value in source_attrs.items()}
    if source_input_specs is not None:
        payload = _reconcile_source_symbols(payload, source_input_specs, gm)
        payload["inputs"], captured_dynamic = _merge_source_input_constraints(
            payload["inputs"], source_input_specs
        )
        payload["captured_dynamic"] = captured_dynamic
        if (gm.meta or {}).get("better_benchmark_source_code") is not None:
            renamed = {}
            for spec, source_spec in zip(payload["inputs"], source_input_specs):
                if source_spec.get("name"):
                    renamed[spec["name"]] = source_spec["name"]
                    spec["name"] = source_spec["name"]
            if payload.get("storage_groups"):
                payload["storage_groups"] = [
                    [renamed.get(name, name) for name in group]
                    for group in payload["storage_groups"]
                ]
            for spec in payload["inputs"]:
                gen = spec.get("gen") or {}
                if gen.get("kind") not in JAGGED_KINDS:
                    continue
                caps = gen.get("max_len")
                refs = [gen["total"], *(caps if isinstance(caps, list) else [])]
                for ref in refs:
                    if "sym" in ref:
                        ref["sym"] = renamed.get(ref["sym"], ref["sym"])
                    elif "size" in ref:
                        ref["size"][0] = renamed.get(ref["size"][0], ref["size"][0])
        storage_groups = {}
        for spec in payload["inputs"]:
            if spec.get("alias_group") is not None:
                storage_groups.setdefault(spec["alias_group"], []).append(spec)
        if storage_groups:
            payload["storage_groups"] = []
            for group, members in enumerate(storage_groups.values()):
                for spec in members:
                    spec["alias_group"] = group
                payload["storage_groups"].append([spec["name"] for spec in members])
        else:
            payload.pop("storage_groups", None)
    payload["graph"] = graph_path.name
    if extra:
        payload.update(extra)
    # Serialize inputs/outputs/tensor_attrs in the compact shared encoding
    # (input_codec) — schema_version 2. The verbose dict-per-tensor form
    # remains the in-memory representation; loaders inflate on read.
    from input_codec import compact_from_spec

    payload["schema_version"] = 2
    for key in ("inputs", "outputs"):
        if payload.get(key):
            payload[key] = [compact_from_spec(s, include_name=True)
                            for s in payload[key]]
    if payload.get("tensor_attrs"):
        payload["tensor_attrs"] = {
            name: compact_from_spec(s)
            for name, s in payload["tensor_attrs"].items()
        }
    meta_path = graph_path.with_suffix(".meta.json")
    meta_path.write_text(_dumps_compact_entries(payload) + "\n")
    return meta_path


class _OneLine:
    """Marker: serialize this value on a single line inside indented JSON."""

    def __init__(self, value):
        self.value = value


def dumps_with_onelines(obj) -> str:
    """json.dumps(indent=2), but any _OneLine-wrapped value is emitted on a
    single line (a compact input entry exploded across 12 indented lines
    would re-create the verbosity the compact encoding exists to remove)."""
    placeholders: list[str] = []

    class _Enc(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, _OneLine):
                placeholders.append(
                    json.dumps(o.value, separators=(",", ":")))
                return f"@@ONELINE{len(placeholders) - 1}@@"
            return super().default(o)

    text = json.dumps(obj, indent=2, cls=_Enc)
    for i, body in enumerate(placeholders):
        text = text.replace(f'"@@ONELINE{i}@@"', body)
    return text


def _dumps_compact_entries(payload: dict) -> str:
    """Sidecar serializer: inputs/outputs/tensor_attrs entries one-lined."""
    marked = dict(payload)
    for key in ("inputs", "outputs"):
        if marked.get(key):
            marked[key] = [_OneLine(e) for e in marked[key]]
    if marked.get("tensor_attrs"):
        marked["tensor_attrs"] = {
            k: _OneLine(v) for k, v in marked["tensor_attrs"].items()
        }
    return dumps_with_onelines(marked)


def _split_signature_args(sig: str) -> list[str]:
    args = []
    start = 0
    in_quote = False
    quote = ""
    for i, ch in enumerate(sig):
        if ch in {"'", '"'}:
            if in_quote and ch == quote:
                in_quote = False
                quote = ""
            elif not in_quote:
                in_quote = True
                quote = ch
        elif ch == "," and not in_quote:
            part = sig[start:i].strip()
            if part:
                args.append(part)
            start = i + 1
    part = sig[start:].strip()
    if part:
        args.append(part)
    return args


def _is_int_token(tok: str) -> bool:
    """True if a rendered dim token is a plain (possibly negative) integer.
    String method, not a regex; no exceptions."""
    return tok.lstrip("-").isdigit()


def _split_dim_commas(s: str) -> list:
    """Split a rendered shape/stride body on TOP-LEVEL commas only — commas
    nested inside a symbolic dim's own call (Mod(s0, 8), Max(1, s0)) belong to
    that dim, not to the slot separator. Bracket/paren-depth aware, no regex."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def _dim_tokens(s: str | None) -> list:
    """Split a rendered shape/stride annotation into per-slot values WITHOUT
    losing symbolic information: an integer slot becomes an int, a symbolic
    slot is CANONICALIZED (_canonical_expr_str) to the same steady-state form
    the sidecar stores — so the two renderings of one expr are
    string-identical and the cross-check is plain ==. Returns [] / None for
    empty / None."""
    if s is None:
        return None
    out = []
    for tok in _split_dim_commas(s):
        tok = tok.strip()
        if not tok:
            continue
        if _is_int_token(tok):
            out.append(int(tok))
            continue
        canon = _canonical_expr_str(tok)
        # A dim expr that CONSTANT-FOLDS to an integer ('2**3' -> '8',
        # 'Mod(16, 8)' -> '0') is a concrete dim, not a symbolic one — return
        # it as an int so downstream symbolic detection doesn't treat a folded
        # constant as a live symbol.
        out.append(int(canon) if _is_int_token(canon) else canon)
    return out


def _parse_intish(value: str, *, default: int = 32) -> int:
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        pass
    sym_match = re.fullmatch(r"Sym\(([^)]*)\)", value)
    if sym_match:
        return _parse_intish(sym_match.group(1), default=default)
    if re.fullmatch(r"[A-Za-z_]\w*", value):
        return default
    match = re.search(r"-?\d+", value)
    if match:
        return int(match.group(0))
    return default


def _symbolic_dims(shape_str: str) -> list[dict[str, Any]]:
    symbols = []
    for idx, dim in enumerate(_split_dim_commas(shape_str)):
        dim = dim.strip()
        if not dim:
            continue
        try:
            int(dim)
        except ValueError:
            symbols.append({"dim": idx, "symbol": dim, "default": _parse_intish(dim)})
    return symbols


def _symbolic_stride_dims(stride_str: str | None) -> list[dict[str, Any]]:
    if stride_str is None:
        return []
    symbolic = []
    for idx, dim in enumerate(_split_dim_commas(stride_str)):
        dim = dim.strip()
        if not dim:
            continue
        try:
            int(dim)
        except ValueError:
            symbolic.append({"dim": idx, "expr": dim})
    return symbolic


def _parse_shape(shape_str: str) -> tuple[int, ...]:
    """Concrete dims of a rendered shape (symbols take _parse_intish's default);
    the exact exprs are kept separately (``_dim_tokens``)."""
    return tuple(_parse_intish(dim) for dim in _split_dim_commas(shape_str) if dim.strip())


def _parse_stride(stride_str: str | None) -> tuple[int, ...] | None:
    if stride_str is None:
        return None
    return tuple(_parse_intish(dim) for dim in _split_dim_commas(stride_str) if dim.strip())


def _parse_device(device_str: str | None) -> str | None:
    if not device_str:
        return None
    device_str = device_str.strip()
    if not device_str:
        return None
    if device_str.startswith("cuda"):
        return "cuda"
    if device_str.startswith("cpu"):
        return "cpu"
    return None


def _forward_signature(content: str) -> str | None:
    normalized = content.replace("class <lambda>", "class Repro")
    try:
        tree = ast.parse(normalized)
    except SyntaxError:
        tree = None
    if tree is not None and sum(isinstance(node, ast.ClassDef) for node in tree.body) > 1:
        content = ast.get_source_segment(normalized, _root_graph_class(tree))
    match = re.search(r"def forward\(self,?\s*(.*?)\):", content, re.DOTALL)
    return match.group(1) if match else None


def forward_takes_no_inputs(content: str) -> bool:
    sig = _forward_signature(content)
    return sig is not None and not sig.strip()


def parse_full_graph_inputs(
    content: str, symbolic_slots: bool = False,
) -> list[dict[str, Any]]:
    """Parse forward annotations into input specs.

    Examples handled:
      x: "f32[2, 3][3, 1]cuda:0"
      s0: "Sym(s0)"
      unannotated scalar parameters

    By default symbolic dims/symints get concrete stand-ins (the legacy
    hint-free loaders' contract) next to their exact exprs. With
    ``symbolic_slots`` the shape/stride slots hold the exprs themselves and a
    symint has no stand-in value: the form a symbolic re-trace consumes.
    """
    sig = _forward_signature(content)
    if sig is None or not sig.strip():
        return []

    specs = []
    for arg in _split_signature_args(sig):
        name_match = re.match(r"(\w+)", arg)
        name = name_match.group(1) if name_match else f"arg{len(specs)}"
        annotation_match = re.match(r'''\w+\s*:\s*(['"])(.*?)\1''', arg)
        if annotation_match is None:
            specs.append({"kind": "scalar", "name": name, "value": 1})
            continue

        annotation = annotation_match.group(2)
        if annotation.startswith("Sym(") and annotation.endswith(")"):
            # A live symint input. ``value`` is the concrete stand-in legacy
            # (hint-only) loaders use; a non-literal annotation also keeps
            # the EXACT expr ('s53', 's0*s53'), which wins when a symbol
            # binding is evaluated (input_codec.evaluate_spec).
            inner = annotation[len("Sym("):-1].strip()
            sym_spec: dict[str, Any] = {"kind": "symint", "name": name}
            if _is_int_token(inner):
                sym_spec["value"] = int(inner)
            else:
                sym_spec["expr"] = inner
            if not symbolic_slots:
                sym_spec["value"] = _parse_intish(annotation)
                sym_spec["symbolic_expr"] = inner
            specs.append(sym_spec)
            continue

        tensor_match = re.match(
            r"(\w+)\[([^\]]*)\](?:\[([^\]]*)\])?(.*)",
            annotation,
        )
        if tensor_match is None:
            specs.append({"kind": "scalar", "name": name, "value": 1})
            continue

        dtype_token, shape_str, stride_str, device_str = tensor_match.groups()
        if dtype_token not in _DTYPE_SHORT_NAMES:
            raise ValueError(f"unsupported full graph dtype: {dtype_token}")
        dtype_name = _DTYPE_SHORT_NAMES[dtype_token]
        # shape/stride stay concrete (symbols take _parse_intish's default);
        # the exact expr tokens go in a "symbolic" block (None where static),
        # the same structure the sidecar records from live SymNodes, so the
        # two are compared expr-to-expr.
        from input_codec import _exprs_from_slots
        shape_tokens = _dim_tokens(shape_str) or []
        stride_tokens = _dim_tokens(stride_str)
        symbolic: dict[str, Any] = {}
        sh_e = _exprs_from_slots(shape_tokens)
        if sh_e is not None:
            symbolic["shape_exprs"] = sh_e
        if stride_tokens is not None:
            st_e = _exprs_from_slots(stride_tokens)
            if st_e is not None:
                symbolic["stride_exprs"] = st_e
        if symbolic_slots:
            shape, stride = shape_tokens, stride_tokens
            gen_shape = tuple(d for d in shape if isinstance(d, int))
        else:
            shape = list(_parse_shape(shape_str))
            stride = _parse_stride(stride_str)
            stride = list(stride) if stride is not None else None
            gen_shape = tuple(shape)
        generator = _default_generator_for_dtype(dtype_name, gen_shape)
        spec = {
            "kind": "tensor",
            "name": name,
            "shape": shape,
            "dtype": dtype_name,
            "stride": stride,
            "device": _parse_device(device_str),
            # print_readable annotations don't carry storage_offset: None =
            # unknown (validator skips), never a false claim of 0 — packed
            # qkv views (offset 192/384/...) are real and sidecar-recorded.
            "storage_offset": None,
            "generator": generator,
        }
        if generator.get("kind") == "index":
            spec["gen"] = generator
            spec["constraint_source"] = "annotation_default"
        if not symbolic_slots:
            symbolic_dims = _symbolic_dims(shape_str)
            if symbolic_dims:
                spec["symbolic_dims"] = symbolic_dims
            symbolic_stride_dims = _symbolic_stride_dims(stride_str)
            if symbolic_stride_dims:
                spec["symbolic_stride_dims"] = symbolic_stride_dims
        if symbolic:
            spec["symbolic"] = symbolic
        specs.append(spec)

    return specs


def _tensor_attr_source_lines(content: str):
    try:
        tree = ast.parse(content.replace("class <lambda>", "class Repro"))
    except SyntaxError:
        return [("", line) for line in content.splitlines()]
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and any(ast.unparse(base) in {"Module", "torch.nn.Module"} for base in node.bases)]
    if not classes:
        return [("", line) for line in content.splitlines()]
    if any(isinstance(member, ast.ClassDef) for node in classes for member in node.body):
        tree = _flatten_printed_graph_classes(classes)
        content = ast.unparse(tree)
        tree = ast.parse(content)
    root = _root_graph_class(tree)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    lines = content.splitlines()
    result = []

    def collect(node, prefix, ancestors):
        result.extend((prefix, line) for line in lines[node.lineno - 1:node.end_lineno])
        for member in node.body:
            if not isinstance(member, ast.FunctionDef) or member.name != "__init__":
                continue
            for assignment in ast.walk(member):
                if not isinstance(assignment, ast.Assign) or not isinstance(assignment.value, ast.Call):
                    continue
                child = classes.get(ast.unparse(assignment.value.func))
                if child is None or child.name in ancestors:
                    continue
                for target in assignment.targets:
                    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                        collect(child, prefix + target.attr + ".", ancestors | {child.name})

    collect(root, "", {root.name})
    return result


def parse_full_graph_tensor_attrs(content: str) -> dict[str, dict[str, Any]]:
    """Find saved self._frozen_param* and self._tensor_constant* references."""
    attrs: dict[str, dict[str, Any]] = {}
    pattern = re.compile(
        r'''\w+:\s*(['"])(\w+)\[([^\]]*)\](?:\[([^\]]*)\])?(.*?)\1\s*=\s*'''
        r"self\.((?:\w+\.)*_(?:frozen_param|tensor_constant)\w*)"
    )
    for prefix, line in _tensor_attr_source_lines(content):
        match = pattern.search(line)
        if not match:
            continue
        dtype_token, shape_str, stride_str, device_str, attr_name = match.groups()[1:]
        attr_name = prefix + attr_name
        if dtype_token not in _DTYPE_SHORT_NAMES:
            raise ValueError(f"unsupported full graph dtype: {dtype_token}")
        dtype_name = _DTYPE_SHORT_NAMES[dtype_token]
        shape = _parse_shape(shape_str)
        generator = _default_generator_for_attr_dtype(dtype_name)
        attrs[attr_name] = {
            "kind": "tensor",
            "name": attr_name,
            "shape": shape,
            "dtype": dtype_name,
            "stride": _parse_stride(stride_str),
            "device": _parse_device(device_str),
            "storage_offset": 0,
            "generator": generator,
        }
        if _is_integer_or_bool_dtype_name(dtype_name):
            attrs[attr_name]["requires_exact"] = True
        if generator.get("kind") == "index":
            attrs[attr_name]["gen"] = generator
    return attrs


def full_graph_meta_path(graph_path: str | Path) -> Path:
    return Path(graph_path).with_suffix(".meta.json")


def load_full_graph_sidecar(graph_path: str | Path) -> dict[str, Any]:
    meta_path = full_graph_meta_path(graph_path)
    if not meta_path.exists():
        return {}
    sidecar = json.loads(meta_path.read_text())
    # schema v2: inputs/outputs/tensor_attrs stored in the compact shared
    # encoding (input_codec); inflate to the verbose in-memory spec dicts
    # so every downstream consumer is format-agnostic.
    if sidecar.get("schema_version", 1) >= 2:
        from input_codec import spec_from_compact

        for key in ("inputs", "outputs"):
            if sidecar.get(key):
                sidecar[key] = [spec_from_compact(e) for e in sidecar[key]]
        if sidecar.get("tensor_attrs"):
            sidecar["tensor_attrs"] = {
                name: spec_from_compact(e)
                for name, e in sidecar["tensor_attrs"].items()
            }
    _apply_sidecar_storage_groups(sidecar)
    return sidecar


def _apply_sidecar_storage_groups(sidecar: dict[str, Any]) -> None:
    """Restore alias tags from both current and legacy sidecar metadata."""
    groups = sidecar.get("storage_groups") or []
    if not groups:
        return
    if not isinstance(groups, list):
        raise ValueError("storage_groups must be a list of name lists")
    by_name = {}
    for spec in sidecar.get("inputs") or []:
        if spec.get("kind") != "tensor":
            continue
        name = spec.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"tensor input has invalid storage-group name {name!r}")
        if name in by_name:
            raise ValueError(f"duplicate tensor input name {name!r}")
        by_name[name] = spec
    assigned = set()
    for group, names in enumerate(groups):
        if not isinstance(names, list) or not names:
            raise ValueError(
                f"storage group {group} must be a nonempty name list")
        if (any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError(
                f"storage group {group} has invalid or duplicate names "
                f"{names!r}")
        for name in names:
            if name in assigned:
                raise ValueError(
                    f"tensor input {name!r} appears in multiple "
                    "storage groups")
            assigned.add(name)
            spec = by_name.get(name)
            if spec is None:
                raise ValueError(
                    f"storage group {group} references unknown tensor input "
                    f"{name!r}")
            existing = spec.get("alias_group")
            if existing is not None and existing != group:
                raise ValueError(
                    f"input {name!r} has conflicting alias groups "
                    f"{existing} and {group}")
            spec["alias_group"] = group


def _normalize_dtype_name(dtype_name: Any) -> str:
    return str(dtype_name).removeprefix("torch.")


def _rank(spec: dict[str, Any]) -> int | None:
    shape = spec.get("shape")
    if shape is None:
        return None
    return len(shape)


def _normalize_device_name(device: Any) -> str | None:
    if device is None:
        return None
    text = str(device)
    if not text:
        return None
    if text.startswith("cuda"):
        return "cuda"
    if text.startswith("cpu"):
        return "cpu"
    return text


def _resolve_annotation_expr(
    expr_text: str,
    bindings: dict[str, int],
    *,
    label: str,
    dim: int,
    kind: str,
) -> int:
    import sympy

    normalized = expr_text.replace("math.ceil", "ceiling").replace(
        "math.floor", "floor"
    )
    expr = sympy.sympify(
        normalized,
        locals={
            "CeilToInt": sympy.ceiling,
            "FloorDiv": lambda left, right: sympy.floor(left / right),
            "IntTrueDiv": lambda left, right: left / right,
        },
        rational=False,
    )
    missing = sorted(
        str(symbol)
        for symbol in expr.free_symbols
        if str(symbol) not in bindings
    )
    if missing:
        raise ValueError(
            f"full graph annotation {kind} expression has unbound "
            f"symbols for {label} dim {dim}: {missing}"
        )
    expected = expr.subs(
        {sympy.Symbol(name): value for name, value in bindings.items()}
    )
    if not expected.is_Integer:
        raise ValueError(
            f"full graph annotation {kind} expression is not an "
            f"integer for {label} dim {dim}: {expected}"
        )
    return int(expected)
def _dims_differ(a: Any, b: Any) -> bool:
    """Whether two shape/stride slots disagree. Both the sidecar and the
    annotation render symbolic exprs through _canonical_expr_str (one round of
    simplification -> idempotent steady state), so the SAME expression has the
    SAME string on both sides and equality is plain ==. Ints compare directly;
    an int vs a canonical string compares unequal (a symbolic slot is not the
    same as a concrete one). No sympy-equivalence reasoning needed here — the
    canonicalization at write/parse time already removed the rendering skew."""
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    # one side symbolic, other int, or both strings: canonical string compare
    return _canonical_expr_str(a) != _canonical_expr_str(b)


def _specialized_away(a: Any, b: Any, live_symbols) -> bool:
    """One slot is an int and the other an expr none of whose symbols is
    live: the ShapeEnv replaced those symbols by constants after the graph
    was printed (the sidecar records the replacement, the annotation the
    stale symbol), so the int is the specialized value."""
    if live_symbols is None or isinstance(a, int) == isinstance(b, int):
        return False
    from input_codec import _sympify_expr

    expr = b if isinstance(a, int) else a
    names = {str(sym) for sym in _sympify_expr(expr).free_symbols}
    return not (names & set(live_symbols))


def _validate_dim_vector(sidecar, annotation, side_exprs, ann_exprs,
                         label: str, what: str, live_symbols=None) -> None:
    """Compare a sidecar vs annotation shape/stride vector. Symbolic slots are
    compared by their CANONICAL string (both sides canonicalized at
    write/parse), static slots as ints. A real disagreement is a genuine
    capture bug, not a rendering artifact (canonicalization removed those)."""
    if sidecar is None or annotation is None:
        return
    if len(sidecar) != len(annotation):
        raise ValueError(
            f"full graph sidecar tensor {what} rank does not match forward "
            f"annotations for {label}: {len(sidecar)} != {len(annotation)}")
    side_exprs = side_exprs or [None] * len(sidecar)
    ann_exprs = ann_exprs or [None] * len(annotation)
    for idx in range(len(sidecar)):
        # Prefer the expr where a side has one; else the (int) value.
        a = side_exprs[idx] if side_exprs[idx] is not None else sidecar[idx]
        b = ann_exprs[idx] if ann_exprs[idx] is not None else annotation[idx]
        if _dims_differ(a, b) and not _specialized_away(a, b, live_symbols):
            raise ValueError(
                f"full graph sidecar tensor {what} does not match forward "
                f"annotations for {label} dim {idx}: {a} != {b}")


def _validate_tensor_sidecar_spec(
    sidecar_spec: dict[str, Any],
    annotation_spec: dict[str, Any],
    label: str,
    symbol_bindings: dict[str, int] | None = None,
    live_symbols=None,
) -> None:
    sidecar_dtype = _normalize_dtype_name(sidecar_spec.get("dtype", "float32"))
    annotation_dtype = _normalize_dtype_name(annotation_spec.get("dtype", "float32"))
    if sidecar_dtype != annotation_dtype:
        raise ValueError(
            "full graph sidecar tensor dtype does not match forward annotations "
            f"for {label}: {sidecar_dtype!r} != {annotation_dtype!r}"
        )

    if sidecar_spec.get("symbolic"):
        # Dynamic capture: the sidecar records the live exprs; compare
        # them expr-to-expr with the annotation's.
        _validate_dim_vector(
            sidecar_spec.get("shape"), annotation_spec.get("shape"),
            sidecar_spec.get("symbolic", {}).get("shape_exprs"),
            annotation_spec.get("symbolic", {}).get("shape_exprs"),
            label, "shape", live_symbols)
        _validate_dim_vector(
            sidecar_spec.get("stride"), annotation_spec.get("stride"),
            sidecar_spec.get("symbolic", {}).get("stride_exprs"),
            annotation_spec.get("symbolic", {}).get("stride_exprs"),
            label, "stride", live_symbols)
        _validate_tensor_device_and_offset(sidecar_spec, annotation_spec, label)
        return

    sidecar_shape = sidecar_spec.get("shape")
    annotation_shape = annotation_spec.get("shape")
    if sidecar_shape is not None and annotation_shape is not None:
        if len(sidecar_shape) != len(annotation_shape):
            raise ValueError(
                "full graph sidecar tensor rank does not match forward annotations "
                f"for {label}: {len(sidecar_shape)} != {len(annotation_shape)}"
            )
        symbolic_shapes = {
            int(item["dim"]): item["symbol"]
            for item in annotation_spec.get("symbolic_dims", [])
        }
        bindings = dict(symbol_bindings or {})
        for idx, (sidecar_dim, annotation_dim) in enumerate(zip(sidecar_shape, annotation_shape)):
            expected = annotation_dim
            if idx in symbolic_shapes:
                expected = _resolve_annotation_expr(
                    symbolic_shapes[idx],
                    bindings,
                    label=label,
                    dim=idx,
                    kind="shape",
                )
            if int(sidecar_dim) != int(expected):
                raise ValueError(
                    "full graph sidecar tensor shape does not match forward annotations "
                    f"for {label} dim {idx}: {sidecar_dim} != {expected}"
                )

    sidecar_stride = sidecar_spec.get("stride")
    annotation_stride = annotation_spec.get("stride")
    if sidecar_stride is not None and annotation_stride is not None:
        if len(sidecar_stride) != len(annotation_stride):
            raise ValueError(
                "full graph sidecar tensor stride rank does not match forward annotations "
                f"for {label}: {len(sidecar_stride)} != {len(annotation_stride)}"
            )
        bindings = dict(symbol_bindings or {})
        for item in annotation_spec.get("symbolic_dims", []):
            symbol = item.get("symbol")
            dim = int(item["dim"])
            if (
                isinstance(symbol, str)
                and re.fullmatch(r"[A-Za-z_]\w*", symbol)
                and sidecar_shape is not None
                and dim < len(sidecar_shape)
            ):
                bindings.setdefault(symbol, int(sidecar_shape[dim]))
        symbolic_strides = {
            int(item["dim"]): item["expr"]
            for item in annotation_spec.get("symbolic_stride_dims", [])
        }
        for idx, (sidecar_dim, annotation_dim) in enumerate(zip(sidecar_stride, annotation_stride)):
            expected = annotation_dim
            if idx in symbolic_strides:
                expected = _resolve_annotation_expr(
                    symbolic_strides[idx],
                    bindings,
                    label=label,
                    dim=idx,
                    kind="stride",
                )
            if int(sidecar_dim) != int(expected):
                raise ValueError(
                    "full graph sidecar tensor stride does not match forward annotations "
                    f"for {label} dim {idx}: {sidecar_dim} != {expected}"
                )
    _validate_tensor_device_and_offset(sidecar_spec, annotation_spec, label)


def _validate_tensor_device_and_offset(sidecar_spec, annotation_spec, label) -> None:
    sidecar_device = _normalize_device_name(sidecar_spec.get("device"))
    annotation_device = _normalize_device_name(annotation_spec.get("device"))
    if sidecar_device and annotation_device and sidecar_device != annotation_device:
        raise ValueError(
            "full graph sidecar tensor device does not match forward annotations "
            f"for {label}: {sidecar_device!r} != {annotation_device!r}"
        )

    sidecar_offset = sidecar_spec.get("storage_offset")
    annotation_offset = annotation_spec.get("storage_offset")
    if (
        sidecar_offset is not None
        and annotation_offset is not None
        and int(sidecar_offset) != int(annotation_offset)
    ):
        raise ValueError(
            "full graph sidecar tensor storage_offset does not match forward annotations "
            f"for {label}: {sidecar_offset} != {annotation_offset}"
        )


def sidecar_symbol_values(
    sidecar_inputs: list[dict[str, Any]],
    annotation_inputs: list[dict[str, Any]],
) -> dict[str, int]:
    """Values of the bare symbols a graph's forward annotations name
    (``Sym(s16)``, ``f32[64, s16]``), read off a concrete sidecar: a symint
    input's recorded value, else the recorded size of a tensor dim the
    symbol names. Conflicting values raise."""
    symbol_bindings: dict[str, int] = {}
    explicit_symbols = set()

    def bind_symbol(symbol: str, value: int) -> None:
        if symbol in symbol_bindings and symbol_bindings[symbol] != value:
            raise ValueError(
                "full graph sidecar has conflicting values for symbolic "
                f"dimension {symbol}: {symbol_bindings[symbol]} != {value}"
            )
        symbol_bindings[symbol] = value

    for sidecar_spec, annotation_spec in zip(sidecar_inputs, annotation_inputs):
        expr = annotation_spec.get("symbolic_expr")
        if (
            annotation_spec.get("kind") == "symint"
            and isinstance(expr, str)
            and re.fullmatch(r"[A-Za-z_]\w*", expr)
        ):
            bind_symbol(
                expr,
                int(
                    sidecar_spec.get("value", annotation_spec.get("value", 1))
                ),
            )
            explicit_symbols.add(expr)
    for sidecar_spec, annotation_spec in zip(sidecar_inputs, annotation_inputs):
        if (
            sidecar_spec.get("kind") != "tensor"
            or annotation_spec.get("kind") != "tensor"
        ):
            continue
        sidecar_shape = sidecar_spec.get("shape")
        if sidecar_shape is None or sidecar_spec.get("symbolic"):
            # A dynamic sidecar records the exprs themselves (compared
            # expr-to-expr in _validate_tensor_sidecar_spec).
            continue
        for item in annotation_spec.get("symbolic_dims", []):
            symbol = item.get("symbol")
            dim = int(item["dim"])
            if (
                isinstance(symbol, str)
                and re.fullmatch(r"[A-Za-z_]\w*", symbol)
                and dim < len(sidecar_shape)
            ):
                value = int(sidecar_shape[dim])
                if symbol not in explicit_symbols:
                    bind_symbol(symbol, value)

    return symbol_bindings


def _validate_sidecar_inputs(
    sidecar_inputs: list[dict[str, Any]] | None,
    annotation_inputs: list[dict[str, Any]],
    live_symbols=None,
) -> None:
    if sidecar_inputs is None:
        return
    if annotation_inputs and len(sidecar_inputs) != len(annotation_inputs):
        raise ValueError(
            "full graph sidecar input count does not match forward annotations: "
            f"{len(sidecar_inputs)} != {len(annotation_inputs)}"
        )
    symbol_bindings = sidecar_symbol_values(sidecar_inputs, annotation_inputs)

    for idx, sidecar_spec in enumerate(sidecar_inputs):
        if idx >= len(annotation_inputs):
            break
        annotation_spec = annotation_inputs[idx]
        sidecar_kind = sidecar_spec.get("kind")
        annotation_kind = annotation_spec.get("kind")
        # print_readable spells both SymInt and SymFloat as ``Sym(expr)``.
        # The live sidecar is the only typed authority, so a SymFloat sidecar
        # may legitimately pair with the annotation parser's ambiguous
        # historical ``symint`` label.
        ambiguous_symfloat = (
            sidecar_kind == "symfloat" and annotation_kind == "symint")
        if sidecar_kind != annotation_kind and not ambiguous_symfloat and not (
            sidecar_kind == "generator" and annotation_kind == "scalar"
        ):
            raise ValueError(
                "full graph sidecar input kind does not match forward annotations "
                f"for input {idx}: {sidecar_kind!r} != {annotation_kind!r}"
            )
        sidecar_name = sidecar_spec.get("name")
        annotation_name = annotation_spec.get("name")
        if sidecar_name and annotation_name and sidecar_name != annotation_name:
            raise ValueError(
                "full graph sidecar input name does not match forward annotations "
                f"for input {idx}: {sidecar_name!r} != {annotation_name!r}"
            )
        if sidecar_kind in {"symint", "symfloat"}:
            side_expr = sidecar_spec.get("expr")
            annotation_expr = annotation_spec.get("expr")
            if (side_expr is not None and annotation_expr is not None
                    and _canonical_expr_str(side_expr)
                    != _canonical_expr_str(annotation_expr)):
                raise ValueError(
                    "full graph sidecar symbolic scalar expression does not "
                    f"match forward annotations for input {idx}: "
                    f"{side_expr!r} != {annotation_expr!r}")
        if sidecar_kind != "tensor":
            continue
        _validate_tensor_sidecar_spec(
            sidecar_spec,
            annotation_spec,
            str(sidecar_name or idx),
            symbol_bindings,
            live_symbols,
        )


def _validate_sidecar_tensor_attrs(
    sidecar_attrs: dict[str, dict[str, Any]] | None,
    annotation_attrs: dict[str, dict[str, Any]],
) -> None:
    if sidecar_attrs is None:
        return
    for attr_name, sidecar_spec in sidecar_attrs.items():
        annotation_spec = annotation_attrs.get(attr_name)
        if annotation_spec is None:
            continue
        _validate_tensor_sidecar_spec(sidecar_spec, annotation_spec, attr_name)


_MODE_NAMES = {"infer", "train"}


def infer_full_graph_source(path: str | Path) -> dict[str, Any]:
    """Infer model/microbenchmark identity from repros/models layout."""
    path = Path(path)
    parts = path.parts
    try:
        models_idx = next(
            i for i in range(len(parts) - 1)
            if parts[i] == "repros" and parts[i + 1] == "models"
        )
        rel_parts = parts[models_idx + 2:]
    except StopIteration:
        rel_parts = parts

    if len(rel_parts) < 3:
        return {
            "kind": "unknown",
            "suite": None,
            "mode": None,
            "model": path.parent.name,
            "graph": path.name,
        }

    suite = rel_parts[0]
    label_parts = list(rel_parts[1:-1])
    mode = None
    if label_parts and label_parts[0] in _MODE_NAMES:
        mode = label_parts.pop(0)
    model = Path(*label_parts).as_posix() if label_parts else path.parent.name
    return {
        "kind": "microbenchmark" if suite == "genai" else "model",
        "suite": suite,
        "mode": mode,
        "model": model,
        "graph": path.name,
    }


def result_metadata(definition: FullGraphDefinition) -> dict[str, Any]:
    sidecar = definition.metadata.get("sidecar", {})
    constraints = {
        # Keep the serialized symbolic contract in benchmark results. The
        # in-memory definition is concretized at one binding for allocation;
        # reporting that evaluated snapshot would hide the family expressions.
        "inputs": sidecar.get("inputs") or definition.input_specs,
        "tensor_attrs": sidecar.get("tensor_attrs") or definition.tensor_attrs,
    }
    if sidecar.get("outputs") is not None:
        constraints["outputs"] = sidecar["outputs"]
    if sidecar.get("symbols"):
        constraints["symbols"] = sidecar["symbols"]
        constraints["guards"] = sidecar.get("guards") or []

    return {
        "schema_version": 1,
        "path": str(definition.path),
        "source": definition.metadata["source"],
        "constraints": constraints,
        "constraints_source": "sidecar" if sidecar else "annotations",
    }


# Launch options only AMD's Triton backend has: scheduling and denormal hints with no NVIDIA counterpart. Graphs
# captured on MI300/MI350 pass them to user kernels, and NVIDIA Triton rejects them ("Keyword argument waves_per_eu
# was specified but unrecognised"). Their values are scalars: a dict entry with one, or a bare name in a tuple.
_AMD_OPTION_NAME = r"'(?:waves_per_eu|matrix_instr_nonkdim|kpack|allow_flush_denorm)'"
_AMD_OPTION_ENTRY = re.compile(rf"{_AMD_OPTION_NAME}\s*:\s*[\w.+-]+\s*(?:,\s*)?")
_AMD_OPTION_ELEMENT = re.compile(rf"{_AMD_OPTION_NAME}\s*(?:,\s*)?")
_LAUNCH_KWARGS = re.compile(r"(launch_kwargs\s*=\s*)\(([^()]*)\)")


def drop_amd_launch_options(content: str) -> str:
    """Graph source without AMD-only Triton options in triton_kernel_wrapper_* kwargs and launch_kwargs (and any
    autotune config literal in it). Unchanged on ROCm."""
    import torch

    if torch.version.hip:
        return content

    def names(m: re.Match) -> str:
        kept = _AMD_OPTION_ELEMENT.sub("", m.group(2)).rstrip(", ")
        # one name left must stay a tuple
        return f"{m.group(1)}({kept}{',' if kept and ',' not in kept else ''})"

    return _LAUNCH_KWARGS.sub(names, _AMD_OPTION_ENTRY.sub("", content))


def _strip_runnable_boilerplate(content: str) -> str:
    content = drop_amd_launch_options(content.replace("class <lambda>", "class Repro"))
    content = re.sub(
        r"^if __name__\s*==\s*['\"]__main__['\"]:\s*\n(?:(?:[ \t]+.*)?\n)*",
        "",
        content,
        flags=re.MULTILINE,
    )
    return re.sub(r"^mod\s*=\s*Repro\(\)\s*$", "", content, flags=re.MULTILINE)


def _root_graph_class(tree):
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
               and any(ast.unparse(base) in {"Module", "torch.nn.Module"} for base in node.bases)]
    if len(classes) == 1:
        return classes[0]
    roots = [node for node in classes if node.name == "Repro"]
    if len(roots) != 1 or len({node.name for node in classes}) != len(classes):
        raise ValueError("graph source must have one Repro root and distinct graph class names")
    return roots[0]


def _flatten_printed_graph_classes(classes):
    flattened = []

    def flatten(node, prefix):
        children = [member for member in node.body if isinstance(member, ast.ClassDef)
                    and any(ast.unparse(base) in {"Module", "torch.nn.Module"} for base in member.bases)]
        if children:
            node.body = [member for member in node.body if member not in children]
            initializer = next((member for member in node.body
                                if isinstance(member, ast.FunctionDef) and member.name == "__init__"), None)
            if initializer is None:
                initializer = ast.parse("def __init__(self):\n    super().__init__()\n").body[0]
                node.body.insert(0, initializer)
            for child in children:
                attribute = child.name
                child.name = prefix + "_" + attribute
                flatten(child, child.name)
                initializer.body.append(ast.Assign(
                    targets=[ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr=attribute, ctx=ast.Store())],
                    value=ast.Call(func=ast.Name(id=child.name, ctx=ast.Load()), args=[], keywords=[])))
        flattened.append(node)

    for node in classes:
        if len(classes) == 1:
            node.name = "Repro"
        flatten(node, node.name)
    return ast.fix_missing_locations(ast.Module(body=flattened, type_ignores=[]))


def load_graph_class_from_source(
    content: str,
    path: str | Path,
    *,
    custom_ops: frozenset[str] = frozenset(),
    user_triton: Any = None,
):
    tree = ast.parse(content, filename=str(path))
    graph_classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
                     and any(ast.unparse(base) in {"Module", "torch.nn.Module"} for base in node.bases)]
    if any(isinstance(member, ast.ClassDef) for node in graph_classes for member in node.body):
        tree = _flatten_printed_graph_classes(graph_classes)
        content = ast.unparse(tree)
        tree = ast.parse(content, filename=str(path))
        graph_classes = tree.body
    if len(graph_classes) <= 1:
        return _load_graph_class_from_source(content, path, custom_ops=custom_ops, user_triton=user_triton)
    root = _root_graph_class(tree)
    children = {}
    for node in graph_classes:
        if node is root:
            continue
        children[node.name] = _load_graph_class_from_source(
            ast.get_source_segment(content, node), path, custom_ops=custom_ops, child_classes=children,
            user_triton=user_triton)
    return _load_graph_class_from_source(
        ast.get_source_segment(content, root), path, custom_ops=custom_ops, child_classes=children,
        user_triton=user_triton)


def _strip_graph_type_annotations(member, path):
    annotations = [member.returns, *(arg.annotation for arg in (
        *member.args.posonlyargs, *member.args.args, *member.args.kwonlyargs,
        *([member.args.vararg] if member.args.vararg else []),
        *([member.args.kwarg] if member.args.kwarg else []),
    ))]
    allowed_nodes = (ast.Name, ast.Attribute, ast.Constant, ast.Subscript, ast.Tuple,
                     ast.List, ast.BinOp, ast.BitOr, ast.Load)
    for annotation in annotations:
        if annotation is None:
            continue
        for node in ast.walk(annotation):
            if (not isinstance(node, allowed_nodes)
                    or isinstance(node, ast.Attribute) and node.attr.startswith("__")
                    or isinstance(node, ast.Name) and node.id.startswith("__")):
                raise ValueError(f"{path} graph method contains unsupported type annotation")
    member.returns = None
    for arg in (*member.args.posonlyargs, *member.args.args, *member.args.kwonlyargs,
                *([member.args.vararg] if member.args.vararg else []),
                *([member.args.kwarg] if member.args.kwarg else [])):
        arg.annotation = None


def _load_graph_class_from_source(
    content: str, path: str | Path, *, custom_ops: frozenset[str], child_classes=None,
    user_triton: Any = None,
):
    import builtins
    import inspect
    import torch
    import torch.fx as fx
    import torch.nn
    from replay_dependencies import BUILTIN_OP_NAMESPACES, COLLECTIVE_OP_NAMESPACES

    tree = ast.parse(content, filename=str(path))
    graph_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(ast.unparse(base) in {"Module", "torch.nn.Module"} for base in node.bases)
    ]
    if len(graph_classes) != 1:
        raise ValueError(
            f"{path} must define exactly one torch.nn.Module graph class"
        )
    graph_class = graph_classes[0]
    # With a resolved bundle (user_triton.ResolvedBundle) covering every
    # user-Triton HOP call, those calls launch the resolved kernels instead;
    # otherwise they stay, and full_graph_calls_user_triton refuses the graph.
    user_triton_launcher = None
    if user_triton is not None:
        from user_triton import LAUNCHER_NAME, make_launcher, rewrite_hop_calls

        if rewrite_hop_calls(graph_class, user_triton):
            user_triton_launcher = make_launcher(user_triton)
    if (
        len(graph_class.bases) != 1
        or ast.unparse(graph_class.bases[0]) not in {"Module", "torch.nn.Module"}
        or graph_class.decorator_list
        or graph_class.keywords
    ):
        raise ValueError(
            f"{path} graph class must have one Module base and no decorators or keywords"
        )

    symbolic_calls = {f"torch._sym_{name}" for name in (
        "acos", "asin", "atan", "cos", "cosh", "log2", "sin", "sinh", "sqrt", "tan", "tanh",
    )} | {"torch.sym_float", "torch.sym_int", "torch.sym_ite", "torch.sym_max", "torch.sym_min",
         "torch.sym_not", "torch.sym_sqrt", "torch.sym_sum"}
    scalar_builtins = {
        "abs": builtins.abs,
        "_operator_abs": builtins.abs,
        "round": builtins.round,
        "math_ceil": math.ceil,
        "math_floor": math.floor,
    }
    tensor_constructors = {"torch.randn", "torch.randint"}
    module_types = {
        name: value for name, value in vars(torch.nn).items()
        if not name.startswith("_") and isinstance(value, type)
        and issubclass(value, torch.nn.Module) and value.__module__.startswith("torch.nn.modules.")
    }
    module_types.update(child_classes or {})
    # Exact public paths emitted by native NNModuleToString, not arbitrary ao providers.
    fake_quant_constructors = {
        f"torch.ao.quantization.fake_quantize.{name}" for name in (
            "FakeQuantize", "FusedMovingAvgObsFakeQuantize",
        )
    }
    qat_constructors = {
        f"torch.ao.nn.qat.modules.conv.Conv{dim}d" for dim in (1, 2, 3)
    } | {
        f"torch.ao.nn.intrinsic.qat.modules.conv_fused.{name}{dim}d"
        for name in ("ConvBn", "ConvBnReLU", "ConvReLU") for dim in (1, 2, 3)
    } | {
        "torch.ao.nn.qat.modules.linear.Linear",
        "torch.ao.nn.intrinsic.qat.modules.linear_relu.LinearReLU",
    }
    observer_types = {
        f"torch.ao.quantization.observer.{name}" for name in (
            "FixedQParamsObserver", "HistogramObserver", "MinMaxObserver",
            "MovingAverageMinMaxObserver", "MovingAveragePerChannelMinMaxObserver",
            "NoopObserver", "PerChannelMinMaxObserver", "PlaceholderObserver",
            "RecordingObserver", "ReuseInputObserver",
        )
    }
    qconfig_factory = "torch.ao.quantization.get_default_qat_qconfig"
    quantization_constructors = fake_quant_constructors | qat_constructors
    constructor_types = {**module_types, **{f"torch.nn.{name}": value for name, value in module_types.items()}}
    for constructor_name in quantization_constructors:
        value = torch
        for part in constructor_name.split(".")[1:]:
            value = getattr(value, part)
        constructor_types[constructor_name] = value
    module_constructors = constructor_types.keys()
    quantization_values = quantization_constructors | observer_types | {qconfig_factory} | {
        "torch.qint8", "torch.quint8", "torch.qint32",
        "torch.per_tensor_affine", "torch.per_tensor_symmetric",
        "torch.per_channel_affine", "torch.per_channel_symmetric",
        "torch.per_channel_affine_float_qparams",
    }
    quantization_prefixes = {
        ".".join(parts[:i]) for name in quantization_values
        for parts in [name.split(".")] for i in range(2, len(parts))
    }
    allowed_calls = {
        "device",
        "self.register_buffer",
        "super",
        "super().__init__",
        "tensor",
        "torch.nn.Parameter",
    } | symbolic_calls | scalar_builtins.keys() | tensor_constructors
    if user_triton_launcher is not None:
        allowed_calls.add(LAUNCHER_NAME)
    allowed_operator_namespaces = BUILTIN_OP_NAMESPACES | COLLECTIVE_OP_NAMESPACES | {
        "aten",
        "fbgemm",
        "flash_attn",
        "higher_order",
        "prims",
    }
    registered_ops = set()
    # Operators such as aten::__rshift__ have dunder names; only these are
    # exempt from the dunder-attribute check, only as torch.ops.<ns>.<op>, and
    # only when that resolves to the operator (not a namespace object method).
    dunder_operators = set()
    for op in torch._C._dispatch_get_all_op_names():
        namespace, _, operator = op.partition("::")
        if namespace in allowed_operator_namespaces:
            packet_name = operator.split(".")[0]
            if packet_name.startswith("__") and isinstance(
                getattr(getattr(torch.ops, namespace), packet_name, None),
                torch._ops.OpOverloadPacket,
            ):
                dunder_operators.add(f"torch.ops.{namespace}.{packet_name}")
            continue
        name = f"torch.ops.{namespace}.{operator}"
        registered_ops.add(name)
        registered_ops.add(f"torch.ops.{namespace}.{operator.split('.')[0]}")
        if "." not in operator:
            registered_ops.add(name + ".default")
    custom_ops = custom_ops | frozenset(registered_ops)
    custom_namespaces = {op.split(".")[2] for op in custom_ops}

    def is_operator(parts: list[str]) -> bool:
        return (
            4 <= len(parts) <= 5
            and parts[:2] == ["torch", "ops"]
            and (parts[2] in allowed_operator_namespaces or ".".join(parts) in custom_ops)
        )

    def is_constructor_to(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "to"
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) in tensor_constructors | {"tensor"} | module_constructors
        )
    def is_module_init(node: ast.AST) -> bool:
        if isinstance(node, ast.Call) and is_constructor_to(node.func):
            node = node.func.value
        return isinstance(node, ast.Call) and ast.unparse(node.func) in module_constructors

    submodule_calls = {
        ast.unparse(target)
        for member in graph_class.body if isinstance(member, ast.FunctionDef) and member.name == "__init__"
        for assignment in ast.walk(member) if isinstance(assignment, ast.Assign) and is_module_init(assignment.value)
        for target in assignment.targets if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name) and target.value.id == "self"
    }
    allowed_torch_attributes = {
        *(f"torch.{name}" for name in _DTYPE_SHORT_NAMES.values()),
        "torch.channels_last",
        "torch.channels_last_3d",
        "torch.contiguous_format",
        "torch.preserve_format",
        "torch.ops",
        "torch.nn",
        "torch.nn.Parameter",
        "torch.strided",
        "torch.uint8",
    } | symbolic_calls | tensor_constructors | {f"torch.nn.{name}" for name in module_types} | quantization_values
    forbidden_nodes = (
        ast.AsyncFunctionDef,
        ast.Await,
        ast.ClassDef,
        ast.Delete,
        ast.DictComp,
        ast.For,
        ast.FunctionDef,
        ast.GeneratorExp,
        ast.Global,
        ast.If,
        ast.Import,
        ast.ImportFrom,
        ast.Lambda,
        ast.ListComp,
        ast.Match,
        ast.Nonlocal,
        ast.SetComp,
        ast.Try,
        ast.While,
        ast.With,
        ast.Yield,
        ast.YieldFrom,
    )
    # Device types the graph's __init__ may first use (see the warm-up below).
    device_types = {"cpu"}
    for member in graph_class.body:
        if isinstance(member, ast.Expr) and isinstance(member.value, ast.Constant):
            continue
        if not isinstance(member, ast.FunctionDef):
            raise ValueError(f"{path} graph class contains executable class-level code")
        if member.decorator_list:
            raise ValueError(f"{path} graph methods cannot use decorators")
        _strip_graph_type_annotations(member, path)
        defaults = [*member.args.defaults, *member.args.kw_defaults]
        if any(
            default is not None and not isinstance(default, ast.Constant)
            for default in defaults
        ):
            raise ValueError(f"{path} graph methods require literal defaults")
        local_names = {
            arg.arg
            for arg in (
                *member.args.posonlyargs,
                *member.args.args,
                *member.args.kwonlyargs,
            )
        }
        if member.args.vararg is not None:
            local_names.add(member.args.vararg.arg)
        if member.args.kwarg is not None:
            local_names.add(member.args.kwarg.arg)
        local_names.update(
            node.id
            for node in ast.walk(member)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        )
        parents = {
            child: parent
            for parent in ast.walk(member)
            for child in ast.iter_child_nodes(parent)
        }
        # fx_graph_runnable writes buffers whose values were not saved as
        # self.register_buffer(name, torch.randint(...)) or torch.randn(...)
        # (size and dtype only), with .to("<device>") for non-CPU buffers;
        # allow exactly that form.
        buffer_factory_nodes: set[ast.AST] = set()
        for node in ast.walk(member):
            if not (
                member.name == "__init__"
                and isinstance(node, ast.Call)
                and ast.unparse(node.func) == "self.register_buffer"
                and len(node.args) == 2
            ):
                continue
            value = node.args[1]
            to_device = None
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "to"
                and len(value.args) == 1
                and not value.keywords
                and isinstance(value.args[0], ast.Constant)
                and isinstance(value.args[0].value, str)
            ):
                to_device = value
                value = value.func.value
            if not (
                isinstance(value, ast.Call)
                and ast.unparse(value.func) in {"torch.randint", "torch.randn"}
                and "torch" not in local_names
                and not any(isinstance(arg, ast.Starred) for arg in value.args)
                and all(keyword.arg in {"size", "dtype"} for keyword in value.keywords)
            ):
                continue
            buffer_factory_nodes.update((value, value.func))
            if to_device is not None:
                try:
                    device_type = torch.device(to_device.args[0].value).type
                except RuntimeError as e:
                    raise ValueError(f"{path} graph buffer names an invalid device") from e
                if device_type not in {"cpu", "cuda"}:
                    raise ValueError(
                        f"{path} graph buffer names unsupported device type "
                        f"{device_type!r}"
                    )
                buffer_factory_nodes.update((to_device, to_device.func))
                device_types.add(device_type)
        for node in ast.walk(member):
            if node is not member and isinstance(node, forbidden_nodes):
                raise ValueError(
                    f"{path} graph method contains unsupported {type(node).__name__}"
                )
            if isinstance(node, ast.Name) and node.id in {
                "__builtins__",
                "__import__",
                "compile",
                "eval",
                "exec",
                "globals",
                "locals",
                "open",
            }:
                raise ValueError(f"{path} graph method references unsafe name {node.id!r}")
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id not in local_names
                and node.id
                not in {"device", "inf", "nan", "super", "tensor", "torch"} | scalar_builtins.keys() | module_types.keys()
                and not (user_triton_launcher is not None and node.id == LAUNCHER_NAME)
            ):
                raise ValueError(
                    f"{path} graph method references unsupported global {node.id!r}"
                )
            if (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("__")
                and ast.unparse(node) != "super().__init__"
                and not (
                    ast.unparse(node) in dunder_operators
                    and "torch" not in local_names
                )
            ):
                raise ValueError(
                    f"{path} graph method references unsafe attribute {node.attr!r}"
                )
            if isinstance(node, ast.Attribute) and node not in buffer_factory_nodes:
                attribute_name = ast.unparse(node)
                constructor_to = member.name == "__init__" and is_constructor_to(node)
                parts = attribute_name.split(".")
                is_operator_attribute = (
                    len(parts) >= 2
                    and parts[:2] == ["torch", "ops"]
                    and (
                        len(parts) == 2
                        or (
                            3 <= len(parts) <= 5
                            and (
                                parts[2] in allowed_operator_namespaces
                                or len(parts) == 3 and parts[2] in custom_namespaces
                                or is_operator(parts)
                            )
                        )
                    )
                )
                if (
                    attribute_name.startswith("torch.")
                    and attribute_name not in allowed_torch_attributes
                    and not (attribute_name in quantization_prefixes
                             and isinstance(parents.get(node), ast.Attribute)
                             and parents[node].value is node)
                    and not is_operator_attribute
                    and not constructor_to
                ):
                    raise ValueError(
                        f"{path} graph method references unsupported torch "
                        f"attribute {attribute_name!r}"
                    )
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and node.id == "torch"
            ):
                outermost: ast.AST = node
                while (
                    isinstance(parents.get(outermost), ast.Attribute)
                    and parents[outermost].value is outermost
                ):
                    outermost = parents[outermost]
                torch_name = ast.unparse(outermost)
                parent = parents.get(outermost)
                is_call_target = (
                    isinstance(parent, ast.Call) and parent.func is outermost
                )
                if torch_name in quantization_constructors and not (
                    member.name == "__init__" and is_call_target
                ):
                    raise ValueError(f"{path} quantization constructors are only allowed in __init__")
                if torch_name in observer_types:
                    constructor = parents.get(parent)
                    if not (member.name == "__init__"
                            and isinstance(parent, ast.keyword) and parent.arg == "observer"
                            and isinstance(constructor, ast.Call)
                            and ast.unparse(constructor.func) in fake_quant_constructors):
                        raise ValueError(f"{path} observer types are only allowed as fake-quant observers")
                call_parts = torch_name.split(".")
                is_operator_call = (
                    is_call_target
                    and is_operator(call_parts)
                )
                is_operator_argument = (
                    not is_call_target
                    and is_operator(call_parts)
                    and isinstance(parent, ast.Call)
                    and (
                        outermost in parent.args
                        or any(
                            keyword.value is outermost for keyword in parent.keywords
                        )
                    )
                )
                if (
                    torch_name not in allowed_torch_attributes
                    or torch_name
                    in {"torch.ops", "torch.sym_float", "torch.sym_not", "torch.sym_sum", qconfig_factory}
                    and not is_call_target
                ) and not (
                    is_operator_call
                    or is_operator_argument
                    or outermost in buffer_factory_nodes
                ):
                    raise ValueError(
                        f"{path} graph method references unsupported torch value "
                        f"{torch_name!r}"
                    )
            if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                assignment = parents.get(node)
                module_assignment = (
                    member.name == "__init__"
                    and isinstance(node, ast.Attribute)
                    and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "self"
                    and isinstance(assignment, ast.Assign)
                    and isinstance(assignment.value, ast.Call)
                    and (ast.unparse(assignment.value.func) == "torch.nn.Parameter"
                         or is_module_init(assignment.value))
                )
                if not module_assignment:
                    raise ValueError(
                        f"{path} graph method cannot mutate attributes or subscripts"
                    )
            if isinstance(node, ast.Call):
                call_name = ast.unparse(node.func)
                call_parts = call_name.split(".")
                if call_name in quantization_constructors:
                    if (call_name in fake_quant_constructors and node.args
                            or call_name in qat_constructors and len(node.args) > 2
                            or any(isinstance(arg, ast.Starred) for arg in node.args)):
                        raise ValueError(f"{path} quantization constructors require native positional arguments")
                    for keyword in node.keywords:
                        if keyword.arg is None:
                            raise ValueError(f"{path} quantization constructors cannot unpack keywords")
                        if call_name in fake_quant_constructors and keyword.arg == "observer":
                            if ast.unparse(keyword.value) not in observer_types:
                                raise ValueError(f"{path} quantization observer must be an approved public type")
                        if call_name in qat_constructors and keyword.arg == "qconfig":
                            if not (isinstance(keyword.value, ast.Call)
                                    and ast.unparse(keyword.value.func) == qconfig_factory):
                                raise ValueError(f"{path} QAT qconfig must use the default qconfig factory")
                qconfig_call = call_name == qconfig_factory
                if qconfig_call:
                    keyword = parents.get(node)
                    constructor = parents.get(keyword)
                    if not (member.name == "__init__"
                            and isinstance(keyword, ast.keyword) and keyword.arg == "qconfig"
                            and isinstance(constructor, ast.Call)
                            and ast.unparse(constructor.func) in qat_constructors
                            and len(node.args) == 1 and not node.keywords
                            and isinstance(node.args[0], ast.Constant)
                            and isinstance(node.args[0].value, str)
                            and node.args[0].value in {"fbgemm", "x86", "qnnpack", "onednn"}):
                        raise ValueError(f"{path} unsupported default QAT qconfig factory arguments or context")
                constructor_to_call = (
                    member.name == "__init__"
                    and is_constructor_to(node.func)
                )
                module_call = (
                    member.name == "__init__" and call_name in module_constructors
                    or member.name == "forward" and call_name in submodule_calls
                )
                if (
                    call_name not in allowed_calls
                    and not is_operator(call_parts)
                    and node not in buffer_factory_nodes
                ) and not constructor_to_call and not module_call and not qconfig_call:
                    raise ValueError(
                        f"{path} graph method contains unsupported call {call_name!r}"
                    )

    exec_globals: dict[str, Any] = {
        "__builtins__": {
            "__build_class__": builtins.__build_class__,
            "super": builtins.super,
            **scalar_builtins,
        },
        "__name__": "better_benchmark_graph",
        "device": torch.device,
        "fx": fx,
        "inf": math.inf,
        "nan": float("nan"),
        # Native tensor construction imports storage types using the caller's builtins.
        "tensor": lambda *args, **kwargs: torch.tensor(*args, **kwargs),
        "torch": torch,
    }
    for attr in dir(torch.nn):
        if not attr.startswith("_"):
            exec_globals[attr] = getattr(torch.nn, attr)
    exec_globals.update(child_classes or {})

    def native_module_on_device(module_type, target_device, *args, **kwargs):
        with torch.device(target_device):
            return module_type(*args, **kwargs)

    exec_globals["_native_module_on_device"] = native_module_on_device
    if user_triton_launcher is not None:
        exec_globals[LAUNCHER_NAME] = user_triton_launcher
    class NativeModuleDeviceConstructors(ast.NodeTransformer):
        """Construct on the target device without swapping fake module parameters."""

        def visit_Call(self, node):
            node = self.generic_visit(node)
            if (is_constructor_to(node.func) and is_module_init(node)
                    and len(node.args) == 1 and not node.keywords
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                constructor = node.func.value
                if ast.unparse(constructor.func) in fake_quant_constructors:
                    # FakeQuantize's **kwargs place only its observer on device.
                    # Its own buffers still need the native .to() call.
                    return node
                if ast.unparse(constructor.func) in qat_constructors:
                    constructor.args = [constructor.func, node.args[0], *constructor.args]
                    constructor.func = ast.Name(id="_native_module_on_device", ctx=ast.Load())
                    return ast.copy_location(constructor, node)
                module_type = constructor_types[ast.unparse(constructor.func)]
                parameters = inspect.signature(module_type).parameters
                if "device" in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
                    constructor.keywords = [kw for kw in constructor.keywords if kw.arg != "device"]
                    constructor.keywords.append(ast.keyword(arg="device", value=node.args[0]))
                    return ast.copy_location(constructor, node)
            return node

    graph_class = NativeModuleDeviceConstructors().visit(graph_class)
    class_module = ast.fix_missing_locations(
        ast.Module(body=[graph_class], type_ignores=[])
    )
    # The first torch.tensor call on a device type imports modules (torch's
    # storage types, CUDA's lazy init), which the restricted builtins below
    # cannot do; graph __init__s may create buffers on any device they name.
    # Only __init__ runs at load: warming up a device forward() merely names
    # would initialize CUDA on CPU-only hosts and in parents that later fork.
    device_types |= {
        keyword.value.value
        for member in graph_class.body
        if isinstance(member, ast.FunctionDef) and member.name == "__init__"
        for node in ast.walk(member)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "device"
        for keyword in node.keywords
        if keyword.arg == "type" and isinstance(keyword.value, ast.Constant)
    }
    for device_type in sorted(device_types):
        try:
            torch.tensor(0, device=device_type)
        except (AssertionError, RuntimeError):
            # No such device here; __init__ fails on it either way.
            pass
    exec(compile(class_module, str(path), "exec"), exec_globals)
    return exec_globals[graph_class.name]


def load_full_graph_definition(
    graph_path: str | Path,
    symbol_bindings: dict[str, int] | None = None,
    *,
    allow_unbound: bool = False,
) -> FullGraphDefinition:
    """Load a replay definition; allow_unbound retains templates for symbolic recapture."""
    import torch
    import torch.fx as fx
    import torch.nn
    import torch._inductor.inductor_prims  # noqa: F401 - registers inductor prims.

    path = Path(graph_path)
    raw_content = path.read_text()
    content = _strip_runnable_boilerplate(raw_content)
    sidecar = load_full_graph_sidecar(path)
    annotation_inputs = parse_full_graph_inputs(raw_content)
    annotation_attrs = parse_full_graph_tensor_attrs(raw_content)
    _validate_sidecar_inputs(
        sidecar.get("inputs"), annotation_inputs, sidecar.get("symbols"))
    _validate_sidecar_tensor_attrs(sidecar.get("tensor_attrs"), annotation_attrs)

    custom_ops = set()
    for entry in (sidecar.get("replay_dependencies") or {}).get("custom_ops", []):
        op = entry["op"]
        if not isinstance(op, str) or op.count("::") != 1:
            raise ValueError("invalid replay dependency operator name")
        name = "torch.ops." + op.replace("::", ".")
        if len(name.split(".")) not in {4, 5}:
            raise ValueError("invalid replay dependency operator name")
        custom_ops.add(name)
        custom_ops.add(".".join(name.split(".")[:4]))
    from user_triton import resolve_bundle

    graph_cls = load_graph_class_from_source(
        content,
        path,
        custom_ops=frozenset(custom_ops),
        user_triton=resolve_bundle(sidecar, scope=str(path.resolve())),
    )

    input_specs = sidecar.get("inputs") or annotation_inputs
    symbols = sidecar.get("symbols")
    if not symbols:
        # Inferred lengths totals and id bounds are sizes at the captured shapes, so only static graphs get them.
        from full_graph_inputs import refine_unobserved_inputs

        input_specs = refine_unobserved_inputs(content, input_specs)
    # Dynamic graph: input specs carry symbolic shape/stride exprs. Resolve
    # them to concrete dims at the symbol HINT binding (the captured
    # snapshot) so construction is concrete. A different binding is reachable
    # by re-evaluating from the sidecar's symbols table + exprs — the exprs
    # are retained on disk, only the in-memory definition is specialized.
    effective = None
    if symbols:
        from input_codec import (
            _symbol_point_value,
            evaluate_spec,
            validate_bindings,
        )
        effective = {
            name: value
            for name, definition in symbols.items()
            if isinstance(
                (value := _symbol_point_value(definition)), (int, float))
            and not isinstance(value, bool)
        }
        effective.update(symbol_bindings or {})
        missing = sorted(set(symbols) - set(effective))
        if missing and not allow_unbound:
            raise UnboundGraphSymbolsError(
                f"{path} needs explicit symbol_bindings for {missing}; "
                "these unbacked symbols had no observed capture point")
        if missing:
            from input_codec import _sympify_expr
            guards = [guard for guard in sidecar.get("guards", [])
                      if {symbol.name for symbol in _sympify_expr(guard, symbols).free_symbols} <= set(effective)]
            validate_bindings({name: definition for name, definition in symbols.items() if name in effective},
                              effective, guards)
        else:
            validate_bindings(symbols, effective, sidecar.get("guards"))
            input_specs = [evaluate_spec(s, effective, symbols) for s in input_specs]

    return FullGraphDefinition(
        path=path,
        graph_cls=graph_cls,
        input_specs=input_specs,
        tensor_attrs=sidecar.get("tensor_attrs") or annotation_attrs,
        forward_takes_no_inputs=forward_takes_no_inputs(raw_content),
        metadata={
            "source": sidecar.get("source") or infer_full_graph_source(path),
            "sidecar": sidecar,
            "symbol_bindings": effective,
        },
    )


def _resolve_device(requested: str | None, default_device: str):
    import torch

    target = requested or default_device
    if target.startswith("cuda") and torch.cuda.is_available():
        return torch.device("cuda:0")
    if target.startswith("cpu") or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(default_device)


def _is_integer_dtype(dtype) -> bool:
    import torch

    integer_dtypes = [
        torch.int64,
        torch.int32,
        torch.int16,
        torch.int8,
        torch.uint8,
    ]
    for name in ("uint16", "uint32", "uint64"):
        if hasattr(torch, name):
            integer_dtypes.append(getattr(torch, name))
    return dtype in tuple(integer_dtypes)


def _is_float8_dtype(dtype) -> bool:
    import torch

    return dtype in tuple(
        getattr(torch, name)
        for name in (
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e4m3b11fnuz",
            "float8_e5m2",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
        )
        if hasattr(torch, name)
    )


def _numel(shape: tuple[int, ...]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = []
    running = 1
    for dim in reversed(shape):
        stride.append(running)
        running *= max(int(dim), 1)
    return tuple(reversed(stride))


def _effective_stride(
    shape: tuple[int, ...],
    stride: tuple[int, ...] | list[int] | None,
) -> tuple[int, ...]:
    if stride:
        if len(stride) != len(shape):
            raise ValueError(
                f"stride rank {len(stride)} does not match shape rank "
                f"{len(shape)}")
        result = tuple(int(dim) for dim in stride)
        if any(dim < 0 for dim in result):
            raise ValueError(f"negative strides are unsupported: {result}")
        return result
    return _contiguous_stride(shape)


def _validate_tensor_layout(
    shape: tuple[int, ...],
    stride: tuple[int, ...] | list[int] | None,
    storage_offset: int,
) -> None:
    if any(dim < 0 for dim in shape):
        raise ValueError("input shape dimensions must be non-negative")
    if storage_offset < 0:
        raise ValueError(f"storage_offset must be nonnegative, got {storage_offset}")
    if stride is not None:
        if len(stride) != len(shape):
            raise ValueError("input stride rank does not match shape rank")
        if any(step < 0 for step in stride):
            raise ValueError("input strides must be non-negative")


def _dense_storage_size(
    shape: tuple[int, ...],
    stride: tuple[int, ...] | list[int] | None,
    *,
    storage_offset: int = 0,
) -> int:
    storage_offset = int(storage_offset)
    if storage_offset < 0:
        raise ValueError(
            f"storage_offset must be nonnegative, got {storage_offset}")
    if any(int(dim) < 0 for dim in shape):
        raise ValueError(f"shape dimensions must be nonnegative, got {shape}")
    if not shape:
        return storage_offset + 1
    if any(int(dim) == 0 for dim in shape):
        # Empty views do not dereference their storage, even when they retain
        # a nonzero storage_offset.
        return 0
    stride = _effective_stride(shape, stride)
    return max(
        storage_offset + sum(s * (d - 1) for s, d in zip(stride, shape) if d > 1) + 1,
        1,
    )


def _view_storage(
    storage,
    shape: tuple[int, ...],
    stride: tuple[int, ...] | list[int] | None,
    storage_offset: int,
):
    if not shape:
        return storage.as_strided((), (), storage_offset=storage_offset)
    return storage.as_strided(
        shape,
        _effective_stride(shape, stride),
        storage_offset=storage_offset,
    )


def _generation_spec(spec: dict[str, Any]) -> dict[str, Any] | None:
    gen = spec.get("gen")
    if gen is not None:
        return gen
    gen = spec.get("generator")
    if gen is not None:
        return gen
    return None


def _make_permutation_tensor(
    shape: tuple[int, ...],
    dtype,
    device,
    *,
    stride: tuple[int, ...] | list[int] | None = None,
    storage_offset: int = 0,
    size: int | None = None,
):
    import torch

    logical_numel = _numel(shape)
    size = int(size if size is not None else logical_numel)
    if size == logical_numel:
        values = torch.randperm(size, dtype=torch.int64, device=device).reshape(shape)
    elif logical_numel % size == 0:
        rows = logical_numel // size
        values = torch.stack(
            [torch.randperm(size, dtype=torch.int64, device=device) for _ in range(rows)],
            dim=0,
        ).reshape(shape)
    else:
        raise ValueError(
            "permutation generator needs size == numel or size to divide numel, "
            f"got size={size}, numel={logical_numel}"
        )
    values = values.to(dtype)
    if stride is None and storage_offset == 0:
        return values
    storage = torch.empty(
        (_dense_storage_size(shape, stride, storage_offset=storage_offset),),
        dtype=dtype,
        device=device,
    )
    out = _view_storage(storage, shape, stride, storage_offset)
    out.copy_(values)
    return out


def _make_exact_tensor_from_spec(
    spec: dict[str, Any],
    *,
    dtype,
    device,
    shape: tuple[int, ...],
    stride: tuple[int, ...] | list[int] | None,
    storage_offset: int,
):
    import torch

    if not spec.get("exact") or "data" not in spec:
        return None
    data = spec.get("data") or []
    source_dtype = torch.float32 if _is_float8_dtype(dtype) else dtype
    logical = torch.tensor(data, dtype=source_dtype, device=device).to(dtype)
    logical = logical.reshape(shape if shape else ())
    if stride is None and storage_offset == 0:
        return logical
    storage = torch.empty(
        (_dense_storage_size(shape, stride, storage_offset=storage_offset),),
        dtype=dtype,
        device=device,
    )
    out = _view_storage(storage, shape, stride, storage_offset)
    out.copy_(logical)
    return out


def _dtype_iinfo_max(dtype) -> int | None:
    """Return the max representable value for an integer dtype, or None for non-int."""
    import torch

    try:
        return torch.iinfo(dtype).max
    except (TypeError, RuntimeError):
        return None


def _randint_storage(
    *,
    shape: tuple[int, ...],
    stride: tuple[int, ...] | list[int] | None,
    storage_offset: int,
    dtype,
    device,
    low: int,
    high: int,
):
    import torch

    # Clamp high to dtype max+1 to avoid overflow (e.g. int8 max is 127)
    dtype_max = _dtype_iinfo_max(dtype)
    if dtype_max is not None and high > dtype_max + 1:
        high = dtype_max + 1
    if high <= low:
        high = low + 1
    storage_size = _dense_storage_size(shape, stride, storage_offset=storage_offset)
    storage = torch.randint(low, high, (storage_size,), dtype=dtype, device=device)
    return _view_storage(storage, shape, stride, storage_offset)


def _randn_storage(
    *,
    shape: tuple[int, ...],
    stride: tuple[int, ...] | list[int] | None,
    storage_offset: int,
    dtype,
    device,
):
    import torch

    storage_size = _dense_storage_size(shape, stride, storage_offset=storage_offset)
    if _is_float8_dtype(dtype):
        storage = torch.randn((storage_size,), dtype=torch.float32, device=device).to(dtype)
    else:
        storage = torch.randn((storage_size,), dtype=dtype, device=device)
    return _view_storage(storage, shape, stride, storage_offset)


def _restore_recorded_capacity(tensor, spec: dict[str, Any]):
    """Re-home a generated view in its exact capture-time storage capacity."""
    import torch

    recorded = spec.get("storage_nbytes")
    if recorded is None:
        return tensor
    if not isinstance(recorded, int) or isinstance(recorded, bool) \
            or recorded < 0:
        raise ValueError(
            f"tensor {spec.get('name')!r} has invalid storage_nbytes "
            f"{recorded!r}")
    element_size = tensor.element_size()
    if recorded % element_size:
        raise ValueError(
            f"tensor {spec.get('name')!r} storage_nbytes={recorded} is not "
            f"divisible by element size {element_size}")
    required = _dense_storage_size(
        tuple(spec.get("shape", ())),
        spec.get("stride"),
        storage_offset=int(spec.get("storage_offset", 0) or 0),
    ) * element_size
    if recorded < required:
        raise ValueError(
            f"tensor {spec.get('name')!r} recorded capacity {recorded} bytes "
            f"is smaller than required view span {required}")
    if tensor.untyped_storage().nbytes() == recorded:
        return tensor
    base = torch.zeros(
        (recorded // element_size,),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    restored = _view_storage(
        base,
        tuple(spec.get("shape", ())),
        spec.get("stride"),
        int(spec.get("storage_offset", 0) or 0),
    )
    # Copy the generated backing allocation, not the logical view. A logical
    # copy is invalid for legitimate overlapping/zero-stride views, while
    # their compact producer storage remains a normal one-dimensional span.
    source_nbytes = tensor.untyped_storage().nbytes()
    if source_nbytes > recorded:
        raise ValueError(
            f"tensor {spec.get('name')!r} generated storage has "
            f"{source_nbytes} bytes, exceeding recorded capacity {recorded}")
    source_elements = source_nbytes // element_size
    source_storage = tensor.as_strided(
        (source_elements,), (1,), storage_offset=0)
    base[:source_elements].copy_(source_storage)
    return restored


def make_tensor_from_spec(spec: dict[str, Any], *, default_device: str = "cuda"):
    import torch

    from full_graph_inputs import is_jagged, make_jagged_tensor

    dtype = _torch_dtype(spec.get("dtype", "float32"))
    shape = tuple(spec.get("shape", ()))
    stride = spec.get("stride")
    dev = _resolve_device(spec.get("device"), default_device)
    storage_offset = int(spec.get("storage_offset", 0) or 0)
    _validate_tensor_layout(shape, stride, storage_offset)
    generator = _generation_spec(spec) or _default_generator_for_dtype(
        _normalize_dtype_name(spec.get("dtype", "float32")),
        shape,
    )
    finish = lambda value: _restore_recorded_capacity(value, spec)

    exact = _make_exact_tensor_from_spec(
        spec,
        dtype=dtype,
        device=dev,
        shape=shape,
        stride=stride,
        storage_offset=storage_offset,
    )
    if exact is not None:
        return finish(exact)
    if generator.get("kind") in JAGGED_KINDS:
        if stride is not None and tuple(stride) not in ((), (1,)):
            raise ValueError(f"{generator['kind']} inputs must be contiguous, got stride {stride}")
        values = make_synthetic_jagged_tensor(generator, shape, dtype, dev)
        if not storage_offset:
            return values
        base = torch.zeros((storage_offset + values.numel(),), dtype=dtype, device=dev)
        base[storage_offset:] = values
        return _view_storage(base, shape, (1,), storage_offset)
    if spec.get("requires_exact"):
        # Integer tensor constants without exact data: use zeros as a safe
        # fallback. Zero is always a valid index for indexing ops.
        import warnings

        name = spec.get("name", "<unnamed>")
        warnings.warn(
            f"Full graph tensor attribute {name!r} requires exact data but none "
            "available; using zeros as fallback. Results may not be numerically "
            "correct but the graph will be runnable for benchmarking.",
            stacklevel=2,
        )
        storage_size = _dense_storage_size(shape, stride, storage_offset=storage_offset)
        base = torch.zeros((storage_size,), dtype=dtype, device=dev)
        return finish(_view_storage(base, shape, stride, storage_offset))

    if is_jagged(generator):
        return finish(make_jagged_tensor(spec, generator, default_device))
    if generator.get("kind") == "sorted":
        # Sort the flat storage: a non-decreasing storage stays non-decreasing along every dim with stride >= 0.
        storage_size = _dense_storage_size(shape, stride, storage_offset=storage_offset)
        if _is_integer_dtype(dtype):
            low, high = int(generator.get("low", 0)), int(generator.get("high", max(storage_size, 1)))
            values = torch.randint(low, max(high, low + 1), (storage_size,), dtype=torch.int64, device=dev)
        else:
            values = torch.randn((storage_size,), dtype=torch.float32, device=dev)
        return finish(_view_storage(values.sort().values.to(dtype), shape, stride, storage_offset))
    if generator.get("kind") == "constant":
        value = generator.get("value", 0)
        storage_size = _dense_storage_size(shape, stride, storage_offset=storage_offset)
        base = torch.full((storage_size,), value, dtype=dtype, device=dev)
        return finish(_view_storage(base, shape, stride, storage_offset))
    if generator.get("kind") == "permutation":
        return finish(_make_permutation_tensor(
            shape,
            dtype,
            dev,
            stride=stride,
            storage_offset=storage_offset,
            size=generator.get("size"),
        ))
    if generator.get("kind") == "runs":
        from repro_harness import _make_runs_input

        return finish(_make_runs_input(
            shape, _effective_stride(shape, stride), generator, dtype, dev,
            storage_offset=storage_offset))
    if generator.get("kind") == "index":
        low = int(generator.get("low", 0))
        high = int(generator.get("high", 100))
        if _is_integer_dtype(dtype):
            return finish(_randint_storage(
                shape=shape,
                stride=stride,
                storage_offset=storage_offset,
                dtype=dtype,
                device=dev,
                low=low,
                high=high,
            ))
        if high <= low:
            high = low + 1
        storage_size = _dense_storage_size(shape, stride, storage_offset=storage_offset)
        storage = torch.randint(
            low,
            high,
            (storage_size,),
            dtype=torch.int64,
            device=dev,
        ).to(dtype)
        return finish(_view_storage(
            storage, shape, stride, storage_offset))
    elif dtype == torch.bool:
        return finish(_randint_storage(
            shape=shape,
            stride=stride,
            storage_offset=storage_offset,
            dtype=torch.bool,
            device=dev,
            low=0,
            high=2,
        ))
    elif _is_integer_dtype(dtype):
        high = max([int(dim) for dim in shape], default=100)
        return finish(_randint_storage(
            shape=shape,
            stride=stride,
            storage_offset=storage_offset,
            dtype=dtype,
            device=dev,
            low=0,
            high=max(high, 1),
        ))
    return finish(_randn_storage(
        shape=shape,
        stride=stride,
        storage_offset=storage_offset,
        dtype=dtype,
        device=dev,
    ))


def _alias_interval_layouts(input_specs, indices):
    """Describe dense intervals, optionally repeated at a common row stride."""
    active_layouts = []
    quantum = 0
    for index in indices:
        spec = input_specs[index]
        shape = tuple(spec.get("shape", ()))
        strides = _effective_stride(shape, spec.get("stride"))
        active = [(stride, size) for stride, size in zip(strides, shape) if stride and size > 1]
        for stride, _ in active:
            quantum = math.gcd(quantum, stride)
        if 0 not in shape:
            active_layouts.append((index, int(spec.get("storage_offset", 0) or 0), active))
    quantum = quantum or 1
    layouts = []
    periods = set()
    for index, offset, active in active_layouts:
        width, period, count = 1, None, 1
        for stride, size in sorted(active):
            step = stride // quantum
            if period is None and step <= width:
                width += step * (size - 1)
                continue
            if period is None:
                period = step
                periods.add(period)
            if step % period or step // period > count:
                return None
            count += (step // period) * (size - 1)
        layouts.append((index, offset, width, period, count))
    if len(periods) > 1:
        return None
    return quantum, next(iter(periods), 1), layouts


def _alias_layout_rectangles(layout, quantum, period):
    """Split a repeated interval or dense span into row/column rectangles."""
    index, offset, width, repeated, count = layout
    start, residue = divmod(offset, quantum)
    row, column = divmod(start, period)
    first = min(width, period - column)
    rectangles = [(row, row + count, column, column + first, index)]
    if repeated is not None:
        if first < width:
            rectangles.append((row + 1, row + count + 1, 0, width - first, index))
    else:
        rows, tail = divmod(width - first, period)
        if rows:
            rectangles.append((row + 1, row + rows + 1, 0, period, index))
        if tail:
            rectangles.append((row + rows + 1, row + rows + 2, 0, tail, index))
    return residue, rectangles


def _alias_layout_regions(input_specs, indices):
    """Partition regular layouts into compact strided storage views."""
    described = _alias_interval_layouts(input_specs, indices)
    if described is None:
        return None
    quantum, period, layouts = described
    rectangles = {}
    for layout in layouts:
        residue, spans = _alias_layout_rectangles(layout, quantum, period)
        rectangles.setdefault(residue, []).extend(spans)
    regions = []
    for residue, spans in rectangles.items():
        rows = sorted({point for low, high, _, _, _ in spans for point in (low, high)})
        for low, high in zip(rows, rows[1:]):
            active = [(left, right, index) for start, end, left, right, index in spans if start <= low and high <= end]
            columns = sorted({point for left, right, _ in active for point in (left, right)})
            for left, right in zip(columns, columns[1:]):
                members = sorted({index for start, end, index in active if start <= left and right <= end})
                if members:
                    view = ((high - low, right - left), (period * quantum, quantum),
                            (low * period + left) * quantum + residue)
                    regions.append((view, members))
    return regions


def _layout_storage_positions(spec):
    """Enumerate occupied storage elements without expanding the logical shape."""
    import torch

    shape = tuple(spec.get("shape", ()))
    strides = _effective_stride(shape, spec.get("stride"))
    footprint = torch.tensor([int(spec.get("storage_offset", 0) or 0)],
                             dtype=torch.int64, device="cpu")
    for size, stride in zip(shape, strides):
        if size == 0:
            return footprint[:0]
        if size <= 1 or stride == 0:
            continue
        block = footprint
        footprint = footprint[:0]
        length = 1
        offset = 0
        # Deduplicate doubled groups of shifts before expanding them again.
        while size:
            if size & 1:
                footprint = torch.cat((footprint, block + offset * stride)).unique()
                offset += length
            size //= 2
            if size:
                block = torch.cat((block, block + length * stride)).unique()
                length *= 2
    return footprint


def _alias_generation_regions(input_specs, indices):
    """Partition concrete layout footprints without inspecting fake tensors."""
    import torch
    from torch._subclasses.fake_tensor import unset_fake_temporarily

    regions = _alias_layout_regions(input_specs, indices)
    if regions is not None:
        return regions
    footprint_bound = 0
    for index in indices:
        spec = input_specs[index]
        shape = tuple(spec.get("shape", ()))
        strides = _effective_stride(shape, spec.get("stride"))
        count = math.prod(size if stride else min(size, 1) for size, stride in zip(shape, strides))
        span = 1 + sum(stride * (size - 1) for size, stride in zip(shape, strides)) if count else 0
        footprint_bound += min(count, span)
    if footprint_bound > 1_000_000:
        raise ValueError("complex aliased layouts requiring over 1000000 enumerated elements are unsupported")
    with unset_fake_temporarily():
        regions = []
        for index in indices:
            footprint = _layout_storage_positions(input_specs[index])
            remaining = footprint
            updated = []
            for previous, members in regions:
                shared = torch.isin(previous, footprint, assume_unique=True)
                outside = previous[~shared]
                overlap = previous[shared]
                if outside.numel():
                    updated.append((outside, members))
                if overlap.numel():
                    updated.append((overlap, members + [index]))
                remaining = remaining[~torch.isin(remaining, previous, assume_unique=True)]
            if remaining.numel():
                updated.append((remaining, [index]))
            regions = updated
        return regions


def make_inputs_from_full_graph_specs(
    input_specs: list[dict[str, Any]],
    *,
    default_device: str = "cuda",
) -> tuple[Any, ...]:
    import torch

    def _extent_nbytes(spec):
        element_size = _torch_dtype(spec.get("dtype", "float32")).itemsize
        return _dense_storage_size(
            tuple(spec.get("shape", ())), spec.get("stride"),
            storage_offset=int(spec.get("storage_offset", 0) or 0)) * element_size

    # Group capacity: the recorded allocation, or for sidecars written before
    # storage_nbytes existed, the largest member's extent.
    group_capacity: dict[int, int] = {}
    group_dtypes: dict[int, set] = {}
    for spec in input_specs:
        group = spec.get("alias_group") if spec.get("kind") == "tensor" else None
        if not isinstance(group, int) or isinstance(group, bool) or group < 0:
            continue
        group_dtypes.setdefault(group, set()).add(_torch_dtype(spec.get("dtype", "float32")))
        recorded = spec.get("storage_nbytes")
        if isinstance(recorded, int) and not isinstance(recorded, bool) and recorded >= 0:
            if group_capacity.setdefault(group, recorded) != recorded:
                raise ValueError(f"alias_group {group} members disagree on capacity/device")
            group_capacity[group] = recorded
    for spec in input_specs:
        group = spec.get("alias_group") if spec.get("kind") == "tensor" else None
        if isinstance(group, int) and not isinstance(group, bool) and group >= 0:
            if spec.get("storage_nbytes") is None:
                group_capacity[group] = max(group_capacity.get(group, 0), _extent_nbytes(spec))

    inputs: list[Any] = [None] * len(input_specs)
    alias_groups: dict[Any, list[int]] = {}
    for index, spec in enumerate(input_specs):
        if spec.get("kind") == "tensor":
            _validate_tensor_layout(
                tuple(spec.get("shape", ())),
                spec.get("stride"),
                int(spec.get("storage_offset", 0) or 0),
            )
            if spec.get("alias_group") is not None:
                group = spec["alias_group"]
                if not isinstance(group, int) or isinstance(group, bool) or group < 0:
                    raise ValueError(f"invalid alias_group {group!r} for input {spec.get('name')!r}")
                required = _extent_nbytes(spec)
                if required > group_capacity[group]:
                    raise ValueError(
                        f"alias_group {group} view {spec.get('name')!r} requires "
                        f"{required} bytes but capture recorded {group_capacity[group]}"
                    )
                alias_groups.setdefault(group, []).append(index)

    for group, indices in alias_groups.items():
        if len(indices) == 1:
            continue
        if any(input_specs[index].get("exact") for index in indices):
            raise ValueError("exact values for aliased full graph inputs are unsupported")
        if len(group_dtypes[group]) > 1:
            continue
        first = input_specs[indices[0]]
        dtype = _normalize_dtype_name(first.get("dtype", "float32"))
        device = _normalize_device_name(first.get("device"))
        element_size = _torch_dtype(dtype).itemsize
        recorded = group_capacity[group]
        if recorded % element_size:
            raise ValueError(f"alias_group {group} capacity is not divisible by dtype size")
        storage_size = recorded // element_size
        for index in indices:
            spec = input_specs[index]
            if _normalize_dtype_name(spec.get("dtype", "float32")) != dtype:
                raise ValueError("aliased full graph inputs must have the same dtype")
            if _normalize_device_name(spec.get("device")) != device:
                raise ValueError("aliased full graph inputs must have the same device")
            if _extent_nbytes(spec) > recorded:
                raise ValueError(f"alias_group {group} view exceeds recorded capacity")
        storage = torch.zeros((storage_size,), dtype=_torch_dtype(dtype),
                              device=_resolve_device(first.get("device"), default_device))
        generators = [
            _generation_spec(input_specs[index])
            or _default_generator_for_dtype(dtype, tuple(input_specs[index].get("shape", ())))
            for index in indices
        ]
        if all(gen == generators[0] for gen in generators) and generators[0].get("kind") not in {"permutation", "runs"}:
            regions = [(None, indices)]
        else:
            regions = _alias_generation_regions(input_specs, indices)
        layout_generated = {}
        for positions, members in regions:
            gens = [
                _generation_spec(input_specs[index])
                or _default_generator_for_dtype(dtype, tuple(input_specs[index].get("shape", ())))
                for index in members
            ]
            gen = gens[0]
            if all(g.get("kind") in {"index", "randint", "constant"} for g in gens):
                ranges = [g for g in gens if g.get("kind") != "constant"]
                constants = [g.get("value", 0) for g in gens if g.get("kind") == "constant"]
                low = max((int(g.get("low", 0)) for g in ranges), default=0)
                high = min((int(g.get("high", 100)) for g in ranges), default=1)
                if constants:
                    value = constants[0]
                    if any(c != value for c in constants) or ranges and not low <= value < high:
                        raise ValueError("aliased full graph inputs have incompatible generators")
                    gen = {"kind": "constant", "value": value}
                else:
                    if high <= low:
                        raise ValueError("aliased full graph inputs have no common generation range")
                    gen = {"kind": "index", "low": low, "high": high}
            elif any(g != gen for g in gens[1:]):
                raise ValueError("aliased full graph inputs have incompatible generators")
            storage_spec = dict(input_specs[members[0]])
            storage_spec.update({"alias_group": None, "exact": False, "gen": gen, "storage_nbytes": recorded})
            preserve_layout = len(members) == 1 or gen.get("kind") in {"permutation", "runs"}
            if preserve_layout:
                layouts = []
                for index in members:
                    spec = input_specs[index]
                    shape = tuple(spec.get("shape", ()))
                    layouts.append((shape, _effective_stride(shape, spec.get("stride")),
                                    int(spec.get("storage_offset", 0) or 0)))
                if any(layout != layouts[0] for layout in layouts[1:]):
                    raise ValueError(f"aliased {gen.get('kind')} inputs with different layouts are unsupported")
            else:
                storage_spec.update({"shape": (storage_size,), "storage_offset": 0, "stride": (1,)})
            storage_spec.pop("data", None)
            reuse_layout = gen.get("kind") in {"permutation", "runs"}
            generated = layout_generated.get(members[0]) if reuse_layout else None
            if generated is None:
                generated = make_tensor_from_spec(storage_spec, default_device=default_device)
                if preserve_layout:
                    generated = generated.as_strided((storage_size,), (1,), 0)
                if reuse_layout:
                    layout_generated[members[0]] = generated
            if positions is None:
                storage.copy_(generated)
            elif isinstance(positions, tuple):
                shape, stride, offset = positions
                storage.as_strided(shape, stride, offset).copy_(generated.as_strided(shape, stride, offset))
            else:
                storage_bytes = storage.view(torch.uint8).view(-1, element_size)
                generated_bytes = generated.view(torch.uint8).view(-1, element_size)
                storage_bytes[positions] = generated_bytes[positions]
        for index in indices:
            spec = input_specs[index]
            inputs[index] = _view_storage(
                storage,
                tuple(spec.get("shape", ())),
                spec.get("stride"),
                int(spec.get("storage_offset", 0) or 0),
            )

    group_storage: dict[Any, tuple[torch.Tensor, int, torch.device]] = {}
    for index, spec in enumerate(input_specs):
        if inputs[index] is not None:
            continue
        kind = spec.get("kind")
        if kind == "symfloat":
            inputs[index] = float(spec.get("value", 1.0))
            continue
        gen = _generation_spec(spec) or {}
        if kind == "tensor" and gen.get("kind") in JAGGED_KINDS:
            spec = {
                **spec,
                "gen": {
                    **gen,
                    "total_value": resolve_total(gen, input_specs),
                    "max_len": resolve_max_len(gen, input_specs),
                },
            }
        if kind == "symint":
            inputs[index] = int(spec.get("value", 32))
        elif kind == "scalar":
            inputs[index] = spec.get("value", 1)
        elif kind == "generator":
            import torch

            device_type = spec.get("device_type", "cpu")
            device_index = int(spec.get("device_index", 0))
            if device_type == "cuda" and not torch.cuda.is_available():
                device_type = "cpu"
                device_index = 0
            inputs[index] = torch.Generator(
                device=torch.device(device_type, device_index)
            )
        elif kind == "tensor":
            group = spec.get("alias_group")
            if group is None or len(alias_groups.get(group, [])) == 1:
                inputs[index] = make_tensor_from_spec(
                    spec, default_device=default_device)
                continue
            if (not isinstance(group, int) or isinstance(group, bool)
                    or group < 0):
                raise ValueError(
                    f"invalid alias_group {group!r} for input "
                    f"{spec.get('name')!r}")

            recorded = group_capacity[group]
            device = _resolve_device(spec.get("device"), default_device)
            if group not in group_storage:
                raw = torch.zeros(
                    (recorded,), dtype=torch.uint8, device=device)
                (fill,) = group_dtypes[group] if len(group_dtypes[group]) == 1 else (None,)
                if fill is not None and fill.is_floating_point and recorded % fill.itemsize == 0:
                    # Members of one float dtype get normal values, as region
                    # alias groups do; all zeros make the numerics gate vacuous.
                    filled = raw.view(fill)
                    filled.copy_(torch.randn(filled.shape, device=device).to(fill))
                # Any other group keeps zeros, the one bit pattern valid
                # through every member dtype (random bytes would synthesize
                # NaNs and out-of-range indices).
                group_storage[group] = (raw, recorded, device)
            raw, group_nbytes, group_device = group_storage[group]
            if recorded != group_nbytes or device != group_device:
                raise ValueError(
                    f"alias_group {group} members disagree on capacity/device")
            dtype = _torch_dtype(spec.get("dtype", "float32"))
            element_size = torch.empty((), dtype=dtype).element_size()
            if recorded % element_size:
                raise ValueError(
                    f"alias_group {group} capacity {recorded} is not "
                    f"divisible by {dtype} element size {element_size}")
            typed = raw.view(dtype) if dtype != torch.uint8 else raw
            shape = tuple(spec.get("shape", ()))
            stride = spec.get("stride")
            offset = int(spec.get("storage_offset", 0) or 0)
            required = _dense_storage_size(
                shape, stride, storage_offset=offset) * element_size
            if required > recorded:
                raise ValueError(
                    f"alias_group {group} view {spec.get('name')!r} requires "
                    f"{required} bytes but capture recorded {recorded}")
            inputs[index] = _view_storage(
                typed, shape, stride, offset)
        else:
            inputs[index] = 1
    return tuple(inputs)


def instantiate_full_graph(
    definition: FullGraphDefinition,
    *,
    default_device: str = "cuda",
):
    import torch

    instance = definition.graph_cls()
    for attr_name, spec in definition.tensor_attrs.items():
        parent_path, _, name = attr_name.rpartition(".")
        owner = instance.get_submodule(parent_path) if parent_path else instance
        current = getattr(owner, name, None)
        if current is not None and not spec.get("exact"):
            continue
        value = make_tensor_from_spec(spec, default_device=default_device)
        if isinstance(current, torch.nn.Parameter):
            owner.register_parameter(name, torch.nn.Parameter(value, requires_grad=current.requires_grad))
        else:
            owner.register_buffer(name, value)
    return instance


def _user_triton_replay_error(definition: FullGraphDefinition) -> UserTritonKernelReplayError:
    from user_triton import BUNDLE_KEY, RESOLVER_ENV

    unresolved = ""
    if (definition.metadata or {}).get("sidecar", {}).get(BUNDLE_KEY):
        unresolved = (
            f" (its kernel bundle did not resolve here: {RESOLVER_ENV} is "
            "unset or a kernel changed since capture)"
        )
    return UserTritonKernelReplayError(
        f"{definition.path} launches user-defined Triton kernels by "
        "kernel_side_table index, which only the capturing process can "
        f"resolve; replaying it here would fail or run other kernels{unresolved}"
    )


def load_full_graph(
    graph_path_or_definition: str | Path | FullGraphDefinition,
    *,
    default_device: str = "cuda",
    allow_user_triton: bool = False,
):
    """Instantiate a saved full graph with inputs built from its specs.

    A graph that launches user-defined Triton kernels is refused unless
    ``allow_user_triton`` is set; set it only to trace the graph in fake mode,
    which never resolves the kernels."""
    definition = (
        graph_path_or_definition
        if isinstance(graph_path_or_definition, FullGraphDefinition)
        else load_full_graph_definition(graph_path_or_definition)
    )
    if not definition.input_specs and not definition.forward_takes_no_inputs:
        raise RuntimeError(f"{definition.path} has no parseable forward inputs")
    if not allow_user_triton and full_graph_calls_user_triton(definition):
        raise _user_triton_replay_error(definition)
    instance = instantiate_full_graph(definition, default_device=default_device)
    inputs = make_inputs_from_full_graph_specs(
        definition.input_specs,
        default_device=default_device,
    )
    return instance, inputs, definition


def prepare_full_graph_execution(
    graph_path_or_definition: str | Path | FullGraphDefinition,
    *,
    default_device: str = "cuda",
    dynamic: bool | None = None,
    frozen: dict[str, int] | None = None,
    symbol_bindings: dict[str, int] | None = None,
) -> FullGraphExecution:
    """Prepare a saved full graph using the individual-repro replay contract.

    Dynamic sidecars run dynamically by default. Passing ``dynamic=False``
    requests the historical concrete-at-hints execution. Static sidecars stay
    static. ``FullGraphExecution.args(binding)`` can then invoke one compiled
    module at multiple points without rebuilding the artifact. An unobserved
    unbacked family needs an initial explicit ``symbol_bindings`` point, just
    as an individual repro needs ``--run-at``.

    Typical compile-at-A/run-at-B use::

        execution = prepare_full_graph_execution(path)
        compiled = execution.compile()
        compiled(*execution.args({"s0": 8}))
        compiled(*execution.args({"s0": 16}))
    """
    frozen = dict(frozen or {})
    initial_bindings = dict(symbol_bindings or {})
    conflicts = sorted(
        name for name, value in initial_bindings.items()
        if name in frozen and frozen[name] != value
    )
    if conflicts:
        raise ValueError(
            f"initial full-graph binding {initial_bindings} contradicts "
            f"frozen values {frozen} on {conflicts}")
    initial_bindings.update(frozen)

    definition = (
        graph_path_or_definition
        if isinstance(graph_path_or_definition, FullGraphDefinition)
        else load_full_graph_definition(
            graph_path_or_definition,
            symbol_bindings=initial_bindings or None,
        )
    )
    if (isinstance(graph_path_or_definition, FullGraphDefinition)
            and initial_bindings):
        definition = load_full_graph_definition(
            definition.path,
            symbol_bindings=initial_bindings,
        )
    # Same refusal as load_full_graph and the bench_parallel preflight: an
    # unresolved user-Triton launch names a kernel_side_table index that only
    # the capturing process can resolve. A graph whose kernels were resolved
    # from a bundle no longer calls the HOP, so it passes.
    if full_graph_calls_user_triton(definition):
        raise _user_triton_replay_error(definition)
    sidecar = definition.metadata.get("sidecar") or {}
    symbols = sidecar.get("symbols") or {}
    guards = sidecar.get("guards") or []
    use_dynamic = bool(symbols) if dynamic is None else bool(dynamic)

    if use_dynamic and not symbols:
        raise ValueError(
            f"{definition.path} has no captured symbols table; faithful "
            "dynamic full-graph replay requires a current metadata sidecar")
    unknown_frozen = sorted(set(frozen) - set(symbols))
    if unknown_frozen:
        raise ValueError(
            f"full-graph freeze names unknown symbols {unknown_frozen}")
    if use_dynamic and set(frozen) == set(symbols):
        raise ValueError(
            "every full-graph symbol is frozen; use dynamic=False for a "
            "fully specialized execution")

    instance = instantiate_full_graph(
        definition, default_device=default_device)
    if not use_dynamic:
        return FullGraphExecution(
            module=instance,
            definition=definition,
            symbols=symbols,
            guards=guards,
            dynamic=False,
            frozen=frozen,
            default_device=default_device,
        )

    from input_codec import compact_from_spec
    entries = [
        compact_from_spec(spec)
        for spec in (sidecar.get("inputs") or [])
    ]
    contract = {
        "symbols": symbols,
        "guards": guards,
        "points": [{
            "captured_dynamic": True,
            "inputs": entries,
        }],
    }
    from dynamic_shape_replay import _prepare_dynamic_replay_from_contract

    prepared = _prepare_dynamic_replay_from_contract(
        instance, contract, frozen=frozen)
    return FullGraphExecution(
        module=prepared["module"],
        definition=definition,
        symbols=symbols,
        guards=guards,
        dynamic=True,
        frozen=frozen,
        default_device=default_device,
        _plan_kind=prepared["kind"],
        _plan=prepared.get("backed"),
        _live_names=prepared.get("live_names", ()),
        _original_input_count=len(entries),
        _prepared=prepared,
    )


def tensor_bytes(value: Any) -> int:
    import torch

    seen: set[tuple[int, int, int]] = set()

    def visit(obj: Any) -> int:
        if torch.is_tensor(obj):
            key = (
                obj.untyped_storage().data_ptr(),
                obj.untyped_storage().nbytes(),
                obj.storage_offset(),
            )
            if key in seen:
                return 0
            seen.add(key)
            return obj.nelement() * obj.element_size()
        if isinstance(obj, dict):
            return sum(visit(v) for v in obj.values())
        if isinstance(obj, (list, tuple)):
            return sum(visit(v) for v in obj)
        return 0

    return visit(value)
