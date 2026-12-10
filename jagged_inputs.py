"""Valid synthetic lengths and offsets for the inputs of jagged ops.

A jagged op reads segments of a values tensor through a lengths or offsets
input. Uniform random integers are not valid there: offsets must start at 0,
never decrease and end at the values length, and lengths must add up to it.
``jagged_input_specs`` finds, from the graph alone, which graph inputs feed
which jagged op and with what total, and returns a generator spec for each.
A jagged op is covered when every lengths/offsets operand it reads traces
back (through views, casts and complete cumsums) to a graph input whose
constraints all agree; a graph whose jagged nodes are all covered no longer
needs to be held at its production time.

The values are synthetic: segment lengths are drawn from a registered
distribution ("uniform" by default), so the kernels run valid work, but not
production's length distribution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

LENGTHS_KIND = "jagged_lengths"
OFFSETS_KIND = "jagged_offsets"
JAGGED_KINDS = frozenset({LENGTHS_KIND, OFFSETS_KIND})
DEFAULT_DISTRIBUTION = "uniform"


def _uniform_lengths(count: int, total: int, params: dict) -> Any:
    """Segment lengths of ``count`` segments adding up to ``total``: the gaps
    between sorted uniform cut points in [0, total]."""
    import torch

    cuts = torch.randint(0, total + 1, (max(count - 1, 0),), dtype=torch.int64).sort().values
    bounds = torch.cat([torch.zeros(1, dtype=torch.int64), cuts,
                        torch.full((1,), total, dtype=torch.int64)])
    return bounds.diff()


# family -> fn(count, total, params) -> int64 lengths (CPU, length ``count``,
# adding up to ``total``). A generator's "distribution" is a family name or
# {"family": name, **params}. Draw from the global torch RNG so seeded runs
# repeat.
LENGTHS_DISTRIBUTIONS: dict[str, Callable[[int, int, dict], Any]] = {
    DEFAULT_DISTRIBUTION: _uniform_lengths,
}


def register_lengths_distribution(name: str, fn: Callable[[int, int, dict], Any]) -> None:
    LENGTHS_DISTRIBUTIONS[name] = fn


def _cap(lengths: Any, max_len: int) -> Any:
    """Move lengths above ``max_len`` into segments with room, keeping the
    total. Callers check that count * max_len >= total."""
    import torch

    over = (lengths - max_len).clamp(min=0)
    lengths = lengths - over
    excess = int(over.sum())
    if excess:
        order = torch.randperm(lengths.numel())
        room = (max_len - lengths)[order]
        before = room.cumsum(0) - room
        lengths[order] += (excess - before).clamp(min=0).minimum(room)
    return lengths


def make_lengths(count: int, total: int, max_len: int | None = None,
                 distribution: str | dict = DEFAULT_DISTRIBUTION) -> Any:
    """int64 CPU lengths: ``count`` non-negative values adding up to
    ``total``, none above ``max_len`` when that is feasible."""
    import torch

    if count <= 0:
        if total:
            raise ValueError(f"no segments to hold a total of {total}")
        return torch.zeros(0, dtype=torch.int64)
    params = dict(distribution) if isinstance(distribution, dict) else {"family": distribution}
    family = params.pop("family")
    lengths = LENGTHS_DISTRIBUTIONS[family](count, total, params).to(torch.int64)
    if max_len is not None and count * max_len >= total:
        lengths = _cap(lengths, max_len)
    if lengths.numel() != count or int(lengths.sum()) != total or bool((lengths < 0).any()):
        raise ValueError(f"distribution {family!r} returned invalid lengths")
    return lengths


def _resolve_ref(ref: dict, by_name: dict) -> int:
    if "sym" in ref and ref["sym"] in by_name:
        return int(by_name[ref["sym"]]["value"])
    if "size" in ref and ref["size"][0] in by_name:
        name, dim = ref["size"]
        return int(by_name[name]["shape"][dim])
    return int(ref["value"])


def resolve_total(gen: dict, specs: list[dict]) -> int:
    """Resolve the total at this shape point, or use its captured value."""
    return _resolve_ref(gen["total"], {spec.get("name"): spec for spec in specs})


def resolve_max_len(gen: dict, specs: list[dict]) -> int | None:
    """Take the tightest cap after resolving each bound at this shape point."""
    caps = gen.get("max_len")
    if isinstance(caps, list):
        by_name = {spec.get("name"): spec for spec in specs}
        return min(_resolve_ref(ref, by_name) for ref in caps)
    return caps


def make_jagged_tensor(gen: dict, shape: tuple, dtype: Any, device: Any) -> Any:
    """Lengths or offsets for a generator; its total is ``total_value`` when
    resolved against the graph's other inputs, else the captured one."""
    import torch
    from torch._guards import detect_fake_mode

    if len(shape) != 1:
        raise ValueError(f"{gen['kind']} inputs must be 1-D, got shape {shape}")
    if detect_fake_mode() is not None:
        return torch.empty(shape, dtype=dtype, device=device)
    count = shape[0] if gen["kind"] == LENGTHS_KIND else shape[0] - 1
    total = int(gen["total_value"] if "total_value" in gen else resolve_total(gen, []))
    # max_len truncates the output of ops like jagged_to_padded_dense, so
    # longer segments are legal: make_lengths applies it only when feasible.
    max_len = resolve_max_len(gen, [])
    lengths = make_lengths(count, total, max_len,
                           gen.get("distribution", DEFAULT_DISTRIBUTION))
    if gen["kind"] == OFFSETS_KIND:
        lengths = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)])
    return lengths.to(dtype=dtype, device=device)


# Graph analysis.

# (namespace, op name) -> fn(node) -> [(operand, kind, total, max_len)] or
# None when the node's jagged inputs cannot be constrained. ``operand`` is
# an fx.Node, ``kind`` is "lengths" or "offsets", ``total`` is an fx.Node /
# SymInt / int, ``max_len`` an int or None.
JaggedRule = Callable[[Any], "list[tuple[Any, str, Any, Any]] | None"]


def _arg(node, index, name, default=None):
    if len(node.args) > index:
        return node.args[index]
    return node.kwargs.get(name, default)


def _rows(node):
    val = getattr(node, "meta", {}).get("val")
    return val.shape[0] if val is not None and len(val.shape) else None


def _dim(node, d):
    val = getattr(node, "meta", {}).get("val")
    return val.shape[d] if val is not None and len(val.shape) > d else None


def _single(offsets):
    return offsets[0] if isinstance(offsets, (list, tuple)) and len(offsets) == 1 else None


def _per_element_repeats(node, repeats):
    import torch

    val = getattr(repeats, "meta", {}).get("val")
    operand = _arg(node, 0, "self")
    values = getattr(operand, "meta", {}).get("val")
    dim = _arg(node, 2, "dim")
    if not isinstance(val, torch.Tensor) or val.ndim != 1:
        return False
    if not isinstance(values, torch.Tensor) or (dim is not None and not isinstance(dim, int)):
        return False
    if dim is not None and not -values.ndim <= dim < values.ndim:
        return False
    count = val.shape[0]
    extent = values.numel() if dim is None else values.shape[dim]
    count = count.node.expr if isinstance(count, torch.SymInt) else count
    extent = extent.node.expr if isinstance(extent, torch.SymInt) else extent
    # A singleton can broadcast; only support a repeat for each input element.
    return count != 1 and count == extent


def _repeat_interleave(node):
    size = node.kwargs.get("output_size")
    overload = getattr(node.target, "_overloadname", None)
    if overload == "Tensor":
        repeats = _arg(node, 0, "repeats")
    elif overload == "self_Tensor":
        repeats = _arg(node, 1, "repeats")
        if not _per_element_repeats(node, repeats):
            return None
    else:
        return None
    if size is None or repeats is None:
        return None
    return [(repeats, "lengths", size, None)]


def _pack_segments(node):
    values, lengths, max_length = (_arg(node, i, n) for i, n in
                                   ((0, "t_in"), (1, "lengths"), (2, "max_length")))
    return [(lengths, "lengths", _rows(values), max_length)]


def _jagged_to_padded_dense(node):
    values, offsets, max_lengths = (_arg(node, i, n) for i, n in
                                    ((0, "values"), (1, "offsets"), (2, "max_lengths")))
    offsets = _single(offsets)
    max_len = _single(max_lengths)
    if offsets is None or max_len is None:
        return None
    return [(offsets, "offsets", _rows(values), max_len)]


def _jagged_to_padded_dense_backward(node):
    grad, offsets, total = (_arg(node, i, n) for i, n in
                            ((0, "grad_output"), (1, "offsets"), (2, "total_L")))
    offsets = _single(offsets)
    if offsets is None or total is None:
        return None
    return [(offsets, "offsets", total, _dim(grad, 1))]


def _dense_to_jagged(node):
    dense, offsets, total = (_arg(node, i, n) for i, n in
                             ((0, "dense"), (1, "offsets"), (2, "total_L")))
    offsets = _single(offsets)
    if offsets is None or total is None:
        return None
    return [(offsets, "offsets", total, _dim(dense, 1))]


def _cumsum(node):
    # Valid for any input; a consumer that reads its output as offsets
    # constrains its input through _source.
    return []


JAGGED_RULES: dict[tuple[str, str], JaggedRule] = {
    ("aten", "repeat_interleave"): _repeat_interleave,
    ("fbgemm", "asynchronous_complete_cumsum"): _cumsum,
    ("fbgemm", "asynchronous_exclusive_cumsum"): _cumsum,
    ("fbgemm", "dense_to_jagged"): _dense_to_jagged,
    ("fbgemm", "dense_to_jagged_forward"): _dense_to_jagged,
    ("fbgemm", "jagged_to_padded_dense"): _jagged_to_padded_dense,
    ("fbgemm", "jagged_to_padded_dense_backward"): _jagged_to_padded_dense_backward,
    ("fbgemm", "jagged_to_padded_dense_forward"): _jagged_to_padded_dense,
    ("fbgemm", "pack_segments"): _pack_segments,
}

# User-Triton launches: kernel name (without a capture's "_<idx>" suffix) ->
# fn(node, kernel, constant_args) -> constraints like a JaggedRule, for
# kernels that read lengths/offsets. A graph names a launch's kernel only by
# its kernel_side_table index, so the kernels come from the graph module's
# meta[JAGGED_KERNELS_KEY] (an object with ``kernels`` {kernel_idx: kernel}
# and ``constant_args`` {constant_args_idx: dict}, like
# user_triton.TrustedKernels), which the loader attaches only for kernels it
# checked against reviewed source. A covered launch records the kernel name
# it was judged as (``JaggedInputs.launches``).
KernelJaggedRule = Callable[[Any, Any, dict], "list[tuple[Any, str, Any, Any]] | None"]
KERNEL_JAGGED_RULES: dict[str, KernelJaggedRule] = {}
JAGGED_KERNELS_KEY = "better_benchmark_jagged_kernels"


def user_triton_launch(node) -> tuple[str, Any, dict] | None:
    """(kernel name without a "_<idx>" suffix, kernel, constant args) of a
    user-Triton launch node whose kernel and constant args its graph module's
    meta[JAGGED_KERNELS_KEY] holds; None otherwise."""
    import re

    import torch
    from replay_dependencies import USER_TRITON_HOPS

    target = getattr(node, "target", None)
    if not (getattr(node, "op", None) == "call_function"
            and isinstance(target, torch._ops.HigherOrderOperator)
            and target.name() in USER_TRITON_HOPS):
        return None
    module = node.graph.owning_module
    kernels = (getattr(module, "meta", None) or {}).get(JAGGED_KERNELS_KEY)
    kernel_idx, constant_args_idx = node.kwargs.get("kernel_idx"), node.kwargs.get("constant_args_idx")
    if kernels is None or kernel_idx not in kernels.kernels or constant_args_idx not in kernels.constant_args:
        return None
    kernel = fn = kernels.kernels[kernel_idx]
    while not hasattr(fn, "arg_names") and hasattr(fn, "fn"):
        fn = fn.fn
    name = getattr(getattr(fn, "fn", fn), "__name__", None)
    if name is None:
        return None
    return re.sub(r"_\d+$", "", name), kernel, dict(kernels.constant_args[constant_args_idx])


def _rule_for(node) -> Callable[[Any], Any] | None:
    rule = JAGGED_RULES.get(_op(node))
    if rule is not None:
        return rule
    launch = user_triton_launch(node)
    if launch is None or launch[0] not in KERNEL_JAGGED_RULES:
        return None
    name, kernel, constant_args = launch
    return lambda n: KERNEL_JAGGED_RULES[name](n, kernel, constant_args)


_PASSTHROUGH = frozenset({
    "view", "reshape", "_to_copy", "clone", "alias", "contiguous", "squeeze",
    "unsqueeze", "convert_element_type", "flatten",
})
_COMPLETE_CUMSUM = ("fbgemm", "asynchronous_complete_cumsum")


def _op(node):
    target = getattr(node, "target", None)
    namespace = getattr(target, "namespace", None)
    packet = getattr(target, "overloadpacket", None)
    name = getattr(packet, "__name__", "").split(".")[-1]
    return (namespace, name) if namespace else None


def _source(node, kind):
    """(placeholder, kind) that ``node`` reads as ``kind``, following views,
    casts and complete cumsums (offsets = complete_cumsum(lengths)); None
    when it is computed in the graph."""
    while getattr(node, "op", None) == "call_function":
        op = _op(node)
        if op is None:
            return None
        if op[1] in _PASSTHROUGH and op[0] in ("aten", "prims"):
            node = node.args[0]
        elif op == _COMPLETE_CUMSUM and kind == "offsets":
            node, kind = node.args[0], "lengths"
        else:
            return None
    if getattr(node, "op", None) != "placeholder":
        return None
    return node, kind


def _hint(value, symbol_values=None):
    """Concrete value of an int, SymInt or node holding one; an unbacked
    SymInt is evaluated with ``symbol_values`` ({symbol: captured value} of
    graph inputs)."""
    if isinstance(value, int):
        return value
    import torch

    val = value.meta.get("val") if hasattr(value, "meta") else value
    if isinstance(val, int):
        return val
    if isinstance(val, torch.SymInt):
        expr = val.node.expr
        if expr.is_number:
            return int(expr)
        if val.node.hint is not None or not symbol_values:
            return val.node.hint
        import sympy

        expr = sympy.sympify(expr.xreplace({k: sympy.Integer(v) for k, v in symbol_values.items()}))
        return int(expr) if expr.is_number else None
    return None


def _total_ref(total, placeholders, symbol_values=None):
    """JSON reference to a scalar that is constant or follows a graph input."""
    import torch

    hint = _hint(total, symbol_values)
    if hint is None:
        return None
    ref = {"value": int(hint)}
    val = total.meta.get("val") if hasattr(total, "meta") else total
    if isinstance(val, torch.SymInt) and not val.node.expr.is_number:
        expr = val.node.expr
        for node in placeholders:
            pval = node.meta.get("val")
            if isinstance(pval, torch.SymInt) and pval.node.expr == expr:
                return {"sym": node.name, **ref}
        for node in placeholders:
            pval = node.meta.get("val")
            if isinstance(pval, torch.Tensor):
                for d, size in enumerate(pval.shape):
                    if isinstance(size, torch.SymInt) and size.node.expr == expr:
                        return {"size": [node.name, d], **ref}
        return None
    return ref


@dataclass
class JaggedInputs:
    specs: dict[str, dict] = field(default_factory=dict)
    covered: set = field(default_factory=set)
    uncovered: set = field(default_factory=set)
    # Covered user-Triton launch node -> the kernel name it was judged as.
    launches: dict = field(default_factory=dict)


def jagged_input_specs(gm, jagged_nodes, *, distribution=DEFAULT_DISTRIBUTION,
                       grouped_inputs=frozenset(), symbol_values=None) -> JaggedInputs:
    """Generator specs for the graph inputs that ``jagged_nodes`` read as
    lengths/offsets, and which of those nodes they cover. Inputs in
    ``grouped_inputs`` (views of one storage) are never constrained.
    ``symbol_values`` gives the captured values of graph-input symbols the
    trace left unbacked."""
    import torch

    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    result = JaggedInputs()
    wanted: dict[Any, list] = {}
    for node in jagged_nodes:
        rule = _rule_for(node)
        constraints = rule(node) if rule is not None else None
        if constraints is None:
            result.uncovered.add(node)
            continue
        resolved = []
        for operand, kind, total, max_len in constraints:
            source = _source(operand, kind)
            ref = _total_ref(total, placeholders, symbol_values) if total is not None else None
            cap = _total_ref(max_len, placeholders, symbol_values) if max_len is not None else None
            if source is None or ref is None or (max_len is not None and cap is None):
                resolved = None
                break
            resolved.append((source, ref, cap))
        if resolved is None:
            result.uncovered.add(node)
            continue
        for (placeholder, kind), ref, cap in resolved:
            wanted.setdefault(placeholder, []).append((node, kind, ref, cap))
        result.covered.add(node)

    for placeholder, uses in wanted.items():
        val = placeholder.meta.get("val")
        kinds = {kind for _, kind, _, _ in uses}
        total = uses[0][2]
        caps = [cap for _, _, _, cap in uses if cap is not None]
        ok = (
            isinstance(val, torch.Tensor)
            and val.dim() == 1
            and not val.dtype.is_floating_point
            and val.dtype != torch.bool
            and tuple(val.stride()) == (1,)
            and placeholder.name not in grouped_inputs
            and len(kinds) == 1
            and all(ref == total for _, _, ref, _ in uses)
        )
        max_len = min((cap["value"] for cap in caps), default=None)
        if not ok:
            for node, *_ in uses:
                result.covered.discard(node)
                result.uncovered.add(node)
            continue
        result.specs[placeholder.name] = {
            "kind": LENGTHS_KIND if kinds == {"lengths"} else OFFSETS_KIND,
            "total": total,
            "max_len": caps if any(len(cap) > 1 for cap in caps) else max_len,
            "distribution": distribution,
        }
    # A node is covered only if every input it constrains was kept.
    for placeholder, uses in wanted.items():
        if placeholder.name not in result.specs:
            for node, *_ in uses:
                result.covered.discard(node)
                result.uncovered.add(node)
    result.covered -= result.uncovered
    for node in result.covered:
        launch = user_triton_launch(node)
        if launch is not None:
            result.launches[node] = launch[0]
    return result

