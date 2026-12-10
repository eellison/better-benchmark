import sys
from operator import mul
from pathlib import Path

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import capture_hook
import jagged_inputs
from full_graph_harness import graph_constraints_from_gm, make_inputs_from_full_graph_specs
from input_codec import compact_from_spec, spec_from_compact
from jagged_inputs import (
    JAGGED_RULES,
    LENGTHS_KIND,
    OFFSETS_KIND,
    jagged_input_specs,
    make_jagged_tensor,
    make_lengths,
    register_lengths_distribution,
)
from mask_rules import register_mask_ops


@torch.library.custom_op("bbjag::to_padded", mutates_args=())
def _to_padded(values: torch.Tensor, offsets: torch.Tensor, max_len: int) -> torch.Tensor:
    return values.new_zeros(offsets.numel() - 1, max_len)


@_to_padded.register_fake
def _(values, offsets, max_len):
    return values.new_empty(offsets.shape[0] - 1, max_len)


register_mask_ops({"jagged": [{"namespace": "bbjag", "pattern": "to_padded"}]})
JAGGED_RULES[("bbjag", "to_padded")] = lambda node: [
    (node.args[1], "offsets", node.args[0].meta["val"].shape[0], node.args[2])]


def _assert_valid_offsets(offsets, total):
    assert offsets[0] == 0
    assert bool((offsets.diff() >= 0).all())
    assert offsets[-1] == total


def test_lengths_add_up_and_respect_a_feasible_cap():
    torch.manual_seed(0)
    lengths = make_lengths(64, 1000, max_len=20)
    assert lengths.sum() == 1000 and lengths.min() >= 0 and lengths.max() <= 20
    # 64 * 10 < 1000: the cap cannot hold, the total still does.
    assert make_lengths(64, 1000, max_len=10).sum() == 1000
    assert make_lengths(5, 0).tolist() == [0] * 5


def test_custom_distribution_is_used_and_checked():
    register_lengths_distribution(
        "at", lambda n, t, p: torch.tensor([t if i == p["index"] else 0 for i in range(n)]))
    assert make_lengths(4, 9, distribution={"family": "at", "index": 2}).tolist() == [0, 0, 9, 0]
    register_lengths_distribution("bad", lambda n, t, p: torch.ones(n, dtype=torch.int64))
    with pytest.raises(ValueError):
        make_lengths(4, 9, distribution="bad")


def test_offsets_start_at_zero_and_end_at_the_total():
    torch.manual_seed(0)
    gen = {"kind": OFFSETS_KIND, "total_value": 77, "max_len": None}
    offsets = make_jagged_tensor(gen, (11,), torch.int32, "cpu")
    assert offsets.dtype == torch.int32
    _assert_valid_offsets(offsets, 77)


def test_spec_alone_uses_the_captured_total_and_fake_mode_skips_values():
    from full_graph_harness import make_tensor_from_spec
    from torch._subclasses.fake_tensor import FakeTensorMode

    spec = {"kind": "tensor", "name": "o", "shape": [5], "dtype": "int32", "device": "cpu",
            "gen": {"kind": OFFSETS_KIND, "total": {"sym": "s", "value": 30}, "max_len": None,
                    "distribution": "uniform"}}
    _assert_valid_offsets(make_tensor_from_spec(spec, default_device="cpu"), 30)
    offset = make_tensor_from_spec({**spec, "storage_offset": 7}, default_device="cpu")
    assert offset.storage_offset() == 7
    _assert_valid_offsets(offset, 30)
    with FakeTensorMode():
        assert make_tensor_from_spec(spec, default_device="cpu").shape == (5,)


def _graph(fn, *inputs):
    return make_fx(fn, tracing_mode="symbolic")(*inputs)


def _jagged_nodes(gm):
    return [n for n in gm.graph.nodes if "jagged" in capture_hook.mask_reasons(n)]


def test_repeat_interleave_and_cumsum_offsets_get_valid_inputs():
    def fn(lengths, values, offsets):
        rep = torch.ops.aten.repeat_interleave.Tensor(lengths, output_size=values.shape[0])
        padded = torch.ops.bbjag.to_padded(values, offsets.to(torch.int64), 8)
        return values[rep], padded

    gm = _graph(fn, torch.tensor([2, 3, 1]), torch.randn(6), torch.tensor([0, 2, 5, 6]))
    jagged = jagged_input_specs(gm, _jagged_nodes(gm))
    assert not jagged.uncovered
    specs = jagged.specs
    assert specs["lengths_1"]["kind"] == LENGTHS_KIND
    assert specs["offsets_1"]["kind"] == OFFSETS_KIND and specs["offsets_1"]["max_len"] == 8
    assert specs["lengths_1"]["total"] == specs["offsets_1"]["total"] == {"size": ["values_1", 0], "value": 6}
    assert capture_hook.graph_mask(gm) == {"reasons": ["jagged"], "scope": "graph"}
    assert capture_hook.graph_mask(gm, jagged) is None

    payload = graph_constraints_from_gm(gm, jagged_specs=specs)
    entries = [compact_from_spec(s, include_name=True) for s in payload["inputs"]]
    input_specs = [spec_from_compact(e) for e in entries]
    for spec in input_specs:
        if spec.get("kind") == "tensor":
            spec["device"] = "cpu"
            for key in ("symbolic", "storage_nbytes", "storage_nbytes_expr"):
                spec.pop(key, None)
    # A different point: the totals follow the values input.
    input_specs[0]["shape"] = [10]
    input_specs[1]["shape"] = [40]
    input_specs[2]["shape"] = [11]
    torch.manual_seed(0)
    lengths, values, offsets = make_inputs_from_full_graph_specs(input_specs, default_device="cpu")[:3]
    assert lengths.sum() == 40 and lengths.min() >= 0
    _assert_valid_offsets(offsets, 40)
    assert offsets.diff().max() <= 8


@pytest.mark.parametrize("keyword", [False, True])
def test_self_tensor_repeat_interleave_constrains_repeats_not_self(keyword):
    graph = torch.fx.Graph()
    values, repeats = graph.placeholder("values"), graph.placeholder("repeats")
    values.meta["val"] = torch.tensor([11, 12, 13])
    repeats.meta["val"] = torch.tensor([1, 3, 2])
    target = torch.ops.aten.repeat_interleave.self_Tensor
    if keyword:
        op = graph.call_function(target, kwargs={"self": values, "repeats": repeats, "output_size": 6})
    else:
        op = graph.call_function(target, (values, repeats), {"output_size": 6})
    graph.output(op)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    jagged = jagged_input_specs(gm, [op])
    assert jagged.covered == {op}
    assert jagged.specs.keys() == {"repeats"}
    generated = make_jagged_tensor(jagged.specs["repeats"], (3,), torch.int64, "cpu")
    assert generated.sum() == 6
    assert target(values.meta["val"], generated, output_size=6).numel() == 6

    repeats.meta["val"] = torch.tensor([2])
    broadcast = jagged_input_specs(gm, [op])
    assert broadcast.uncovered == {op}
    assert not broadcast.specs


def test_symbolic_caps_resolve_at_replay_and_apply_only_when_feasible(monkeypatch):
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    graph = torch.fx.Graph()
    offsets, values, cap = (graph.placeholder(name) for name in ("offsets", "values", "cap"))
    offsets.meta["val"] = torch.tensor([0, 2, 6])
    values.meta["val"] = torch.zeros(6)
    u = ShapeEnv().create_unbacked_symint()
    cap.meta["val"] = u
    target = torch.ops.bbjag.to_padded.default
    dynamic = graph.call_function(target, (values, offsets, cap))
    static = graph.call_function(target, (values, offsets, 4))
    graph.output((dynamic, static))
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    monkeypatch.setitem(
        jagged_inputs.LENGTHS_DISTRIBUTIONS, "peaked", lambda n, t, _: torch.tensor([t] + [0] * (n - 1))
    )

    jagged = jagged_input_specs(gm, [dynamic, static], distribution="peaked", symbol_values={u.node.expr: 5})
    assert jagged.covered == {dynamic, static}
    spec = {"kind": "tensor", "name": "offsets", "shape": [3], "dtype": "int64", "device": "cpu",
            "gen": jagged.specs["offsets"]}
    spec = spec_from_compact(compact_from_spec(spec, include_name=True))
    for cap_value, expected in [(3, [0, 3, 6]), (5, [0, 4, 6])]:
        actual, _ = make_inputs_from_full_graph_specs([spec, {"kind": "symint", "name": "cap", "value": cap_value}])
        assert actual.tolist() == expected
    # max_len only truncates the output: a cap the total cannot fit under is
    # ignored, so the lengths still add up to the real total.
    actual, _ = make_inputs_from_full_graph_specs([spec, {"kind": "symint", "name": "cap", "value": 2}])
    assert actual.tolist() == [0, 6, 6]

    infeasible = jagged_input_specs(gm, [dynamic, static], symbol_values={u.node.expr: 2})
    assert infeasible.covered == {dynamic, static}
    assert capture_hook.graph_mask(gm, infeasible) is None


def test_symbolic_total_with_no_matching_input_stays_masked():
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    graph = torch.fx.Graph()
    repeats, size = graph.placeholder("repeats"), graph.placeholder("size")
    repeats.meta["val"] = torch.tensor([2, 4])
    u = ShapeEnv().create_unbacked_symint()
    size.meta["val"] = u
    total = graph.call_function(mul, (2, size))
    total.meta["val"] = 2 * u
    op = graph.call_function(torch.ops.aten.repeat_interleave.Tensor, (repeats,), {"output_size": total})
    graph.output(op)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)

    jagged = jagged_input_specs(gm, [op], symbol_values={u.node.expr: 3})
    assert jagged.uncovered == {op}
    assert not jagged.specs
    assert capture_hook.graph_mask(gm, jagged) == {"reasons": ["jagged"], "scope": "graph"}


def test_input_read_two_ways_stays_masked():
    def fn(lengths, values):
        rep = torch.ops.aten.repeat_interleave.Tensor(lengths, output_size=values.shape[0])
        return values[rep], torch.ops.bbjag.to_padded(values, lengths, 4)

    gm = _graph(fn, torch.tensor([2, 0, 2, 2]), torch.randn(6))
    jagged = jagged_input_specs(gm, _jagged_nodes(gm))
    assert not jagged.specs and not jagged.covered
    assert capture_hook.graph_mask(gm, jagged) == {"reasons": ["jagged"], "scope": "graph"}


def test_computed_offsets_stay_masked():
    def fn(values, x):
        offsets = torch.cumsum(x, 0)
        return torch.ops.bbjag.to_padded(values, offsets, 4)

    gm = _graph(fn, torch.randn(6), torch.tensor([0, 1, 2]))
    jagged = jagged_input_specs(gm, _jagged_nodes(gm))
    assert not jagged.specs and jagged.uncovered


def test_unknown_jagged_op_stays_masked():
    nodes = [object()]
    jagged = jagged_input_specs(_graph(lambda x: x + 1, torch.ones(2)), nodes)
    assert jagged.uncovered == set(nodes)


def test_unbacked_input_symbol_total_uses_its_captured_value():
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    u = ShapeEnv().create_unbacked_symint()
    graph = torch.fx.Graph()
    n = graph.placeholder("n")
    n.meta["val"] = u
    assert jagged_inputs._total_ref(u, [n]) is None
    assert jagged_inputs._total_ref(u, [n], {u.node.expr: 7}) == {"sym": "n", "value": 7}
    assert jagged_inputs._hint(u * 2, {u.node.expr: 7}) == 14


def bbjag_kernel_3(Offsets, Values, Out, BLOCK):
    pass


def _launch_graph(*, attach=True):
    """A graph with one user-Triton launch of ``bbjag_kernel_3`` reading
    offsets of a values input; ``attach`` gives the graph module the kernel
    the way a loader that checked it does."""
    from types import SimpleNamespace

    from torch._higher_order_ops.triton_kernel_wrap import triton_kernel_wrapper_functional

    graph = torch.fx.Graph()
    offsets, values = graph.placeholder("offsets"), graph.placeholder("values")
    offsets.meta["val"] = torch.zeros(5, dtype=torch.int64)
    values.meta["val"] = torch.zeros(12, 3)
    launch = graph.call_function(triton_kernel_wrapper_functional, kwargs={
        "kernel_idx": 3, "constant_args_idx": 5, "grid": [(4, 1, 1)],
        "tma_descriptor_metadata": {},
        "kwargs": {"Offsets": offsets, "Values": values, "Out": values},
        "tensors_to_clone": ["Out"],
    })
    graph.output(launch)
    gm = torch.fx.GraphModule(torch.nn.Module(), graph)
    if attach:
        gm.meta[jagged_inputs.JAGGED_KERNELS_KEY] = SimpleNamespace(
            kernels={3: bbjag_kernel_3}, constant_args={5: {"BLOCK": 4}})
    return gm, launch


def _offsets_rule(node, kernel, constant_args):
    args = node.kwargs["kwargs"]
    return [(args["Offsets"], "offsets", args["Values"].meta["val"].shape[0], constant_args["BLOCK"])]


def test_user_triton_launch_with_a_kernel_rule_is_covered_under_its_name(monkeypatch):
    monkeypatch.setitem(jagged_inputs.KERNEL_JAGGED_RULES, "bbjag_kernel", _offsets_rule)
    gm, launch = _launch_graph()
    jagged = capture_hook.graph_jagged_inputs(gm)
    assert jagged.covered == {launch} and not jagged.uncovered
    assert jagged.launches == {launch: "bbjag_kernel"}
    assert jagged.specs["offsets"] == {"kind": OFFSETS_KIND, "total": {"value": 12}, "max_len": 4,
                                       "distribution": "uniform"}


def test_user_triton_launch_without_a_rule_or_an_attached_kernel_is_left_alone(monkeypatch):
    gm, launch = _launch_graph()
    assert not capture_hook._has_kernel_jagged_rule(launch)
    monkeypatch.setitem(jagged_inputs.KERNEL_JAGGED_RULES, "bbjag_kernel", _offsets_rule)
    gm, launch = _launch_graph(attach=False)
    assert not capture_hook._has_kernel_jagged_rule(launch)
    jagged = capture_hook.graph_jagged_inputs(gm)
    assert not jagged.covered and not jagged.uncovered and not jagged.specs


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_upstream_refinement_keeps_our_jagged_generators():
    # full_graph_inputs.refine_unobserved_inputs re-infers unpinned integer inputs; ours are pinned.
    import full_graph_inputs
    from test_full_graph_inputs import SRC, _unobserved_specs

    specs = _unobserved_specs()
    ours = {"kind": LENGTHS_KIND, "total": {"value": 10}, "max_len": None, "distribution": "uniform"}
    specs[0].update(gen=ours, generator=ours, constraint_source="jagged_inputs")
    refined = full_graph_inputs.refine_unobserved_inputs(SRC, specs)
    assert refined[0]["gen"] == ours


def test_repro_configs_resolve_symbolic_caps():
    from repro_harness import make_inputs_from_config

    gen = {"kind": jagged_inputs.OFFSETS_KIND, "total": {"size": ["values", 0], "value": 6},
           "max_len": [{"sym": "cap", "value": 5}], "distribution": "uniform"}
    config = {"inputs": [
        {"name": "values", "kind": "tensor", "shape": [6], "dtype": "float32", "device": "cpu"},
        {"name": "offsets", "kind": "tensor", "shape": [3], "dtype": "int64", "device": "cpu", "gen": gen},
        {"name": "cap", "kind": "symint", "value": 5},
    ]}
    offsets = make_inputs_from_config(config)[1]
    assert offsets[0] == 0 and offsets[-1] == 6
