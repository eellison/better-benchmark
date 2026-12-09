"""Focused tests for recapturing from saved full_graph artifacts.

Usage:
    python scripts/test_recapture_full_graphs.py
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

import recapture_full_graphs as recapture
from full_graph_harness import load_graph_class_from_source
from ingest_tlparse import (
    _evaluate_int_expression,
    _parse_input_shapes_from_reader,
    load_graph_module,
)
from capture_hook import _CaptureState
from full_graph_harness import load_full_graph_sidecar
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from saved_graph_replay import (
    _build_symbolic_inputs,
    _sidecar_symbol_definitions,
    _sidecar_symbol_hints,
)


FAKE_FULL_GRAPH = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]"):
        return (torch.ops.aten.relu.default(x),)
"""


FULL_GRAPH_WITH_TENSOR_CONSTANT = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]"):
        _tensor_constant0: "f32[]" = self._tensor_constant0
        lift_fresh_copy: "f32[]" = torch.ops.aten.lift_fresh_copy.default(_tensor_constant0);  _tensor_constant0 = None
        add: "f32[2, 2]" = torch.ops.aten.add.Tensor(x, lift_fresh_copy);  x = lift_fresh_copy = None
        return (add,)
"""


FULL_GRAPH_WITH_PRIMS_FMA = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]", y: "f32[2, 2]", z: "f32[2, 2]"):
        fma: "f32[2, 2]" = torch.ops.prims.fma.default(x, y, z);  x = y = z = None
        return (fma,)
"""


FULL_GRAPH_WITH_STRIDED_INPUT = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 3][1, 2]cpu"):
        add: "f32[2, 3][1, 2]cpu" = torch.ops.aten.add.Tensor(x, 1.0);  x = None
        return (add,)
"""


FULL_GRAPH_WITH_NO_INPUTS = """
class GraphModule(torch.nn.Module):
    def forward(self):
        iota: "i64[4][1]cpu" = torch.ops.prims.iota.default(4, start = 0, step = 1, dtype = torch.int64, device = device(type='cpu'), requires_grad = False)
        add: "i64[4][1]cpu" = torch.ops.aten.add.Tensor(iota, 1);  iota = None
        return (add,)
"""


FULL_GRAPH_WITH_SYM_INPUT = """
class GraphModule(torch.nn.Module):
    def forward(self, s0: "Sym(s0)", x: "f32[2, s0]cpu"):
        view: "f32[2, s0]cpu" = torch.ops.aten.reshape.default(x, [2, s0]);  x = s0 = None
        return (view,)
"""


FULL_GRAPH_SYM_POINTWISE = """
class GraphModule(torch.nn.Module):
    def forward(self, s0: "Sym(s0)", x: "f32[2, s0]cpu"):
        view: "f32[2, s0]cpu" = torch.ops.aten.reshape.default(x, [2, s0]);  x = None
        add: "f32[2, s0]cpu" = torch.ops.aten.add.Tensor(view, 1.0);  view = None
        mul: "f32[2, s0]cpu" = torch.ops.aten.mul.Tensor(add, 2);  add = s0 = None
        return (mul,)
"""


FULL_GRAPH_WITH_FLOORDIV_DIM = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, s0//2]cpu"):
        add: "f32[2, s0//2]cpu" = torch.ops.aten.add.Tensor(x, 1.0);  x = None
        return (add,)
"""


def _write(path: Path, source: str = FAKE_FULL_GRAPH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path


def _without_sources(shapes: dict) -> dict:
    for point in shapes.get("points", []):
        for model in (point.get("models") or {}).values():
            model.pop("occurrence_sources", None)
    return shapes


@instantiate_parametrized_tests
class RecaptureFullGraphsTests(TestCase):
    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    @parametrize("symbolic_stride", [False, True])
    @parametrize("symbolic_mod", [False, True])
    def test_paired_symbolic_graph_survives_capture_and_new_binding(self, tracing_mode, symbolic_stride, symbolic_mod):
        from full_graph_harness import load_full_graph, load_full_graph_definition

        shape = (4, 3) if symbolic_stride else (3, 4)
        stride = (3, 1) if symbolic_stride else (4, 1)
        observed = 7 if symbolic_mod else 3
        dim_expr = "n % 4" if symbolic_mod else "n"
        symbol_expr = "PythonMod(s24, 4)" if symbolic_mod else "s24"
        view = f"[4, {dim_expr}]" if symbolic_stride else f"[{dim_expr}, 4]"
        annotation = f"f32[4, {symbol_expr}][{symbol_expr}, 1]cpu" if symbolic_stride else f"f32[{symbol_expr}, 4][4, 1]cpu"
        runnable = f"""
class Repro(torch.nn.Module):
    def forward(self, n, x):
        return (torch.ops.aten.view.default(x, {view}),)
def load_args(reader):
    buf0 = reader.storage("buf0", torch.float32, 48)
    reader.symint({observed}, expr="s24")  # n
    reader.tensor(buf0, {shape}, {stride})  # x
"""
        annotations = f"""
class GraphModule(torch.nn.Module):
    def forward(self, n: "Sym(s24)", x: "{annotation}"):
        return (torch.ops.aten.view.default(x, {view}),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = root / "fx_graph_runnable.txt"
            annotation_path = root / "inductor_post_grad_graph.txt"
            graph_path.write_text(runnable)
            annotation_path.write_text(annotations)
            gm = load_graph_module(graph_path, annotation_path=annotation_path,
                                   tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"),
                                  validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            captured = load_full_graph_definition(saved)
            self.assertEqual(captured.input_specs[0]["value"], observed)
            sidecar = load_full_graph_sidecar(saved)
            self.assertEqual(sidecar["roundtrip"], "ok")
            size = 2 if tracing_mode == "symbolic" else observed
            dim = size % 4 if symbolic_mod else size
            definition = load_full_graph_definition(saved, symbol_bindings={"s24": size})
            instance, inputs, definition = load_full_graph(definition, default_device="cpu")
            self.assertEqual(inputs[0], size)
            self.assertEqual(inputs[1].shape, (4, dim) if symbolic_stride else (dim, 4))
            self.assertEqual(instance(*inputs)[0], inputs[1])
            if symbolic_stride:
                self.assertEqual(inputs[1].stride(), (dim, 1))
            if tracing_mode == "symbolic":
                self.assertIn("s24", sidecar["symbols"])
            else:
                self.assertFalse(sidecar.get("captured_dynamic"))

    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    def test_native_paired_lambda_graph_survives_capture(self, tracing_mode):
        from full_graph_harness import load_full_graph
        from torch._dynamo.repro.after_aot import save_graph_repro
        from torch.fx.experimental.proxy_tensor import make_fx

        example = torch.ones(2)
        original = make_fx(lambda x: x + 1)(example)
        annotations = original.print_readable(print_output=False, include_stride=True, include_device=True)
        self.assertIn("class <lambda>", annotations)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = root / "runnable.txt"
            with runnable.open("w") as source:
                save_graph_repro(source, original, (example,), "inductor")
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[0].shape, (2,))
            self.assertEqual(instance(*inputs)[0], original(*inputs)[0])
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")

    @parametrize("pairing", ["frozen", "reordered"])
    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    def test_paired_signature_preserves_reader_symbol_bindings(self, pairing, tracing_mode):
        from full_graph_harness import load_full_graph

        source = """s24 = 7
class Repro(torch.nn.Module):
    def forward(self, weight, x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    weight_buf = reader.storage("weight_buf", torch.float32, 4)
    reader.tensor(weight_buf, (1,), (1,))  # weight
    x_buf = reader.storage("x_buf", torch.float32, 48)
    reader.tensor(x_buf, (3, 4), (4, 1))  # x
"""
        weight = ', weight: "f32[1][1]cpu"' if pairing == "reordered" else ""
        annotations = f"""class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[PythonMod(s24, 4), 4][4, 1]cpu"{weight}):
        return (torch.ops.aten.add.Tensor(x, 1),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = _write(root / "runnable.txt", source)
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[0].shape, (3, 4))
            self.assertEqual(instance(*inputs)[0], inputs[0] + 1)
            sidecar = load_full_graph_sidecar(saved)
            if tracing_mode == "symbolic":
                self.assertEqual(sidecar["symbols"]["s24"]["hint"], 7)
            self.assertEqual(sidecar["roundtrip"], "ok")

    def test_paired_stride_only_symbol_survives_capture(self):
        from full_graph_harness import load_full_graph, load_full_graph_definition

        runnable = """
class Repro(torch.nn.Module):
    def forward(self, x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    buf0 = reader.storage("buf0", torch.float32, 80)
    reader.tensor(buf0, (3, 4), (8, 1))  # x
"""
        annotations = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[3, 4][s24, 1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = _write(root / "runnable.txt", runnable)
            annotation_path = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(graph_path, annotation_path=annotation_path, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            self.assertTrue(gm.meta["better_benchmark_captured_dynamic"])
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            definition = load_full_graph_definition(saved, symbol_bindings={"s24": 7})
            instance, inputs, definition = load_full_graph(definition, default_device="cpu")
            self.assertEqual(inputs[0].stride(), (7, 1))
            self.assertEqual(instance(*inputs)[0], inputs[0] + 1)
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")

    @parametrize("observed", [0, 1, 2])
    @parametrize("scalar_input", [False, True])
    @parametrize("bounded", [False, True])
    def test_symbolic_size_boundaries_preserve_observed_points(self, observed, scalar_input, bounded):
        from full_graph_harness import load_full_graph
        from input_codec import _symbol_point_value

        parameter = "n, " if scalar_input else ""
        annotated = 'n: "Sym(s24)", ' if scalar_input else ""
        shape = "n" if scalar_input else "torch.ops.aten.sym_size.int(x, 0)"
        reader_scalar = f'    reader.symint({observed}, expr="s24")  # n' if scalar_input else ""
        operation = (f"torch.ops.aten.sum.default(x) + torch.sym_max({shape}, 1)" if bounded
                     else f"torch.ops.aten.view.default(x, [{shape}, 3])")
        source = f"""
class Repro(torch.nn.Module):
    def forward(self, {parameter}x):
        return ({operation},)
def load_args(reader):
    buf0 = reader.storage("buf0", torch.float32, {observed * 12})
{reader_scalar}
    reader.tensor(buf0, ({observed}, 3), (3, 1))  # x
"""
        annotations = f"""
class GraphModule(torch.nn.Module):
    def forward(self, {annotated}x: "f32[s24, 3][3, 1]cpu"):
        return ({operation},)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = _write(root / "runnable.txt", source)
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            probe = torch.ones(observed, 3)
            probe_args = (observed, probe) if scalar_input else (probe,)
            self.assertEqual(gm(*probe_args)[0], probe.sum() + max(observed, 1) if bounded else probe)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[-1].shape, (observed, 3))
            if scalar_input:
                self.assertEqual(inputs[0], observed)
            self.assertEqual(instance(*inputs)[0], inputs[-1].sum() + max(observed, 1) if bounded else inputs[-1])
            sidecar = load_full_graph_sidecar(saved)
            self.assertEqual(_symbol_point_value(sidecar["symbols"]["s24"]), observed)
            self.assertLessEqual(sidecar["symbols"]["s24"]["range"][0], observed)
            self.assertEqual(sidecar["roundtrip"], "ok")

    @parametrize("observed", [-3, 0, 1, 2])
    @parametrize("bounded", [False, True])
    def test_symbolic_scalar_observations_preserve_signed_values(self, observed, bounded):
        from full_graph_harness import load_full_graph

        factor = "torch.sym_max(n, 1)" if bounded else "n"
        source = f"""
class Repro(torch.nn.Module):
    def forward(self, n, x):
        return (torch.ops.aten.mul.Tensor(x, {factor}),)
def load_args(reader):
    reader.symint({observed}, expr="s24")  # n
    buf0 = reader.storage("buf0", torch.float32, 24)
    reader.tensor(buf0, (2, 3), (3, 1))  # x
"""
        annotations = f"""
class GraphModule(torch.nn.Module):
    def forward(self, n: "Sym(s24)", x: "f32[2, 3][3, 1]cpu"):
        return (torch.ops.aten.mul.Tensor(x, {factor}),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = _write(root / "runnable.txt", source)
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            probe = torch.ones(2, 3)
            self.assertEqual(gm(observed, probe)[0], probe * (max(observed, 1) if bounded else observed))
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[0], observed)
            self.assertEqual(instance(*inputs)[0], inputs[1] * (max(observed, 1) if bounded else observed))
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")

    @parametrize("observed", [0, 1, 2])
    def test_paired_empty_strided_tensor_keeps_recorded_capacity(self, observed):
        from full_graph_harness import load_full_graph
        from input_codec import _symbol_point_value, evaluate_symbolic_entry, spec_from_compact

        capacity = max(12, 4 * (10 * (observed - 1) + 3))
        source = f'''class Repro(torch.nn.Module):
    def forward(self, x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    buf = reader.storage("buf", torch.float32, {capacity})
    reader.tensor(buf, ({observed}, 3), (10, 1))  # x
'''
        annotations = '''class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[s0, 3][10, 1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = _write(root / "runnable.py", source)
            paired = _write(root / "annotations.py", annotations)
            gm = load_graph_module(graph, annotation_path=paired, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[0].shape, (observed, 3))
            self.assertEqual(inputs[0].stride(), (10, 1))
            self.assertEqual(inputs[0].untyped_storage().nbytes(), capacity)
            self.assertEqual(instance(*inputs)[0], inputs[0] + 1)
            self.assertIsNotNone(load_graph_module(Path(saved), tracing_mode="symbolic"))
            partitions = _CaptureState(str(root / "partitions"), validate=False)
            partitions.process_graph(gm)
            self.assertEqual(len(partitions.captured), 1)
            entry = partitions.captured[0]
            bindings = {name: _symbol_point_value(value) for name, value in entry["symbols"].items()}
            spec = spec_from_compact(evaluate_symbolic_entry(entry["inputs"][0], bindings))
            self.assertEqual(spec["shape"], [observed, 3])

    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    @parametrize("pairing", ["reordered", "frozen", "frozen_all", "known_attr"])
    def test_paired_post_grad_signature_controls_ingestion(self, tracing_mode, pairing):
        from full_graph_harness import load_full_graph

        constructor = """
    def __init__(self):
        super().__init__()
        self.register_buffer("_frozen_param0", tensor([[2., 2., 2., 2.], [2., 2., 2., 2.], [2., 2., 2., 2.]]))
""" if pairing == "known_attr" else ""
        source = f"""
class Repro(torch.nn.Module):
{constructor}
    def forward(self, weight, x):
        return (torch.ops.aten.mm.default(x, weight),)
def load_args(reader):
    weight_buf = reader.storage("weight_buf", torch.float32, 48)
    x_buf = reader.storage("x_buf", torch.float32, 24)
    reader.tensor(weight_buf, (3, 4), (4, 1))  # weight
    reader.tensor(x_buf, (2, 3), (3, 1))  # x
"""
        if pairing == "reordered":
            forward = """
    def forward(self, x: "f32[2, 3][3, 1]cpu", weight: "f32[3, 4][4, 1]cpu"):
        return (torch.ops.aten.mm.default(x, weight),)
"""
        else:
            parameter = '' if pairing == "frozen_all" else ', x: "f32[2, 3][3, 1]cpu"'
            frozen_x = '        x: "f32[2, 3][3, 1]cpu" = self._frozen_param1' if pairing == "frozen_all" else ""
            forward = f"""
    def forward(self{parameter}):
{frozen_x}
        weight: "f32[3, 4][4, 1]cpu" = self._frozen_param0
        return (torch.ops.aten.mm.default(x, weight),)
"""
        annotations = """class GraphModule(torch.nn.Module):
""" + forward
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = _write(root / "runnable.txt", source)
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            names = [spec["name"] for spec in definition.input_specs]
            if pairing == "reordered":
                self.assertEqual(names, ["x", "weight"])
                expected = inputs[0] @ inputs[1]
            elif pairing == "frozen_all":
                self.assertEqual(inputs, ())
                expected = torch.zeros(2, 4)
            else:
                self.assertEqual(names, ["x"])
                value = 2 if pairing == "known_attr" else 0
                expected = inputs[0] @ torch.full((3, 4), value, dtype=torch.float32)
            self.assertEqual(instance(*inputs)[0], expected)
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")

            recaptured = load_graph_module(Path(saved), tracing_mode=tracing_mode)
            self.assertIsNotNone(recaptured)
            resaved = state.capture_full_graph(recaptured, validate_partitions=False)
            replay, replay_inputs, replay_definition = load_full_graph(resaved, default_device="cpu")
            if pairing == "known_attr":
                self.assertEqual(replay(*replay_inputs)[0], replay_inputs[0] @ torch.full((3, 4), 2.))

    @parametrize("layout", ["sparse", "overlapping", "contiguous", "tiled"])
    def test_alias_footprints_bound_real_cpu_allocations(self, layout):
        from full_graph_harness import make_inputs_from_full_graph_specs
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch._guards import detect_fake_mode
        from math import prod

        allocation_limit = 20_000 if layout == "overlapping" else 16

        class RejectLargeRealAllocations(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                factories = {"aten::zeros", "aten::empty", "aten::empty_strided", "aten::full", "aten::arange"}
                if detect_fake_mode() is None and func._schema.name in factories:
                    device = (kwargs or {}).get("device")
                    if device is None or torch.device(device).type == "cpu":
                        count = prod(args[0]) if isinstance(args[0], (tuple, list)) else int(args[0])
                        if count > allocation_limit:
                            raise AssertionError(f"unexpected large real allocation: {func}, {args[0]}")
                result = func(*args, **(kwargs or {}))
                if isinstance(result, torch.Tensor) and not isinstance(result, torch._subclasses.fake_tensor.FakeTensor) and result.device.type == "cpu" and result.numel() > allocation_limit:
                    raise AssertionError(f"unexpected large real allocation: {func}, {result.shape}")
                return result

        specs = [{"kind": "tensor", "name": f"x{offset}", "shape": [2],
                  "stride": [1_000_000_000], "storage_offset": offset,
                  "dtype": "int64", "device": "cpu", "alias_group": 0,
                  "generator": {"kind": "constant", "value": offset}}
                 for offset in (0, 1)]
        specs[1]["stride"] = [1_000_000_002]
        if layout == "overlapping":
            specs[0].update(shape=[1_000, 1_000], stride=[2, 3], storage_nbytes=40_000)
            specs[1].update(shape=[1], stride=[1], storage_offset=4_999, storage_nbytes=40_000)
        elif layout == "contiguous":
            for index, spec in enumerate(specs):
                spec.update(shape=[1_000_000_000], stride=[1], storage_offset=index * 1_000_000_000,
                            storage_nbytes=16_000_000_000)
        elif layout == "tiled":
            for index, spec in enumerate(specs):
                spec.update(shape=[16_384, 16_384], stride=[32_768, 1], storage_offset=index * 16_384,
                            storage_nbytes=4_294_967_296)
        from roundtrip_validation import fake_tensor_ctx

        with fake_tensor_ctx():
            with RejectLargeRealAllocations():
                inputs = make_inputs_from_full_graph_specs(specs, default_device="cpu")
            self.assertEqual(inputs[0].stride(), tuple(specs[0]["stride"]))
            self.assertEqual(inputs[1].storage_offset(), specs[1]["storage_offset"])

    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    @parametrize("paired", [False, True])
    @parametrize("scalar_input", [False, True])
    def test_symbolic_reader_offsets_survive_capture(self, tracing_mode, paired, scalar_input):
        from full_graph_harness import load_full_graph, load_full_graph_definition

        scalar_param = "offset, " if scalar_input else ""
        reader_scalar = '    reader.symint(2, expr="s24")  # offset' if scalar_input else ""
        source = f"""s24 = 2
class Repro(torch.nn.Module):
    def forward(self, {scalar_param}x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    buf0 = reader.storage("buf0", torch.float32, 32)
{reader_scalar}
    reader.tensor(buf0, (2,), (1,), storage_offset=s24)  # x
"""
        annotated_param = 'offset: "Sym(s24)", ' if scalar_input else ""
        annotations = f"""
class GraphModule(torch.nn.Module):
    def forward(self, {annotated_param}x: "f32[2][1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = _write(root / "runnable.txt", source)
            annotation_path = _write(root / "annotations.txt", annotations) if paired else None
            gm = load_graph_module(graph_path, annotation_path=annotation_path, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            offset = 4 if tracing_mode == "symbolic" else 2
            definition = load_full_graph_definition(saved, symbol_bindings={"s24": offset})
            instance, inputs, definition = load_full_graph(definition, default_device="cpu")
            self.assertEqual(inputs[-1].storage_offset(), offset)
            self.assertEqual(inputs[-1].untyped_storage().nbytes(), 32)
            self.assertEqual(instance(*inputs)[0], inputs[-1] + 1)
            if scalar_input:
                self.assertEqual(inputs[0], offset)
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")

    @parametrize("transposed", [False, True])
    def test_paired_tensor_attributes_survive_capture_and_recapture(self, transposed):
        annotation = "f32[2, 3][1, 2]cpu" if transposed else "f32[2]"
        source = f"""
class GraphModule(torch.nn.Module):
    def forward(self, x: "{annotation}"):
        frozen: "{annotation}" = self._frozen_param0
        return (torch.ops.aten.add.Tensor(x, frozen),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = root / "graph.txt"
            graph_path.write_text(source)
            gm = load_graph_module(graph_path, annotation_path=graph_path, tracing_mode="real")
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"),
                                  validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            self.assertIsNotNone(load_graph_module(Path(saved)))
            sidecar = load_full_graph_sidecar(saved)
            self.assertIn("_frozen_param0", sidecar["tensor_attrs"])
            if transposed:
                self.assertEqual(sidecar["tensor_attrs"]["_frozen_param0"]["stride"], [1, 2])
                self.assertEqual(sidecar["tensor_attrs"]["_frozen_param0"]["device"], "cpu")
            self.assertEqual(sidecar["roundtrip"], "ok")

    @parametrize("function_name", [
        "acos", "asin", "atan", "cos", "cosh", "log2", "sin", "sinh", "sqrt", "tan", "tanh", "abs", "round", "round_digits",
    ])
    def test_native_symbolic_math_runnable_survives_capture(self, function_name):
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch._dynamo.repro.after_aot import save_graph_repro
        from full_graph_harness import load_full_graph

        if function_name in {"abs", "round", "round_digits"}:
            function = abs if function_name == "abs" else round
            call_name = "_operator_abs(" if function_name == "abs" else "round("
        else:
            function = getattr(torch, f"_sym_{function_name}")
            call_name = f"torch._sym_{function_name}"

        def model(x):
            value = torch.sym_float(x.shape[0])
            if function_name in {"acos", "asin"}:
                value = value / 8
            if function_name in {"abs", "round", "round_digits"}:
                value = -value / 3
            result = function(value, 1) if function_name == "round_digits" else function(value)
            return (x * result,)

        example = torch.ones(4)
        original = make_fx(model, tracing_mode="symbolic")(example)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = root / "runnable.txt"
            with graph_path.open("w") as output:
                save_graph_repro(output, original, (example,), "inductor")
            self.assertIn(call_name, graph_path.read_text())
            gm = load_graph_module(graph_path, tracing_mode="real")
            self.assertIsNotNone(gm)
            self.assertEqual(gm(example), model(example))
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(instance(*inputs), model(inputs[0]))
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")

    @parametrize("memory_format,shape", [
        ("contiguous_format", (2, 3, 4, 5)),
        ("channels_last", (2, 3, 4, 5)),
        ("channels_last_3d", (2, 3, 4, 5, 6)),
        ("preserve_format", (2, 3, 4, 5)),
    ])
    def test_loader_accepts_standard_memory_formats(self, memory_format, shape):
        annotation = ", ".join(map(str, shape))
        source = f"""
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[{annotation}]cpu"):
        return torch.ops.aten.clone.default(x, memory_format=torch.{memory_format})
"""
        graph_cls = load_graph_class_from_source(source, Path("memory_format.py"))
        x = torch.randn(shape)
        expected = x.clone(memory_format=getattr(torch, memory_format))
        result = graph_cls()(x)
        self.assertEqual(result, expected)
        self.assertEqual(result.stride(), expected.stride())

    @parametrize("validate_partitions", [False, True])
    def test_capture_data_dependent_output_shape(self, validate_partitions):
        from torch.fx.experimental.proxy_tensor import make_fx

        from full_graph_harness import instantiate_full_graph, load_full_graph_definition

        x = torch.tensor([0.0, 2.0, 0.0, -1.0])
        gm = make_fx(torch.nonzero, tracing_mode="real")(x)
        with tempfile.TemporaryDirectory() as tmp:
            state = _CaptureState(str(Path(tmp) / "capture"),
                                  graph_dir=str(Path(tmp) / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=validate_partitions)
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")
            definition = load_full_graph_definition(saved)
            instance = instantiate_full_graph(definition, default_device="cpu")
            self.assertEqual(instance(x), torch.nonzero(x))
            y = torch.ones(4)
            self.assertEqual(instance(y), torch.nonzero(y))

    def test_failed_validation_removes_written_artifacts(self):
        from unittest.mock import patch

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        x.meta["val"] = torch.empty(4, dtype=torch.float32)
        out = graph.call_function(torch.ops.aten.relu.default, (x,))
        out.meta["val"] = torch.empty(4, dtype=torch.float32)
        graph.output(out)
        gm = torch.fx.GraphModule({}, graph)
        with tempfile.TemporaryDirectory() as tmp:
            graph_dir = Path(tmp) / "graphs"
            state = _CaptureState(str(Path(tmp) / "capture"),
                                  graph_dir=str(graph_dir), validate=False)

            def reject(graph_path, **kwargs):
                path = Path(graph_path)
                self.assertTrue(path.exists())
                self.assertTrue(path.with_suffix(".meta.json").exists())
                return {"status": "failed", "reason": "rejected graph"}

            with patch("roundtrip_validation.run_write_gate", side_effect=reject):
                with self.assertRaisesRegex(RuntimeError, "rejected graph"):
                    state.capture_full_graph(gm)
            self.assertEqual(list(graph_dir.iterdir()), [])

    def test_disjoint_aliases_support_fake_input_construction(self):
        from full_graph_harness import make_inputs_from_full_graph_specs
        from roundtrip_validation import fake_tensor_ctx

        specs = [
            {"kind": "tensor", "name": f"x{i}", "shape": [4], "stride": [2],
             "dtype": "int64", "device": "cpu", "alias_group": 0,
             "storage_offset": i, "gen": {"kind": "constant", "value": i}}
            for i in range(2)
        ]
        with fake_tensor_ctx():
            inputs = make_inputs_from_full_graph_specs(specs, default_device="cpu")
            self.assertEqual(inputs[0].shape, (4,))
            self.assertEqual(inputs[1].shape, (4,))
            self.assertEqual(inputs[0].stride(), (2,))
            self.assertEqual(inputs[1].storage_offset(), 1)
            self.assertEqual((inputs[0] + inputs[1]).shape, (4,))

    def test_overlapping_alias_ranges_intersect_only_on_shared_elements(self):
        from full_graph_harness import make_inputs_from_full_graph_specs

        specs = [
            {"kind": "tensor", "name": f"x{i}", "shape": [4], "stride": [1],
             "dtype": "int64", "device": "cpu", "alias_group": 0,
             "storage_offset": i * 2, "storage_nbytes": 64,
             "gen": {"kind": "index", "low": low, "high": high}}
            for i, (low, high) in enumerate([(0, 2), (0, 4), (2, 4)])
        ]
        a, b, c = make_inputs_from_full_graph_specs(specs, default_device="cpu")
        self.assertEqual(a[2:], b[:2])
        self.assertEqual(b[2:], c[:2])
        self.assertTrue(bool(((a >= 0) & (a < 2)).all()))
        self.assertTrue(bool(((c >= 2) & (c < 4)).all()))

    @parametrize("record_capacity", [False, True])
    @parametrize("stride", [1, 2])
    @parametrize("generators", [
        ({"kind": "constant", "value": 0}, {"kind": "constant", "value": 1}),
        ({"kind": "index", "low": 0, "high": 4}, {"kind": "index", "low": 4, "high": 8}),
    ])
    def test_disjoint_aliases_have_independent_generators(self, generators, stride, record_capacity):
        from full_graph_harness import make_inputs_from_full_graph_specs

        specs = [
            {"kind": "tensor", "name": f"x{i}", "shape": [4], "stride": [stride],
             "dtype": "int64", "device": "cpu", "alias_group": 0,
             "storage_offset": i * 4 if stride == 1 else i, "gen": gen}
            for i, gen in enumerate(generators)
        ]
        if record_capacity:
            for spec in specs:
                spec["storage_nbytes"] = 64
        inputs = make_inputs_from_full_graph_specs(specs, default_device="cpu")
        self.assertEqual(inputs[0].untyped_storage().data_ptr(),
                         inputs[1].untyped_storage().data_ptr())
        for tensor, gen in zip(inputs, generators):
            if gen["kind"] == "constant":
                self.assertEqual(tensor, torch.full_like(tensor, gen["value"]))
            else:
                self.assertTrue(bool(((tensor >= gen["low"]) & (tensor < gen["high"])).all()))

    @parametrize("expr", ["PythonMod(s24, 4)", "Mod(s24, 4)", "CleanDiv(s24 - 1, 2)"])
    def test_input_writer_uses_supported_symbolic_functions(self, expr):
        self.assertEqual(_evaluate_int_expression(expr, {"s24": 7}), 3)

    def test_int_true_div_requires_an_integral_result(self):
        self.assertEqual(_evaluate_int_expression("IntTrueDiv(8, 2)", {}), 4)
        with self.assertRaisesRegex(ValueError, "not integral"):
            _evaluate_int_expression("IntTrueDiv(7, 2)", {})

    def test_reader_const_preserves_literal_value(self):
        specs = _parse_input_shapes_from_reader(
            """
def load_args(reader):
    reader.const(("mode", 3, True))  # config
"""
        )

        self.assertEqual(specs[0]["value"], ("mode", 3, True))
    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    @parametrize("config,expression", [
        (("mode", 3, True), "config[1]"),
        (["mode", {"scale": 3}], "config[1]['scale']"),
        ({"scale": 3, "flags": [True, False]}, "config['scale']"),
        ((), "1"),
    ])
    def test_structured_reader_constants_survive_capture(self, tracing_mode, config, expression):
        from full_graph_harness import load_full_graph

        source = f"""
class Repro(torch.nn.Module):
    def forward(self, x, config):
        return (torch.ops.aten.add.Tensor(x, {expression}),)
def load_args(reader):
    buf0 = reader.storage("buf0", torch.float32, 8)
    reader.tensor(buf0, (2,), (1,))  # x
    reader.const({config!r})  # config
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph_path = _write(root / "runnable.txt", source)
            gm = load_graph_module(graph_path, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(instance(*inputs)[0], inputs[0] + (1 if config == () else 3))
            self.assertEqual(load_full_graph_sidecar(saved)["roundtrip"], "ok")
            self.assertNotIn("load_args", Path(saved).read_text())
            recaptured = load_graph_module(Path(saved), tracing_mode=tracing_mode)
            self.assertIsNotNone(recaptured)
            resaved = state.capture_full_graph(recaptured, validate_partitions=False)
            replay, replay_inputs, replay_definition = load_full_graph(resaved, default_device="cpu")
            self.assertEqual(replay_inputs[1:], inputs[1:])
            self.assertEqual(replay(*replay_inputs)[0], replay_inputs[0] + (1 if config == () else 3))

    @parametrize("tracing_mode,observed", [(mode, 7) for mode in (None, "real", "fake", "symbolic")] + [("symbolic", 1)])
    @parametrize("config", [(), (1,), [1], {"scale": 1}])
    def test_structured_constants_preserve_symbol_observations(self, tracing_mode, config, observed):
        from full_graph_harness import load_full_graph
        from input_codec import _symbol_point_value

        size = observed + 3
        source = f"""s24 = {observed}
class Repro(torch.nn.Module):
    def forward(self, config, x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    reader.const({config!r})  # config
    buf0 = reader.storage("buf0", torch.float32, {size * 4})
    reader.tensor(buf0, ({size},), (1,))  # x
"""
        annotations = """class GraphModule(torch.nn.Module):
    def forward(self, config, x: "f32[s24 + 3][1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = _write(root / "runnable.txt", source)
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[-1].shape, (size,))
            self.assertEqual(instance(*inputs)[0], inputs[-1] + 1)
            sidecar = load_full_graph_sidecar(saved)
            if tracing_mode == "symbolic":
                self.assertEqual(_symbol_point_value(sidecar["symbols"]["s24"]), observed)
            self.assertEqual(sidecar["roundtrip"], "ok")

    def test_infer_target_preserves_suite_mode_and_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph = _write(
                root / "hf" / "train" / "BertForMaskedLM" / "full_graph_000.py"
            )

            target = recapture.infer_target(graph, models_root=root)

            self.assertEqual(target.suite, "hf")
            self.assertEqual(target.mode, "train")
            self.assertEqual(target.model, "BertForMaskedLM")
            self.assertEqual(target.graph_name, "full_graph_000")

    def test_infer_target_preserves_modeless_suite_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph = _write(root / "vllm" / "facebook_opt-125m" / "full_graph_001.py")

            target = recapture.infer_target(graph, models_root=root)

            self.assertEqual(target.suite, "vllm")
            self.assertIsNone(target.mode)
            self.assertEqual(target.model, "facebook_opt-125m")

    def test_find_full_graphs_accepts_files_and_directories_with_dedupe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            model_dir = root / "torchbench" / "infer" / "alexnet"
            graph0 = _write(model_dir / "full_graph_000.py")
            graph1 = _write(model_dir / "full_graph_001.py")
            _write(model_dir / "region_000_graph.py")

            found = recapture.find_full_graphs([graph0, model_dir], models_root=root)

            self.assertEqual(found, [graph0, graph1])

    def test_dry_run_does_not_load_or_process_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph = _write(root / "timm" / "infer" / "resnet18" / "full_graph_000.py")
            targets = recapture.discover_targets([graph], models_root=root)

            def fail_load(_path):
                raise AssertionError("dry run should not load")

            def fail_process(_gm, _target, _canonical_root):
                raise AssertionError("dry run should not process")

            results = recapture.recapture_targets(
                targets,
                Path(tmp) / "out",
                dry_run=True,
                load_fn=fail_load,
                process_fn=fail_process,
            )

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].ok)
            self.assertEqual(results[0].regions, 0)

    def test_recapture_uses_loader_processor_and_path_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph = _write(
                root / "torchbench" / "train" / "densenet121" / "full_graph_000.py"
            )
            targets = recapture.discover_targets([graph], models_root=root)
            calls = []

            fake_gm = object()

            def load_fn(path):
                calls.append(("load", path))
                return fake_gm

            def process_fn(gm, target, canonical_root):
                calls.append(
                    (
                        "process",
                        gm,
                        target.suite,
                        target.mode,
                        target.model,
                        canonical_root,
                    )
                )
                return 7

            canonical_root = Path(tmp) / "canonical_out"
            results = recapture.recapture_targets(
                targets,
                canonical_root,
                load_fn=load_fn,
                process_fn=process_fn,
            )

            self.assertEqual(results[0].regions, 7)
            self.assertEqual(
                calls,
                [
                    ("load", graph),
                    (
                        "process",
                        fake_gm,
                        "torchbench",
                        "train",
                        "densenet121",
                        canonical_root,
                    ),
                ],
            )

    def test_recapture_records_the_graph_file_and_is_idempotent(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph = _write(root / "hf" / "infer" / "Tiny" / "full_graph_003.py")
            (target,) = recapture.discover_targets([graph], models_root=root)
            canonical_root = Path(tmp) / "out"
            for _ in range(2):
                gm = load_graph_module(graph)
                self.assertGreater(
                    recapture.process_graph_for_target(
                        gm, target, canonical_root, validate=False
                    ),
                    0,
                )
            (shapes_path,) = (canonical_root / "canonical").glob("*/shapes.json")
            (point,) = json.loads(shapes_path.read_text())["points"]
            model = point["models"]["hf/infer/Tiny"]
            self.assertEqual(model["occurrences"], 1)
            (source,) = model["occurrence_sources"]
            self.assertEqual(source["graph"], "full_graph_003.py")
            # A re-trace renumbers node names; they must not pose as the
            # original post-grad names.
            self.assertNotIn("source_node_names", source)
            self.assertTrue(source["retraced_node_names"])

    def test_recapture_validates_by_default_and_can_disable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph = _write(root / "vllm" / "facebook_opt-125m" / "full_graph_000.py")
            targets = recapture.discover_targets([graph], models_root=root)
            calls = []
            original = recapture.process_graph_for_target

            def load_fn(_path):
                return object()

            def fake_process_graph_for_target(_gm, _target, _canonical_root, *, validate):
                calls.append(validate)
                return 1

            recapture.process_graph_for_target = fake_process_graph_for_target
            try:
                recapture.recapture_targets(
                    targets,
                    Path(tmp) / "out",
                    load_fn=load_fn,
                )
                recapture.recapture_targets(
                    targets,
                    Path(tmp) / "out",
                    validate=False,
                    load_fn=load_fn,
                )
            finally:
                recapture.process_graph_for_target = original

            self.assertEqual(calls, [True, False])

    def test_recapture_fail_fast_returns_only_attempted_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph0 = _write(root / "genai" / "KernelA" / "full_graph_000.py")
            graph1 = _write(root / "genai" / "KernelB" / "full_graph_000.py")
            targets = recapture.discover_targets([graph0, graph1], models_root=root)

            def load_fn(_path):
                raise RuntimeError("load failed")

            results = recapture.recapture_targets(
                targets,
                Path(tmp) / "out",
                fail_fast=True,
                load_fn=load_fn,
            )

            self.assertEqual(len(results), 1)
            self.assertFalse(results[0].ok)
            self.assertIn("load failed", results[0].error)

    def test_isolated_recapture_reports_graph_load_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repros" / "models"
            graph = _write(root / "genai" / "Broken" / "full_graph_000.py", "x = 1\n")
            target = recapture.infer_target(graph, models_root=root)

            result = recapture.recapture_target_isolated(
                target,
                Path(tmp) / "out",
                validate=False,
            )

            self.assertFalse(result.ok)
            self.assertIn("graph load returned None", result.error)

    def test_loader_recreates_saved_tensor_constants(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_TENSOR_CONSTANT,
            )

            gm = load_graph_module(graph)

            self.assertIsNotNone(gm)
            self.assertTrue(hasattr(gm, "graph"))

    def test_tensor_attrs_parse_every_torch_dtype_abbreviation(self):
        from torch.utils._dtype_abbrs import dtype_abbrs

        from full_graph_harness import parse_full_graph_tensor_attrs

        for dtype, abbr in dtype_abbrs.items():
            source = f'''
class GraphModule(torch.nn.Module):
    def forward(self):
        _frozen_param0: "{abbr}[2, 2][2, 1]cpu" = self._frozen_param0
        return (_frozen_param0,)
'''
            with self.subTest(abbr=abbr):
                attrs = parse_full_graph_tensor_attrs(source)
                self.assertEqual(attrs["_frozen_param0"]["dtype"], str(dtype).removeprefix("torch."))

    def test_loader_keeps_float8_attribute_dtypes(self):
        source = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]"):
        _frozen_param0: "f8e4m3fn[2, 2][2, 1]cpu" = self._frozen_param0
        to: "f32[2, 2]" = torch.ops.prims.convert_element_type.default(_frozen_param0, torch.float32)
        return (torch.ops.aten.add.Tensor(x, to),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            gm = load_graph_module(_write(Path(tmp) / "full_graph_000.py", source), tracing_mode="fake")
            bogus = load_graph_module(
                _write(Path(tmp) / "full_graph_001.py", source.replace("f8e4m3fn[", "zz9[")),
                tracing_mode="fake",
            )

        self.assertIsNotNone(gm)
        float8 = [n for n in gm.graph.nodes if n.op == "get_attr"]
        self.assertEqual([torch.float8_e4m3fn], [getattr(gm, n.target).dtype for n in float8])
        self.assertIsNone(bogus)

    def test_loader_traces_constant_buffers_registered_in_init(self):
        source = """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_frozen_param0", tensor([2, 0, 1], dtype=torch.int64, device=device(type="cpu")))

    def forward(self, x: "f32[4, 3]"):
        _frozen_param0: "i64[3][1]cpu" = self._frozen_param0
        return (torch.ops.aten.index.Tensor(x, [None, _frozen_param0]),)
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            graphs = [load_graph_module(path, tracing_mode=mode) for mode in ("fake", "symbolic")]

        for gm in graphs:
            self.assertIsNotNone(gm)
            constants = [getattr(gm, n.target) for n in gm.graph.nodes if n.op == "get_attr"]
            self.assertEqual([[2, 0, 1]], [c.tolist() for c in constants])

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_loader_loads_cuda_constant_buffers_before_cuda_init(self):
        # A fresh process: the graph's __init__ is the first CUDA use.
        source = """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("_frozen_param0", tensor([2, 0, 1], dtype=torch.int64, device=device(type="cuda", index=0)))

    def forward(self, x: "f32[4, 3]"):
        _frozen_param0: "i64[3][1]cuda:0" = self._frozen_param0
        return (torch.ops.aten.index.Tensor(x, [None, _frozen_param0]),)
"""
        script = (
            "import sys; from pathlib import Path\n"
            f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'scripts')!r}]\n"
            "import torch; from ingest_tlparse import load_graph_module\n"
            "assert not torch.cuda.is_initialized()\n"
            "gm = load_graph_module(Path(sys.argv[1]), tracing_mode='symbolic')\n"
            "print([getattr(gm, n.target).tolist() for n in gm.graph.nodes if n.op == 'get_attr'])\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            result = subprocess.run(
                [sys.executable, "-c", script, str(path)],
                capture_output=True,
                text=True,
                timeout=600,
            )

        self.assertEqual(0, result.returncode, result.stderr[-2000:])
        self.assertEqual("[[2, 0, 1]]", result.stdout.strip().splitlines()[-1])

    def test_loader_leaves_cuda_uninitialized_for_forward_only_devices(self):
        # forward() names CUDA but __init__ does not: loading must not touch
        # CUDA, so a CPU-only host or a parent that later forks still works.
        source = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[4, 3]"):
        full: "f32[3][1]cuda:0" = torch.ops.aten.full.default([3], 1.0, dtype=torch.float32, layout=torch.strided, device=device(type="cuda", index=0), pin_memory=False)
        return (torch.ops.aten.add.Tensor(x, 1),)
"""
        script = (
            "import os, sys; from pathlib import Path\n"
            "if sys.argv[2:]: os.environ['CUDA_VISIBLE_DEVICES'] = ''\n"
            f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'scripts')!r}]\n"
            "import torch; from ingest_tlparse import load_graph_module\n"
            "assert load_graph_module(Path(sys.argv[1]), tracing_mode='fake') is not None\n"
            "print(torch.cuda.is_initialized())\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            # With and without CUDA devices visible.
            for hide_cuda in ([], ["hide_cuda"]):
                result = subprocess.run(
                    [sys.executable, "-c", script, str(path), *hide_cuda],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                self.assertEqual(0, result.returncode, result.stderr[-2000:])
                self.assertEqual("False", result.stdout.strip().splitlines()[-1])

    def test_loader_registers_inductor_prims_for_fma(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_PRIMS_FMA,
            )

            gm = load_graph_module(graph)

            self.assertIsNotNone(gm)
            self.assertTrue(hasattr(gm, "graph"))

    def test_loader_recreates_printed_input_strides(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_STRIDED_INPUT,
            )

            gm = load_graph_module(graph)

            self.assertIsNotNone(gm)
            placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")
            self.assertEqual(tuple(placeholder.meta["val"].stride()), (1, 2))

    def test_loader_traces_zero_input_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_NO_INPUTS,
            )

            gm = load_graph_module(graph)

            self.assertIsNotNone(gm)
            self.assertFalse(any(n.op == "placeholder" for n in gm.graph.nodes))

    def test_loader_synthesizes_symint_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_SYM_INPUT,
            )

            gm = load_graph_module(graph)

            self.assertIsNotNone(gm)
            self.assertTrue(hasattr(gm, "graph"))

    @parametrize("tracing_mode", ["real", "fake"])
    def test_capture_preserves_specialized_symint_inputs(self, tracing_mode):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = _write(root / "input.py", FULL_GRAPH_WITH_SYM_INPUT)
            gm = load_graph_module(graph, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "out"), graph_dir=str(root / "graphs"))

            state.process_graph(gm)

            metadata = load_full_graph_sidecar(root / "graphs" / "full_graph_000.py")
            self.assertEqual(metadata["inputs"][0]["kind"], "scalar")
            self.assertEqual(metadata["inputs"][0]["value"], 32)
            self.assertFalse(metadata["captured_dynamic"])
            self.assertEqual(metadata["roundtrip"], "ok")

    def test_graph_loader_ignores_module_level_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "executed"
            source = f'''open({str(marker)!r}, "w").write("bad")
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]cpu"):
        return (torch.ops.aten.relu.default(x),)
'''

            graph_cls = load_graph_class_from_source(source, "test_graph.py")

            self.assertFalse(marker.exists())
            self.assertEqual(graph_cls.__name__, "GraphModule")

    def test_graph_loader_rejects_unsafe_method_calls(self):
        source = '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]cpu"):
        open("executed", "w").write("bad")
        return (x,)
'''

        with self.assertRaisesRegex(ValueError, "unsafe|unsupported call"):
            load_graph_class_from_source(source, "test_graph.py")

    def test_native_input_writer_const_decodes_none(self):
        from torch._dynamo.debug_utils import InputWriter

        writer = InputWriter(None)
        writer.const("optional")
        source = "def load_args(reader):\n" + "\n".join("    " + line for line in writer.lines())
        specs = _parse_input_shapes_from_reader(source)
        self.assertEqual(specs[0]["name"], "optional")
        self.assertIsNone(specs[0]["value"])

    @parametrize("tracing_mode,drop_input", [("real", False), ("fake", False), ("symbolic", False), ("symbolic", True)])
    def test_multiple_alias_groups_survive_capture(self, tracing_mode, drop_input):
        from full_graph_harness import load_full_graph

        source = '''
class Repro(torch.nn.Module):
    def forward(self, x0, x1, y0, y1):
        return (torch.ops.aten.add.Tensor(x0, x1), torch.ops.aten.add.Tensor(y0, y1))
def load_args(reader):
    buf1 = reader.storage("buf1", torch.float32, 12)
    buf0 = reader.storage("buf0", torch.float32, 12)
    reader.tensor(buf1, (3,), (1,))  # x0
    reader.tensor(buf1, (3,), (1,))  # x1
    reader.tensor(buf0, (3,), (1,))  # y0
    reader.tensor(buf0, (3,), (1,))  # y1
'''
        annotations = '''
class GraphModule(torch.nn.Module):
    def forward(self, x0: "f32[3][1]cpu", x1: "f32[3][1]cpu", y0: "f32[3][1]cpu", y1: "f32[3][1]cpu"):
        return (torch.ops.aten.add.Tensor(x0, x1), torch.ops.aten.add.Tensor(y0, y1))
'''
        if drop_input:
            annotations = annotations.replace(', y1: "f32[3][1]cpu"', "").replace(
                "torch.ops.aten.add.Tensor(y0, y1)", "y0")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = _write(root / "runnable.txt", source)
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"))
            saved = state.capture_full_graph(gm, validate_partitions=False)
            replay, inputs, definition = load_full_graph(saved, default_device="cpu")
            storage = [value.untyped_storage().data_ptr() for value in inputs]
            self.assertEqual(storage[0], storage[1])
            if not drop_input:
                self.assertEqual(storage[2], storage[3])
            self.assertNotEqual(storage[0], storage[2])

    def test_saved_graph_recapture_preserves_unbacked_symbol_range(self):
        source = '''
class GraphModule(torch.nn.Module):
    def forward(self, n: "Sym(u0)", x: "f32[2][1]cpu"):
        return (torch.ops.aten.mul.Scalar(x, n),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            path.with_suffix(".meta.json").write_text(json.dumps({
                "schema_version": 1,
                "inputs": [
                    {"kind": "symint", "name": "n", "expr": "u0", "value": 8},
                    {"kind": "tensor", "name": "x", "shape": [2], "stride": [1],
                     "dtype": "float32", "device": "cpu"},
                ],
                "tensor_attrs": {},
                "symbols": {"u0": {"unbacked": True, "observed_value": 8,
                                   "optimization_hint": 16, "range": [0, 64]}},
                "guards": [],
            }))
            gm = load_graph_module(path, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            value = next(node for node in gm.graph.nodes if node.op == "placeholder").meta["val"]
            self.assertIsInstance(value, torch.SymInt)
            self.assertTrue(str(value.node.expr).startswith("u"))
            bounds = value.node.shape_env.var_to_range[value.node.expr]
            self.assertEqual(int(bounds.lower), 0)
            self.assertEqual(int(bounds.upper), 64)

    @parametrize("kind", ["symint", "symfloat"])
    @parametrize("unbacked", [False, True])
    def test_recapture_unobserved_symbol_family(self, kind, unbacked):
        from full_graph_harness import UnboundGraphSymbolsError, load_full_graph_definition

        source = '''class Repro(torch.nn.Module):
    def forward(self, n: "Sym(u0)", x: "f32[2][1]cpu"):
        return (torch.ops.aten.mul.Tensor(x, n),)
'''
        symbols = {"u0": {"kind": kind, "unbacked": unbacked, "range": [0, 64]}}
        if kind == "symfloat":
            symbols["u0"]["dtype"] = "float64"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            scalar = {"kind": kind, "name": "n", "expr": "u0", "value": 8}
            if kind == "symfloat":
                scalar["dtype"] = "float64"
            path.with_suffix(".meta.json").write_text(json.dumps({
                "inputs": [scalar, {"kind": "tensor", "name": "x", "shape": [2], "stride": [1],
                                    "dtype": "float32", "device": "cpu"}],
                "symbols": symbols,
            }))
            for generation in range(2):
                gm = load_graph_module(path)
                self.assertIsNotNone(gm)
                partitions = _CaptureState(str(root / f"partitions{generation}"), validate=False)
                partitions.process_graph(gm)
                self.assertEqual(len(partitions.captured), 1)
                for definition in partitions.captured[0]["symbols"].values():
                    self.assertNotIn("observed_value", definition)
                    self.assertNotIn("hint", definition)
                state = _CaptureState(str(root / f"capture{generation}"),
                                      graph_dir=str(root / f"graphs{generation}"), validate=False)
                path = Path(state.capture_full_graph(gm, validate_partitions=False))
                sidecar = load_full_graph_sidecar(path)
                self.assertEqual(sidecar["symbols"]["u0"], symbols["u0"])
                self.assertTrue(sidecar["roundtrip"].startswith("requires_bindings:"))
                with self.assertRaises(UnboundGraphSymbolsError):
                    load_full_graph_definition(path)
                self.assertIsNotNone(load_full_graph_definition(path, symbol_bindings={"u0": 8}))

    @parametrize("unbacked", [False, True])
    def test_partial_symbol_override_survives_unbound_recapture(self, unbacked):
        from full_graph_harness import load_full_graph, load_full_graph_definition

        source = '''class Repro(torch.nn.Module):
    def forward(self, n: "Sym(u0)", x: "f32[s0][1]cpu"):
        return (torch.ops.aten.mul.Tensor(x, n),)
'''
        symbols = {"s0": {"unbacked": unbacked, "range": [2, 64],
                          "observed_value" if unbacked else "hint": 4},
                   "u0": {"unbacked": True, "range": [0, 64]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            path.with_suffix(".meta.json").write_text(json.dumps({
                "inputs": [{"kind": "symint", "name": "n", "expr": "u0", "value": 2},
                           {"kind": "tensor", "name": "x", "shape": [4], "stride": [1],
                            "dtype": "float32", "device": "cpu", "symbolic": {"shape_exprs": ["s0"]}}],
                "symbols": symbols,
            }))
            for generation in range(2):
                gm = load_graph_module(path, tracing_mode="symbolic", symbol_hints={"s0": 8} if generation == 0 else None)
                self.assertIsNotNone(gm)
                state = _CaptureState(str(root / f"capture{generation}"),
                                      graph_dir=str(root / f"graphs{generation}"), validate=False)
                path = Path(state.capture_full_graph(gm, validate_partitions=False))
                sidecar = load_full_graph_sidecar(path)
                self.assertEqual(sidecar["symbols"]["s0"]["observed_value" if unbacked else "hint"], 8)
                self.assertNotIn("hint", sidecar["symbols"]["u0"])
                self.assertNotIn("observed_value", sidecar["symbols"]["u0"])
                definition = load_full_graph_definition(path, symbol_bindings={"u0": 3})
                instance, inputs, definition = load_full_graph(definition, default_device="cpu")
                self.assertEqual(inputs[1].shape, (8,))
                self.assertEqual(instance(*inputs)[0], inputs[1] * 3)

    @parametrize("schema_version", [1, 2])
    def test_recapture_unobserved_tensor_family(self, schema_version):
        from full_graph_harness import load_full_graph_definition
        from input_codec import compact_from_spec

        source = '''class Repro(torch.nn.Module):
    def forward(self, x: "f32[u0][1]cpu"):
        return (torch.ops.aten.clone.default(x),)
'''
        symbols = {"u0": {"unbacked": True, "range": [0, 64]}}
        spec = {"kind": "tensor", "name": "x", "shape": [8], "stride": [1],
                "dtype": "float32", "device": "cpu", "symbolic": {"shape_exprs": ["u0"]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            path.with_suffix(".meta.json").write_text(json.dumps({
                "schema_version": schema_version,
                "inputs": [compact_from_spec(spec, include_name=True) if schema_version == 2 else spec],
                "symbols": symbols,
            }))
            for generation in range(2):
                gm = load_graph_module(path)
                self.assertIsNotNone(gm)
                state = _CaptureState(str(root / f"capture{generation}"),
                                      graph_dir=str(root / f"graphs{generation}"), validate=False)
                path = Path(state.capture_full_graph(gm, validate_partitions=False))
                self.assertEqual(load_full_graph_sidecar(path)["symbols"]["u0"], symbols["u0"])
                self.assertEqual(load_full_graph_definition(path, symbol_bindings={"u0": 8}).input_specs[0]["shape"], [8])

    def test_child_graph_classes_survive_structured_input_recapture(self):
        from full_graph_harness import load_full_graph

        source = '''class Child(torch.nn.Module):
    def forward(self, x):
        return torch.ops.aten.add.Tensor(x, 1)
class Repro(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.child = Child()
    def forward(self, x, options):
        return (torch.ops.aten.add.Tensor(self.child(x), options[0]),)
def load_args(reader):
    buf = reader.storage("buf", torch.float32, 12)
    reader.tensor(buf, (3,), (1,))  # x
    reader.const((2,))  # options
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            for generation in range(2):
                gm = load_graph_module(path)
                self.assertIsNotNone(gm)
                state = _CaptureState(str(root / f"capture{generation}"),
                                      graph_dir=str(root / f"graphs{generation}"), validate=False)
                path = Path(state.capture_full_graph(gm, validate_partitions=False))
                instance, inputs, definition = load_full_graph(path, default_device="cpu")
                self.assertEqual(instance(*inputs)[0], inputs[0] + 3)
                if generation == 0:
                    self.assertIn("class Child", path.read_text())

    @parametrize("use_runnables", [False, True])
    def test_ingestion_cli_uses_paired_symbolic_inputs(self, use_runnables):
        from unittest.mock import patch
        import ingest_tlparse

        source = '''
class Repro(torch.nn.Module):
    def forward(self, x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    buf0 = reader.storage("buf0", torch.float32, 12)
    reader.tensor(buf0, (3,), (1,))  # x
'''
        annotations = '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[s24][1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root / "fx_graph_runnable_10.txt", source)
            _write(root / "inductor_post_grad_graph_11.txt", annotations)
            args = ["ingest_tlparse", "--tlparse-dir", str(root), "--output-dir", str(root / "output")]
            if use_runnables:
                args.append("--use-runnables")
            with patch.object(sys, "argv", args), patch.object(ingest_tlparse, "process_graph_with_hook", return_value=1) as process:
                ingest_tlparse.main()
            process.assert_called_once()
            captured = process.call_args.args[0]
            self.assertTrue(captured.meta["better_benchmark_captured_dynamic"])
            self.assertEqual(captured.meta["better_benchmark_input_specs"][0]["shape"], (3,))

    @parametrize("size", [0, 1, 3])
    def test_canonical_partition_keeps_observed_symbolic_point(self, size):
        from input_codec import _symbol_point_value, evaluate_symbolic_entry, spec_from_compact

        source = f'''class Repro(torch.nn.Module):
    def forward(self, x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    buf = reader.storage("buf", torch.float32, {4 * size})
    reader.tensor(buf, ({size},), (1,))  # x
'''
        annotations = '''class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[s24][1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "runnable.txt", source)
            paired = _write(root / "post_grad.txt", annotations)
            gm = load_graph_module(path, annotation_path=paired, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), validate=False)
            state.process_graph(gm)
            self.assertEqual(len(state.captured), 1)
            entry = state.captured[0]
            self.assertEqual(_symbol_point_value(next(iter(entry["symbols"].values()))), size)
            bindings = {name: _symbol_point_value(definition) for name, definition in entry["symbols"].items()}
            concrete = evaluate_symbolic_entry(entry["inputs"][0], bindings)
            self.assertEqual(spec_from_compact(concrete)["shape"], [size])

    def test_canonical_capture_keeps_distinct_zero_one_points(self):
        annotations = '''class Repro(torch.nn.Module):
    def forward(self, x: "f32[s0][1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paired = _write(root / "annotations.py", annotations)
            state = _CaptureState(str(root / "capture"), validate=False)
            for size in [0, 1, 2]:
                source = f'''class Repro(torch.nn.Module):
    def forward(self, x):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    buf = reader.storage("buf", torch.float32, {4 * size})
    reader.tensor(buf, ({size},), (1,))  # x
'''
                path = _write(root / "runnable.py", source)
                gm = load_graph_module(path, annotation_path=paired, tracing_mode="symbolic")
                self.assertIsNotNone(gm)
                state.process_graph(gm)
            self.assertEqual(len(state.captured), 3)
            self.assertEqual(len({entry["shape_hash"] for entry in state.captured}), 3)

    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    @parametrize("input_kind", ["scalar", "generator"])
    def test_paired_optional_inputs_preserve_symbolic_capture(self, tracing_mode, input_kind):
        from full_graph_harness import load_full_graph_definition

        reader_call = "reader.const(None)" if input_kind == "scalar" else 'reader.generator("cpu", 0)'
        source = f'''
class Repro(torch.nn.Module):
    def forward(self, x, optional):
        return (torch.ops.aten.add.Tensor(x, 1),)
def load_args(reader):
    buf0 = reader.storage("buf0", torch.float32, 12)
    reader.tensor(buf0, (3,), (1,))  # x
    {reader_call}  # optional
'''
        annotations = '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[s24][1]cpu", optional):
        return (torch.ops.aten.add.Tensor(x, 1),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runnable = _write(root / "runnable.txt", source)
            annotation = _write(root / "annotations.txt", annotations)
            gm = load_graph_module(runnable, annotation_path=annotation, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            self.assertEqual(gm.meta["better_benchmark_captured_dynamic"], tracing_mode == "symbolic")
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"))
            saved = state.capture_full_graph(gm, validate_partitions=False)
            definition = load_full_graph_definition(saved)
            self.assertEqual(definition.input_specs[1]["kind"], input_kind)
            if input_kind == "scalar":
                self.assertIsNone(definition.input_specs[1]["value"])

    @parametrize("strip_source_locations", [False, True])
    def test_retained_source_obeys_source_location_stripping(self, strip_source_locations):
        from torch.fx.experimental.proxy_tensor import make_fx

        def model(x):
            return (x + 1,)

        gm = make_fx(model)(torch.ones(2))
        gm.meta["better_benchmark_source_code"] = (
            "# File: model_source.py:7, source_marker\n"
            + gm.print_readable(print_output=False, include_stride=True, include_device=True)
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"),
                                  strip_source_locations=strip_source_locations)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            source = Path(saved).read_text()
            self.assertEqual("model_source.py" in source, not strip_source_locations)
            self.assertEqual("source_marker" in source, not strip_source_locations)
            self.assertEqual(load_full_graph_sidecar(saved)["source_locations_stripped"],
                             strip_source_locations)

    @parametrize("multiplier", [1, 2])
    def test_identity_symbol_names_participate_in_input_relationships(self, multiplier):
        from full_graph_harness import _reconcile_source_symbols
        from input_codec import binding_violation

        graph = torch.fx.Graph()
        graph.output(())
        gm = torch.fx.GraphModule({}, graph)
        payload = {"inputs": [{"symbolic": {"shape_exprs": ["s0"]}},
                              {"symbolic": {"shape_exprs": [f"{multiplier}*s0"]}}],
                   "symbols": {"s0": {"hint": 3, "range": [2, None]}}, "guards": []}
        source = [{"shape": [3], "symbolic_dims": [{"dim": 0, "symbol": "s0"}]},
                  {"shape": [3 * multiplier], "symbolic_dims": [{"dim": 0, "symbol": "s1"}]}]
        result = _reconcile_source_symbols(payload, source, gm)
        self.assertEqual(set(result["symbols"]), {"s0", "s1"})
        self.assertIsNone(binding_violation(result["symbols"], {"s0": 4, "s1": 4 * multiplier}, result["guards"]))
        self.assertIsNotNone(binding_violation(result["symbols"], {"s0": 4, "s1": 4 * multiplier - 1}, result["guards"]))

    @parametrize("source_names,repeated", [(("s14", "s24"), False), (("s24", "s14"), False), (("s14", "s24"), True)])
    def test_generated_symbol_names_can_overlap_source_names(self, source_names, repeated):
        from full_graph_harness import _reconcile_source_symbols
        from input_codec import binding_violation

        first, second = source_names
        graph = torch.fx.Graph()
        graph.output(())
        gm = torch.fx.GraphModule({}, graph)
        payload = {"inputs": [{"symbolic": {"shape_exprs": ["s94"]}},
                              {"symbolic": {"shape_exprs": [first]}}],
                   "symbols": {"s94": {"hint": 3, "range": [2, None]},
                               first: {"hint": 5, "range": [2, None]}}, "guards": []}
        source = [{"shape": [3], "symbolic_dims": [{"dim": 0, "symbol": first}]},
                  {"shape": [5], "symbolic_dims": [{"dim": 0, "symbol": second}]}]
        expected = [[first], [second]]
        if repeated:
            payload["inputs"].insert(1, dict(payload["inputs"][0]))
            source.insert(1, dict(source[0]))
            expected.insert(1, [first])
        result = _reconcile_source_symbols(payload, source, gm)
        self.assertEqual(set(result["symbols"]), set(source_names))
        self.assertEqual([spec["symbolic"]["shape_exprs"] for spec in result["inputs"]], expected)
        self.assertIsNone(binding_violation(result["symbols"], {first: 3, second: 5}, result["guards"]))

    @parametrize("reversed_inputs", [False, True])
    @parametrize("multiplier", [1, 2])
    def test_retraced_input_relationship_preserves_source_symbols(self, reversed_inputs, multiplier):
        from full_graph_harness import load_full_graph_definition

        body = '''        expanded = torch.ops.aten.cat.default([x, x], 0)
        return (torch.ops.aten.add.Tensor(expanded, y),)
''' if multiplier == 2 else '        return (torch.ops.aten.add.Tensor(x, y),)\n'
        source = '''class Repro(torch.nn.Module):
    def forward(self, x, y):
''' + body + f'''def load_args(reader):
    x_buf = reader.storage("x_buf", torch.float32, 12)
    y_buf = reader.storage("y_buf", torch.float32, {12 * multiplier})
    reader.tensor(x_buf, (3,), (1,))  # x
    reader.tensor(y_buf, ({3 * multiplier},), (1,))  # y
'''
        parameters = 'x: "f32[s24][1]cpu", y: "f32[s25][1]cpu"'
        if reversed_inputs:
            parameters = 'y: "f32[s25][1]cpu", x: "f32[s24][1]cpu"'
        annotations = f'''class GraphModule(torch.nn.Module):
    def forward(self, {parameters}):
''' + body
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "runnable.txt", source)
            paired = _write(root / "post_grad.txt", annotations)
            gm = load_graph_module(path, annotation_path=paired, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            for _ in range(2):
                saved = state.capture_full_graph(gm, validate_partitions=False)
                sidecar = load_full_graph_sidecar(saved)
                self.assertEqual(set(sidecar["symbols"]), {"s24", "s25"})
                self.assertEqual([spec["symbolic"]["shape_exprs"] for spec in sidecar["inputs"]],
                                 [["s25"], ["s24"]] if reversed_inputs else [["s24"], ["s25"]])
                load_full_graph_definition(saved, symbol_bindings={"s24": 4, "s25": 4 * multiplier})
                with self.assertRaises(ValueError):
                    load_full_graph_definition(saved, symbol_bindings={"s24": 4, "s25": 4 * multiplier - 1})
                gm = load_graph_module(Path(saved))
                self.assertIsNotNone(gm)

    @parametrize("tracing_mode", [None, "symbolic"])
    @parametrize("aliased", [False, True])
    def test_symbolic_recapture_does_not_allocate_real_inputs(self, tracing_mode, aliased):
        from math import prod
        from torch._guards import detect_fake_mode
        from torch.utils._python_dispatch import TorchDispatchMode

        class RejectLargeRealAllocations(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if detect_fake_mode() is None and func._schema.name in {"aten::randn", "aten::zeros", "aten::empty"}:
                    if args and isinstance(args[0], (tuple, list)) and prod(args[0]) > 128:
                        raise AssertionError(f"unexpected real input allocation: {func}")
                return func(*args, **(kwargs or {}))

        with self.assertRaisesRegex(AssertionError, "unexpected real input allocation"):
            with RejectLargeRealAllocations():
                torch.empty((256,))

        extra = ', y: "f32[s0][1]cpu"' if aliased else ""
        source = f'''class Repro(torch.nn.Module):
    def forward(self, x: "f32[s0][1]cpu"{extra}):
        return (torch.ops.aten.add.Tensor(x, 1),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "graph.py", source)
            spec = {"kind": "tensor", "name": "x", "shape": [1_000_000_000], "stride": [1],
                    "dtype": "float32", "device": "cpu", "storage_nbytes": 4_000_000_000,
                    "symbolic": {"shape_exprs": ["s0"]}}
            if aliased:
                spec["alias_group"] = 0
            specs = [spec, dict(spec, name="y")] if aliased else [spec]
            path.with_suffix(".meta.json").write_text(json.dumps({"inputs": specs,
                "symbols": {"s0": {"hint": 1_000_000_000, "range": [2, None]}}}))
            with RejectLargeRealAllocations():
                gm = load_graph_module(path, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            values = [node.meta["val"] for node in gm.graph.find_nodes(op="placeholder")]
            self.assertTrue(all(isinstance(value, torch._subclasses.fake_tensor.FakeTensor) for value in values))
            if aliased:
                self.assertEqual(values[0].untyped_storage()._cdata, values[1].untyped_storage()._cdata)

    @parametrize("kind", ["symint", "symfloat"])
    def test_replaced_symbol_guards_keep_replay_constraints(self, kind):
        from unittest import mock
        import sympy
        from full_graph_harness import _reconcile_source_symbols
        from input_codec import binding_violation

        graph = torch.fx.Graph()
        graph.output(())
        gm = torch.fx.GraphModule({}, graph)
        shape_env = mock.Mock()
        assumptions = {"positive": True, "integer": True} if kind == "symint" else {"real": True}
        shape_env.replacements = {sympy.Symbol("s1", **assumptions): 2 * sympy.Symbol("s0", **assumptions)}
        invalid = 2 if kind == "symint" else -2
        payload = {"inputs": [], "symbols": {"s0": {"kind": kind, "hint": 3},
                                               "s1": {"kind": kind, "hint": 6}},
                   "guards": [f"Ne(s1, {2 * invalid})", "Eq(s1, 2*s0)"]}
        with mock.patch("full_graph_harness._shape_env_from_gm", return_value=shape_env):
            result = _reconcile_source_symbols(payload, [], gm)
        self.assertNotIn("s1", result["symbols"])
        self.assertNotIn("True", result["guards"])
        self.assertIsNotNone(binding_violation(result["symbols"], {"s0": invalid}, result["guards"]))
        self.assertIsNone(binding_violation(result["symbols"], {"s0": 3}, result["guards"]))

    def test_retained_source_keeps_decomposed_custom_operator_dependency(self):
        namespace = "better_benchmark_source_composite_dependency"
        with torch.library._scoped_library(namespace, "FRAGMENT") as library:
            library.define("scale(Tensor x) -> Tensor")
            library.impl("scale", lambda x: x * 2, "CompositeImplicitAutograd")
            library.define("unused(Tensor x) -> Tensor")
            library.impl("unused", lambda x: x + 1, "CompositeImplicitAutograd")
            body = f"        return (torch.ops.{namespace}.scale.default(x),)\n"
            source = "class Repro(torch.nn.Module):\n    def forward(self, x):\n" + body + '''def load_args(reader):
    buf = reader.storage("buf", torch.float32, 12)
    reader.tensor(buf, (3,), (1,))  # x
'''
            annotations = 'class GraphModule(torch.nn.Module):\n    def forward(self, x: "f32[s0][1]cpu"):\n' + body
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = _write(root / "runnable.txt", source)
                paired = _write(root / "post_grad.txt", annotations)
                gm = load_graph_module(path, annotation_path=paired, tracing_mode="symbolic")
                self.assertIsNotNone(gm)
                self.assertFalse(any(namespace in str(node.target) for node in gm.graph.nodes
                                     if node.op == "call_function"))
                state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
                saved = state.capture_full_graph(gm, validate_partitions=False)
                self.assertIn(f"torch.ops.{namespace}.scale.default", Path(saved).read_text())
                dependencies = load_full_graph_sidecar(saved)["replay_dependencies"]["custom_ops"]
                self.assertEqual([entry["op"] for entry in dependencies], [f"{namespace}::scale.default"])

    @parametrize(
        "tracing_mode,expression,unbacked,scale,float_dtype",
        [(mode, expression, unbacked, scale, dtype)
         for mode in ("real", "fake", "symbolic")
         for dtype in (("float32", "float64") if mode == "symbolic" else ("float64",))
         for expression in ("scale0", "2*scale0")
         for unbacked in (False, True)
         for scale in (-1.5, 0.0, 1.0, 1.5)]
        + [(None, "2*scale0", True, -1.5, "float64")],
    )
    def test_saved_symfloat_recapture(self, tracing_mode, expression, unbacked, scale, float_dtype):
        from full_graph_harness import (instantiate_full_graph, load_full_graph_definition,
                                        make_inputs_from_full_graph_specs)

        source = f'''class Repro(torch.nn.Module):
    def forward(self, x: "f32[3][1]cpu", scale: "Sym({expression})"):
        return (torch.ops.aten.mul.Tensor(x, scale),)
'''
        observed = scale if expression == "scale0" else scale / 2
        point_key = "observed_value" if unbacked else "hint"
        symbols = {"scale0": {"kind": "symfloat", "dtype": float_dtype, "unbacked": unbacked,
                              point_key: observed, "range": [-3.0, 3.0]}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            specs = [{"kind": "tensor", "name": "x", "shape": [3], "stride": [1],
                      "dtype": "float32", "device": "cpu"},
                     {"kind": "symfloat", "name": "scale", "expr": expression, "value": scale, "dtype": float_dtype}]
            path.with_suffix(".meta.json").write_text(json.dumps({"inputs": specs, "symbols": symbols,
                                                                 "guards": ["Ne(scale0, 3)"]}))
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            gm = load_graph_module(path, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            for _ in range(2):
                if tracing_mode in {None, "symbolic"}:
                    placeholder = list(gm.graph.find_nodes(op="placeholder"))[1]
                    self.assertIsInstance(placeholder.meta["val"], torch.SymFloat)
                    self.assertTrue(placeholder.meta["val"].node.expr.free_symbols)
                saved = state.capture_full_graph(gm, validate_partitions=False)
                sidecar = load_full_graph_sidecar(saved)
                self.assertEqual(sidecar["inputs"][1]["value"], scale)
                if tracing_mode in {None, "symbolic"}:
                    self.assertEqual(sidecar["inputs"][1]["dtype"], float_dtype)
                    self.assertEqual(sidecar["symbols"]["scale0"], symbols["scale0"])
                    binding = -2.0 if scale < 0 else 2.0
                    definition = load_full_graph_definition(saved, symbol_bindings={"scale0": binding})
                    inputs = make_inputs_from_full_graph_specs(definition.input_specs, default_device="cpu")
                    instance = instantiate_full_graph(definition, default_device="cpu")
                    expected = binding if expression == "scale0" else 2 * binding
                    self.assertEqual(instance(*inputs)[0], inputs[0] * expected)
                    with self.assertRaises(ValueError):
                        load_full_graph_definition(saved, symbol_bindings={"scale0": 3})
                gm = load_graph_module(Path(saved), tracing_mode=tracing_mode)
                self.assertIsNotNone(gm)

    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    @parametrize("annotation", ["", ': "Sym(256)"'])
    def test_paired_concrete_integer_inputs(self, tracing_mode, annotation):
        source = """class Repro(torch.nn.Module):
    def forward(self, x, n):
        return (torch.ops.aten.add.Tensor(x, n),)
def load_args(reader):
    reader.symint(256)  # n
    buf = reader.storage("buf", torch.float32, 12)
    reader.tensor(buf, (3,), (1,))  # x
"""
        annotations = f'''class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[3][1]cpu", n{annotation}):
        return (torch.ops.aten.add.Tensor(x, n),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "runnable.txt", source)
            paired = _write(root / "post_grad.txt", annotations)
            gm = load_graph_module(path, annotation_path=paired, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            self.assertEqual(gm(torch.zeros(3), 256)[0], torch.full((3,), 256.))
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            self.assertIsNotNone(load_graph_module(Path(saved), tracing_mode=tracing_mode))

    @parametrize("tracing_mode", [None, "real", "fake", "symbolic"])
    @parametrize("dynamic", [False, True])
    def test_mixed_dtype_alias_recapture(self, tracing_mode, dynamic):
        from full_graph_harness import load_full_graph

        x_dim, y_dim = ("s0", "4*s0") if dynamic else ("4", "16")
        source = f'''class Repro(torch.nn.Module):
    def forward(self, x: "f32[{x_dim}][1]cpu", y: "u8[{y_dim}][1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1), y)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            common = {"kind": "tensor", "device": "cpu", "alias_group": 0, "storage_nbytes": 16}
            specs = [dict(common, name="x", shape=[4], stride=[1], dtype="float32"),
                     dict(common, name="y", shape=[16], stride=[1], dtype="uint8")]
            metadata = {"inputs": specs}
            if dynamic:
                metadata["symbols"] = {"s0": {"hint": 4, "range": [2, None], "unbacked": False}}
                specs[0]["symbolic"] = {"shape_exprs": ["s0"]}
                specs[1]["symbolic"] = {"shape_exprs": ["4*s0"]}
            path.with_suffix(".meta.json").write_text(json.dumps(metadata))
            gm = load_graph_module(path, tracing_mode=tracing_mode)
            self.assertIsNotNone(gm)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            _, inputs, _ = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[0].untyped_storage()._cdata, inputs[1].untyped_storage()._cdata)
            self.assertIsNotNone(load_graph_module(Path(saved), tracing_mode=tracing_mode))

    @parametrize("tracing_mode", [None, "symbolic"])
    @parametrize("mixed_dtype", [False, True])
    def test_symbolic_alias_capacity_survives_recapture(self, tracing_mode, mixed_dtype):
        from full_graph_harness import (
            instantiate_full_graph,
            load_full_graph_definition,
            make_inputs_from_full_graph_specs,
        )

        y_dtype, y_shape = ("uint8", "4*s0") if mixed_dtype else ("float32", "s0")
        y_annotation = "u8" if mixed_dtype else "f32"
        source = f'''class Repro(torch.nn.Module):
    def forward(self, x: "f32[s0][1]cpu", y: "{y_annotation}[{y_shape}][1]cpu"):
        return (torch.ops.aten.add.Tensor(x, 1), y)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            common = {"kind": "tensor", "device": "cpu", "alias_group": 0,
                      "storage_nbytes": 16, "storage_nbytes_expr": "4*s0", "stride": [1]}
            path.with_suffix(".meta.json").write_text(json.dumps({
                "inputs": [dict(common, name="x", shape=[4], dtype="float32",
                                symbolic={"shape_exprs": ["s0"]}),
                           dict(common, name="y", shape=[16 if mixed_dtype else 4], dtype=y_dtype,
                                symbolic={"shape_exprs": [y_shape]})],
                "symbols": {"s0": {"hint": 4, "range": [2, None], "unbacked": False}},
            }))
            for generation in range(2):
                gm = load_graph_module(path, tracing_mode=tracing_mode)
                self.assertIsNotNone(gm)
                state = _CaptureState(str(root / f"capture{generation}"),
                                      graph_dir=str(root / f"graphs{generation}"), validate=False)
                path = Path(state.capture_full_graph(gm, validate_partitions=False))
                for binding in [4, 8]:
                    definition = load_full_graph_definition(path, symbol_bindings={"s0": binding})
                    instance = instantiate_full_graph(definition, default_device="cpu")
                    inputs = make_inputs_from_full_graph_specs(definition.input_specs, default_device="cpu")
                    self.assertEqual(inputs[0].untyped_storage()._cdata, inputs[1].untyped_storage()._cdata)
                    self.assertEqual(inputs[0].untyped_storage().nbytes(), 4 * binding)
                    self.assertEqual(instance(*inputs)[0], inputs[0] + 1)

    @parametrize("printer", ["runnable", "readable"])
    def test_native_runnable_child_graph_classes(self, printer):
        from torch._dynamo.debug_utils import NNModuleToString

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.output(x)
        identity = torch.fx.GraphModule({}, graph)
        outer = torch.fx.Graph()
        x = outer.placeholder("x")
        out = outer.call_module("child", (x,))
        outer.output(out)
        gm = torch.fx.GraphModule({"child": identity}, outer)
        source = (NNModuleToString.convert(gm) if printer == "runnable"
                  else gm.print_readable(print_output=False))
        graph_cls = load_graph_class_from_source(source, "native_subgraphs.py")
        x = torch.randn(3)
        self.assertEqual(graph_cls()(x), x)
        unsafe = source.replace("return x", "return open('unexpected.txt')")
        with self.assertRaisesRegex(ValueError, "open"):
            load_graph_class_from_source(unsafe, "unsafe_child.py")

    def test_native_runnable_type_annotations_are_not_executed(self):
        from torch._dynamo.debug_utils import NNModuleToString

        class TypedModule(torch.nn.Module):
            def forward(self, x: torch.Tensor, n: int) -> torch.Tensor:
                return x + n

        graph = torch.fx.symbolic_trace(TypedModule())
        source = NNModuleToString.convert(graph)
        instance = load_graph_class_from_source(source, "typed_native.py")()
        self.assertEqual(instance(torch.ones(3), 2), torch.full((3,), 3.))
        unsafe = '''class Repro(torch.nn.Module):
    def forward(self, x: open("unexpected.txt")):
        return x
'''
        with self.assertRaisesRegex(ValueError, "unsupported type annotation"):
            load_graph_class_from_source(unsafe, "unsafe_annotation.py")

    @parametrize("expression", ["s24", "2*s24 + 1"])
    def test_paired_specialized_dimension_keeps_its_constraint(self, expression):
        from full_graph_harness import load_full_graph, load_full_graph_definition

        observed = 3 if expression == "s24" else 1
        source = f'''s24 = {observed}
class Repro(torch.nn.Module):
    def forward(self, x):
        return (torch.ops.aten.view.default(x, [3]),)
def load_args(reader):
    buf = reader.storage("buf", torch.float32, 12)
    reader.tensor(buf, (3,), (1,))  # x
'''
        annotations = f'''class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[{expression}][1]cpu"):
        return (torch.ops.aten.view.default(x, [3]),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = _write(root / "runnable.py", source)
            paired = _write(root / "annotations.py", annotations)
            for generation in range(2):
                gm = load_graph_module(graph, annotation_path=paired if generation == 0 else None, tracing_mode="symbolic")
                self.assertIsNotNone(gm)
                state = _CaptureState(str(root / f"capture{generation}"), graph_dir=str(root / f"graphs{generation}"), validate=False)
                graph = Path(state.capture_full_graph(gm, validate_partitions=False))
                definition = load_full_graph_definition(graph, symbol_bindings={"s24": observed})
                instance, inputs, definition = load_full_graph(definition, default_device="cpu")
                self.assertEqual(inputs[0].shape, (3,))
                self.assertEqual(instance(*inputs)[0], inputs[0])
                with self.assertRaisesRegex(ValueError, "violates guard"):
                    load_full_graph_definition(graph, symbol_bindings={"s24": observed + 1})

    @parametrize("kind", ["symint", "symfloat"])
    def test_unbacked_recapture_point_override_takes_precedence(self, kind):
        from full_graph_harness import _harvest_shape_env
        from saved_graph_replay import _build_symbolic_inputs

        observed, override = (1, 3) if kind == "symint" else (1.5, 2.5)
        definition = {"kind": kind, "unbacked": True, "observed_value": observed, "range": [0, 4]}
        mode, inputs = _build_symbolic_inputs(
            [{"kind": kind, "expr": "point0"}], torch.device("cpu"),
            symbol_hints={"point0": override}, symbol_definitions={"point0": definition})
        symbols = _harvest_shape_env(mode.shape_env)["symbols"]
        self.assertEqual(symbols[str(inputs[0].node.expr)]["observed_value"], override)

    @parametrize("unbacked", [False, True])
    def test_integer_symbol_reconstruction_keeps_recorded_bounds(self, unbacked):
        from saved_graph_replay import _build_symbolic_inputs

        point_key = "observed_value" if unbacked else "hint"
        mode, inputs = _build_symbolic_inputs(
            [{"kind": "symint", "expr": "n"}], torch.device("cpu"),
            symbol_definitions={"n": {"unbacked": unbacked, point_key: 8, "range": [3, 64]}})
        bounds = mode.shape_env.var_to_range[inputs[0].node.expr]
        self.assertEqual(int(bounds.lower), 3)
        self.assertEqual(int(bounds.upper), 64)

    @parametrize("observed", [-3, -2, 0, 1, 3])
    def test_signed_scalar_used_in_layout_preserves_its_point(self, observed):
        from full_graph_harness import load_full_graph

        size = observed + 4
        source = f'''class Repro(torch.nn.Module):
    def forward(self, n, x):
        return (torch.ops.aten.mul.Tensor(x, torch.sym_max(n, 1)),)
def load_args(reader):
    reader.symint({observed}, expr="s24")  # n
    buf = reader.storage(None, {4 * size})
    reader.tensor(buf, ({size},), (1,))  # x
'''
        annotations = '''class GraphModule(torch.nn.Module):
    def forward(self, n: "Sym(s24)", x: "f32[s24 + 4][1]cpu"):
        return (torch.ops.aten.mul.Tensor(x, torch.sym_max(n, 1)),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = _write(root / "runnable.py", source)
            paired = _write(root / "annotations.py", annotations)
            gm = load_graph_module(graph, annotation_path=paired, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            probe = torch.ones(size)
            self.assertEqual(gm(observed, probe)[0], probe * max(observed, 1))
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(inputs[0], observed)
            self.assertEqual(inputs[1].shape, (size,))
            self.assertEqual(instance(*inputs)[0], inputs[1] * max(observed, 1))

    @parametrize("dynamic_shape", [False, True])
    @parametrize("aliased", [False, True])
    def test_native_reader_symbolic_capacity_survives_rebinding(self, dynamic_shape, aliased):
        from full_graph_harness import load_full_graph, load_full_graph_definition

        dimension = "s24" if dynamic_shape else "2"
        names = ["x", "y"] if aliased else ["x"]
        inputs = ", ".join(names)
        arguments = ", ".join(f'{name}: "f32[{dimension}][1]cpu"' for name in names)
        reader_inputs = "\n".join(f"    reader.tensor(buf, ({dimension},), (1,))  # {name}" for name in names)
        source = f'''s24 = 4
class Repro(torch.nn.Module):
    def forward(self, {inputs}):
        return (torch.ops.aten.add.Tensor(x, {names[-1]}),)
def load_args(reader):
    buf = reader.storage(None, 4*s24)
{reader_inputs}
'''
        annotations = f'''class GraphModule(torch.nn.Module):
    def forward(self, {arguments}):
        return (torch.ops.aten.add.Tensor(x, {names[-1]}),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = _write(root / "runnable.py", source)
            paired = _write(root / "annotations.py", annotations)
            for generation in range(2):
                gm = load_graph_module(graph, annotation_path=paired if generation == 0 else None, tracing_mode="symbolic")
                self.assertIsNotNone(gm)
                state = _CaptureState(str(root / f"capture{generation}"), graph_dir=str(root / f"graphs{generation}"), validate=False)
                graph = Path(state.capture_full_graph(gm, validate_partitions=False))
                for size in (4, 8):
                    definition = load_full_graph_definition(graph, symbol_bindings={"s24": size})
                    instance, inputs, definition = load_full_graph(definition, default_device="cpu")
                    self.assertIn("s24", json.loads(graph.with_suffix(".meta.json").read_text())["symbols"])
                    self.assertEqual(inputs[0].shape, (size if dynamic_shape else 2,))
                    self.assertEqual(inputs[0].untyped_storage().nbytes(), 4 * size)
                    if aliased:
                        self.assertEqual(inputs[0].untyped_storage()._cdata, inputs[1].untyped_storage()._cdata)
                    self.assertEqual(instance(*inputs)[0], inputs[0] + inputs[-1])

    @parametrize("with_constant", [False, True])
    def test_paired_nested_readable_subgraphs_survive_recapture(self, with_constant):
        from unittest import mock

        from torch._dynamo.debug_utils import NNModuleToString
        from full_graph_harness import load_full_graph

        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        constant = graph.get_attr("_tensor_constant0") if with_constant else 1
        out = graph.call_function(torch.ops.aten.add.Tensor, (x, constant))
        graph.output(out)
        child = torch.fx.GraphModule({"_tensor_constant0": torch.tensor([2., 3., 4.])} if with_constant else {}, graph)
        outer = torch.fx.Graph()
        x = outer.placeholder("x")
        out = outer.call_module("child", (x,))
        outer.output(out)
        gm = torch.fx.GraphModule({"child": child}, outer)
        for module in (gm, child):
            for node in module.graph.nodes:
                if node.op in {"placeholder", "call_function", "call_module", "get_attr"}:
                    node.meta["val"] = torch.ones(3)
        source = NNModuleToString.convert(gm) + '''def load_args(reader):
    buf = reader.storage("buf", torch.float32, 12)
    reader.tensor(buf, (3,), (1,))  # x
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "runnable.py", source)
            annotations = _write(root / "post_grad.py", gm.print_readable(print_output=False))
            with mock.patch("torch.cuda.is_available", return_value=False):
                captured = load_graph_module(path, annotation_path=annotations, tracing_mode="symbolic")
            self.assertIsNotNone(captured)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(captured, validate_partitions=False)
            instance, inputs, definition = load_full_graph(saved, default_device="cpu")
            self.assertEqual(instance(*inputs), inputs[0] + (torch.tensor([2., 3., 4.]) if with_constant else 1))
            self.assertIsNotNone(load_graph_module(Path(saved)))

    def test_synthetic_native_quantization_rejects_unsafe_paths(self):
        from unittest import mock

        fake_quant = "torch.ao.quantization.fake_quantize.FakeQuantize"
        qat = "torch.ao.nn.qat.modules.linear.Linear"
        factory = "torch.ao.quantization.get_default_qat_qconfig"
        expressions = [
            "torch.ao.quantization.fake_quantize.disable_observer(torch.nn.Linear(2, 2))",
            "torch.ao.quantization.quantize(torch.nn.Linear(2, 2), None, None)",
            "torch.ao.nn.quantized.modules.linear.Linear(2, 2)",
            "torch.ao.quantization.fake_quantize.FixedQParamsFakeQuantize()",
            f"{fake_quant}(observer=custom_provider.Observer)",
            f"{fake_quant}(observer=torch.nn.Linear)",
            f"{fake_quant}(observer=torch.ao.quantization.observer._PartialWrapper)",
            f"{fake_quant}(torch.nn.Linear)",
            f"{fake_quant}(**{{'observer': torch.nn.Linear}})",
            f"{qat}(2, 2, qconfig=torch.ao.quantization)",
            f"{qat}(2, 2, qconfig={factory}('custom'))",
            f"{qat}(2, 2, qconfig={factory}('fbgemm', 1))",
            f"{qat}(2, 2, qconfig={factory}(backend='fbgemm'))",
            f"{qat}(2, 2, qconfig={factory}(*['fbgemm']))",
            f"{qat}(2, 2, qconfig={factory}('fbgemm', **{{}}))",
            f"{qat}(2, 2, qconfig={factory}(torch.ao.quantization))",
            f"{qat}(2, 2, qconfig={factory}(__import__('custom_provider')))",
            f"{qat}(2, 2, True, {factory}('fbgemm'))",
            f"{factory}('fbgemm')",
        ]
        with mock.patch.object(torch.ao.quantization, "get_default_qat_qconfig") as qconfig:
            for expression in expressions:
                with self.subTest(expression=expression):
                    source = f'''class Repro(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = {expression}
    def forward(self, x):
        return x
'''
                    with self.assertRaises(ValueError):
                        load_graph_class_from_source(source, "unsafe_quantization.py")
            qconfig.assert_not_called()
        for expression in (f"{fake_quant}()", f"{factory}('fbgemm')"):
            with self.subTest(forward=expression):
                source = f'''class Repro(torch.nn.Module):
    def forward(self, x):
        return {expression}
'''
                with self.assertRaises(ValueError):
                    load_graph_class_from_source(source, "unsafe_quantization_forward.py")
        for value in (fake_quant, qat, "torch.ao.quantization.observer.MinMaxObserver",
                      "torch.ao.quantization", factory):
            with self.subTest(value=value):
                source = f'''class Repro(torch.nn.Module):
    def forward(self, x):
        return (x, {value})
'''
                with self.assertRaises(ValueError):
                    load_graph_class_from_source(source, "unsafe_quantization_value.py")

    @parametrize("call", ["self.layer.to('cpu')", "self.layer.register_forward_hook(torch.ops.aten.relu.default)"])
    def test_leaf_module_method_calls_remain_restricted(self, call):
        source = f'''class Repro(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = Linear(3, 2)
    def forward(self, x):
        return {call}
'''
        with self.assertRaisesRegex(ValueError, "unsupported call"):
            load_graph_class_from_source(source, "restricted_modules.py")

    def test_constant_symint_saved_graph_without_sidecar(self):
        source = '''class Repro(torch.nn.Module):
    def forward(self, x: "f32[3][1]cpu", n: "Sym(256)"):
        return (torch.ops.aten.add.Tensor(x, n),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "graph.py", source)
            gm = load_graph_module(path)
            self.assertIsNotNone(gm)
            self.assertEqual(gm(torch.zeros(3), 256)[0], torch.full((3,), 256.))

    @parametrize("operation", ["functional", "mutation"])
    def test_restricted_loader_refuses_to_replay_process_local_triton_indices(self, operation):
        # Parsing is allowed (masking, fake tracing, repartition and bundle replay need it); replaying the
        # kernel_side_table index is refused (load_full_graph, see test_replay_dependencies).
        from full_graph_harness import UserTritonKernelReplayError, load_full_graph

        source = f'''class Repro(torch.nn.Module):
    def forward(self, x: "f32[4]cpu"):
        return (torch.ops.higher_order.triton_kernel_wrapper_{operation}(kernel_idx=0, constant_args_idx=0, grid=[], kwargs={{"x": x}}),)
'''
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            with self.assertRaises(UserTritonKernelReplayError):
                load_full_graph(path, default_device="cpu")

    def test_native_runnable_large_integer_tensor_constructor(self):
        from torch._dynamo.repro.after_aot import save_graph_repro
        from torch.fx.experimental.proxy_tensor import make_fx

        value = torch.ones(4097, dtype=torch.int64)
        example = torch.zeros_like(value)
        original = make_fx(lambda x: (x + value,))(example)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runnable.txt"
            with path.open("w") as source:
                save_graph_repro(source, original, (example,), "inductor")
            self.assertIn("torch.randint", path.read_text())
            gm = load_graph_module(path, tracing_mode="real")
            self.assertIsNotNone(gm)
            buffer = next(gm.buffers())
            self.assertEqual(buffer.shape, value.shape)
            self.assertEqual(buffer.dtype, torch.int64)
            self.assertEqual(gm(value.to(buffer.device))[0].shape, value.shape)

    @parametrize("function_name", ["ceil", "floor"])
    def test_native_runnable_symbolic_math_aliases(self, function_name):
        import math
        from torch._dynamo.repro.after_aot import save_graph_repro
        from torch.fx.experimental.proxy_tensor import make_fx

        function = getattr(math, function_name)

        def model(x):
            return (x * function(torch.sym_float(x.shape[0]) / 3),)

        example = torch.ones(4)
        original = make_fx(model, tracing_mode="symbolic")(example)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runnable.txt"
            with path.open("w") as source:
                save_graph_repro(source, original, (example,), "inductor")
            self.assertIn(f"math_{function_name}", path.read_text())
            gm = load_graph_module(path, tracing_mode="real")
            self.assertIsNotNone(gm)
            self.assertEqual(gm(example), model(example))

    @parametrize("overload", ["", ".default", ".Tensor"])
    def test_graph_loader_accepts_registered_custom_operators(self, overload):
        from torch.library import _scoped_library

        namespace = "bb_loader_test" + (overload.replace(".", "_") or "_packet")
        source = f'''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2]cpu"):
        return (torch.ops.{namespace}.scale{overload}(x),)
'''
        with _scoped_library(namespace, "DEF") as library:
            library.define("scale(Tensor x) -> Tensor")
            library.define("scale.Tensor(Tensor x) -> Tensor")
            library.impl("scale", lambda x: x * 2, "CompositeExplicitAutograd")
            library.impl("scale.Tensor", lambda x: x * 2, "CompositeExplicitAutograd")
            graph_cls = load_graph_class_from_source(source, "test_graph.py")
            x = torch.ones(2)
            self.assertEqual(graph_cls()(x), (x * 2,))

    def test_graph_loader_accepts_explicit_custom_operator_dependency(self):
        source = '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2]cpu"):
        return (torch.ops.bb_loader_missing.scale.default(x),)
'''
        graph_cls = load_graph_class_from_source(
            source, "test_graph.py",
            custom_ops=frozenset({
                "torch.ops.bb_loader_missing.scale",
                "torch.ops.bb_loader_missing.scale.default",
            }),
        )
        self.assertEqual(graph_cls.__name__, "GraphModule")

    def test_graph_loader_rejects_mutation_and_unknown_operator_namespaces(self):
        sources = (
            '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]cpu"):
        self.value = x
        return (x,)
''',
            '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]cpu"):
        return (torch.ops.unapproved.execute.default(x),)
''',
            '''
class GraphModule(
    torch.nn.Module,
    torch.serialization.os.system("touch should-not-exist") or object,
):
    def forward(self, x: "f32[2, 2]cpu"):
        return (x,)
''',
            '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]cpu"):
        leaked = torch.serialization.os.environ["BB_REVIEW_SECRET"]
        return (torch.ops.aten.scalar_tensor.default(leaked == "secret"),)
''',
            '''
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[2, 2]cpu"):
        alias = torch
        leaked = alias.serialization.os.environ["BB_REVIEW_SECRET"]
        return (torch.ops.aten.scalar_tensor.default(leaked == "secret"),)
''',
        )

        for source in sources:
            with self.subTest(source=source):
                with self.assertRaisesRegex(
                    ValueError,
                    "mutate|unsupported call|unsupported torch|one Module base",
                ):
                    load_graph_class_from_source(source, "test_graph.py")
    def test_loader_preserves_dynamism_symint_shares_tensor_dim(self):
        """Idempotence regression: a saved graph with a symint input shared
        with a tensor dynamic dim (s0 in both `Sym(s0)` and `f32[2, s0]`) MUST
        re-trace SYMBOLICALLY with the symint and the tensor dim as the SAME
        symbol. Real-mode tracing baked them to hints, so a dynamic saved graph
        recaptured as a STATIC region (different pattern hash, frozen dims,
        lifted _shape_param const list). This asserts the dim stays symbolic
        and the two placeholders share one symbol."""
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_SYM_INPUT,
            )
            gm = load_graph_module(graph)
            self.assertIsNotNone(gm)

            phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
            symint_ph = next(n for n in phs
                             if isinstance(n.meta.get("val"), torch.SymInt))
            tensor_ph = next(n for n in phs
                             if torch.is_tensor(n.meta.get("val")))
            tdim = tensor_ph.meta["val"].shape[1]
            # the tensor's 2nd dim must still be symbolic (NOT baked to a hint)
            self.assertIsInstance(tdim, torch.SymInt)
            # and it must be the SAME symbol as the symint input
            self.assertEqual(str(symint_ph.meta["val"].node.expr),
                             str(tdim.node.expr))

    def test_loader_preserves_floordiv_dims(self):
        """a saved annotation whose dim
        uses the closed grammar beyond +/-/* ('f32[2, s0//2]') must re-trace
        SYMBOLICALLY — pre-fix it silently fell back to a static real-mode
        trace (dim baked to the concrete hint, dynamism lost)."""
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_FLOORDIV_DIM,
            )
            gm = load_graph_module(graph)
            self.assertIsNotNone(gm)
            ph = next(n for n in gm.graph.nodes if n.op == "placeholder")
            self.assertIsInstance(ph.meta["val"].shape[1], torch.SymInt)

    def test_loader_refuses_static_recapture_of_dynamic_graph(self):
        """a graph with symbolic inputs
        whose rebuild genuinely fails (a dim folding to a non-integer at its
        hint) must FAIL ingestion (None) — never silently produce a static
        GraphModule for a dynamic family (f(f(x)) != f(x), corrupted point
        identity)."""
        with tempfile.TemporaryDirectory() as tmp:
            graph = _write(
                Path(tmp) / "full_graph_000.py",
                FULL_GRAPH_WITH_FLOORDIV_DIM.replace("s0//2", "s0*1.5"),
            )
            self.assertIsNone(load_graph_module(graph))

    @unittest.skipUnless(torch.cuda.is_available(), "captures validate on a GPU")
    def test_dynamic_full_graph_partitions_and_repro_reuses_artifact(self):
        """Run both execution surfaces through one serialized contract.

        The saved full graph must reuse one dynamic artifact at two points;
        after partitioning, the generated individual repro must do the same
        and produce the same values. This covers the seam that the loader
        idempotence and repro-only benchmark tests exercise separately.
        """
        import importlib.util
        import json
        import torch

        from dynamic_shape_replay import (
            _backed_args,
            _backed_replay_plan_for_repro,
            _backed_repro,
        )
        from full_graph_harness import prepare_full_graph_execution
        from repro_harness import load_shape_configs

        tmp = Path(tempfile.mkdtemp(prefix="full_graph_to_repro_exec_"))
        models_root = tmp / "repros" / "models"
        graph = (
            models_root
            / "torchbench"
            / "infer"
            / "m"
            / "full_graph_000.py"
        )
        _write(graph, FULL_GRAPH_SYM_POINTWISE)
        graph.with_suffix(".meta.json").write_text(json.dumps({
            "schema_version": 2,
            "inputs": [
                ["I", 2, "s0"],
                [[2, "s0"], "f32", {"dev": "cpu"}],
            ],
            "outputs": [[[2, "s0"], "f32", {"dev": "cpu"}]],
            "tensor_attrs": {},
            "symbols": {"s0": {"hint": 2, "range": [2, None]}},
            "guards": [],
            "captured_dynamic": True,
        }))

        def backend_recorder(graphs):
            def backend(gm, _inputs):
                graphs.append(gm)
                return gm.forward
            return backend

        def output_tensor(output):
            return output[0] if isinstance(output, tuple) else output

        # Surface 1: the saved full graph itself.
        full_execution = prepare_full_graph_execution(
            graph, default_device="cpu")
        full_graphs = []
        full_compiled = torch.compile(
            full_execution.module,
            backend=backend_recorder(full_graphs),
        )
        expected = {}
        for size in (2, 4):
            args = full_execution.args({"s0": size})
            args[0].copy_(
                torch.arange(2 * size, dtype=args[0].dtype).reshape(2, size))
            expected[size] = output_tensor(full_compiled(*args)).detach().cpu()
        self.assertEqual(len(full_graphs), 1)
        torch._dynamo.reset()

        # Partition the symbolically reloaded graph into a canonical repro.
        gm = load_graph_module(graph)
        self.assertIsNotNone(gm)
        target = recapture.infer_target(graph, models_root=models_root)
        output_root = tmp / "out"
        recapture.process_graph_for_target(
            gm, target, output_root, validate=True)
        repro_dirs = list((output_root / "canonical").iterdir())
        self.assertEqual(len(repro_dirs), 1)
        repro_file = repro_dirs[0] / "repro.py"

        module_spec = importlib.util.spec_from_file_location(
            "_partitioned_dynamic_repro", repro_file)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        plan = _backed_replay_plan_for_repro(str(repro_file))
        self.assertIsNotNone(plan)

        # Surface 2: the generated individual repro.
        repro_graphs = []
        repro_compiled = torch.compile(
            _backed_repro(module.Repro(), plan),
            backend=backend_recorder(repro_graphs),
        )
        for size in (2, 4):
            config = next(iter(load_shape_configs(
                str(repro_file),
                symbol_bindings={"s0": size},
            ).values()))
            inputs = module.make_inputs(config)
            inputs[0].copy_(
                torch.arange(
                    2 * size,
                    dtype=inputs[0].dtype,
                    device=inputs[0].device,
                ).reshape(2, size)
            )
            actual = output_tensor(
                repro_compiled(*_backed_args(inputs, plan))).detach().cpu()
            torch.testing.assert_close(actual, expected[size])
        self.assertEqual(len(repro_graphs), 1)
        torch._dynamo.reset()

    def test_recapture_is_fixed_point_for_dynamic_graph(self):
        """recapture(recapture(x)) == recapture(x): a dynamic saved graph,
        recaptured twice, yields byte-identical canonical content. Guards the
        whole idempotence chain (load -> partition -> merge) for symbolic
        shapes, not just that the loader doesn't crash."""
        import json
        canon_a = self._recapture_once(FULL_GRAPH_WITH_SYM_INPUT, "a")
        canon_b = self._recapture_once(FULL_GRAPH_WITH_SYM_INPUT, "b")
        self.assertEqual(sorted(canon_a), sorted(canon_b),
                         "pattern-hash region set not stable across recapture")
        for region in canon_a:
            for fname in ("repro.py", "shapes.json"):
                fa = canon_a[region] / fname
                fb = canon_b[region] / fname
                if fa.exists() and fb.exists():
                    self.assertEqual(fa.read_text(), fb.read_text(),
                                     f"{region}/{fname} not byte-stable")

    @unittest.skipUnless(torch.cuda.is_available(), "captures validate on a GPU")
    def test_recapture_composition_is_fixed_point(self):
        """f(f(x)) == f(x) THROUGH the pipeline (alignment §6b): the sibling
        fixed-point test runs the FIRST generation twice, which proves
        determinism, not composition. Here the LOADED symbolic gm is re-traced
        a SECOND time (generation 2 = f(f(x))) and BOTH generations are
        processed through partition/merge into fresh canonical roots — same
        region-dir set, byte-identical repro.py / shapes.json, and the
        symint/tensor-dim symbol sharing survives generation 2."""
        import torch
        from torch.fx.experimental.proxy_tensor import make_fx

        tmp = Path(tempfile.mkdtemp(prefix="fixedpoint_compose_"))
        models_root = tmp / "repros" / "models"
        gpath = models_root / "torchbench" / "infer" / "m" / "full_graph_000.py"
        # A fixture that actually CAPTURES a region: the bare-reshape source
        # the sibling test uses partitions to zero regions, which made an
        # empty-vs-empty comparison pass vacuously.
        _write(gpath, FULL_GRAPH_SYM_POINTWISE)
        target = recapture.infer_target(gpath, models_root=models_root)

        gm1 = load_graph_module(gpath)
        self.assertIsNotNone(gm1)

        # Generation 2: symbolic re-trace OF THE LOADED gm, driving its own
        # placeholder values back through it under their fake mode.
        vals = [n.meta["val"] for n in gm1.graph.nodes
                if n.op == "placeholder"]
        fake_mode = torch._guards.detect_fake_mode(vals)
        self.assertIsNotNone(fake_mode)
        with fake_mode:
            gm2 = make_fx(gm1, tracing_mode="symbolic")(*vals)

        # The composed generation still shares ONE symbol between the symint
        # input and the tensor dynamic dim — dynamism survived f(f(x)).
        phs2 = [n for n in gm2.graph.nodes if n.op == "placeholder"]
        symint_ph = next(n for n in phs2
                         if isinstance(n.meta.get("val"), torch.SymInt))
        tensor_ph = next(n for n in phs2
                         if torch.is_tensor(n.meta.get("val")))
        tdim = tensor_ph.meta["val"].shape[1]
        self.assertIsInstance(tdim, torch.SymInt)
        self.assertEqual(str(symint_ph.meta["val"].node.expr),
                         str(tdim.node.expr))

        def _process(gm, tag):
            root = tmp / f"out_{tag}"
            recapture.process_graph_for_target(gm, target, root,
                                               validate=True)
            canon = root / "canonical"
            return ({d.name: d for d in canon.iterdir()}
                    if canon.exists() else {})

        canon_1 = _process(gm1, "gen1")
        canon_2 = _process(gm2, "gen2")
        self.assertTrue(canon_1)
        self.assertEqual(sorted(canon_1), sorted(canon_2),
                         "region set not stable under composition")
        for region in canon_1:
            for fname in ("repro.py", "shapes.json"):
                fa = canon_1[region] / fname
                fb = canon_2[region] / fname
                self.assertEqual(fa.exists(), fb.exists(),
                                 f"{region}/{fname} presence differs")
                if fa.exists():
                    ta, tb = fa.read_text(), fb.read_text()
                    if fname == "shapes.json":
                        # occurrence_sources name the source graph's nodes,
                        # which a re-trace renumbers (mul -> mul_2).
                        ta, tb = (json.dumps(_without_sources(json.loads(t)), indent=1)
                                  for t in (ta, tb))
                    self.assertEqual(
                        ta, tb, f"{region}/{fname} not byte-stable under composition")

    def _recapture_once(self, source: str, tag: str) -> dict:
        """Recapture one saved-graph source into a fresh root; return
        {region_dir_name: canonical_dir_path}. Helper for the fixed-point test."""
        tmp = Path(tempfile.mkdtemp(prefix=f"fixedpoint_{tag}_"))
        models_root = tmp / "repros" / "models"
        gpath = models_root / "torchbench" / "infer" / "m" / "full_graph_000.py"
        gpath.parent.mkdir(parents=True, exist_ok=True)
        _write(gpath, source)
        canonical_root = tmp / "out"
        target = recapture.infer_target(gpath, models_root=models_root)
        gm = load_graph_module(gpath)
        self.assertIsNotNone(gm)
        recapture.process_graph_for_target(gm, target, canonical_root, validate=True)
        canon = canonical_root / "canonical"
        return {d.name: d for d in canon.iterdir()} if canon.exists() else {}

    def test_graph_loader_allows_dunder_operator_overloads(self):
        source = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "i64[4]cpu"):
        return (torch.ops.aten.__rshift__.Scalar(x, 1),)
"""
        graph_cls = load_graph_class_from_source(source, "test_graph.py")

        (out,) = graph_cls()(torch.tensor([8, 4, 2, 1]))
        self.assertEqual([4, 2, 1, 0], out.tolist())

    def test_graph_loader_rejects_dunder_escapes(self):
        escapes = (
            "torch.ops.aten.__class__",
            "torch.ops.aten.__dict__",
            "torch.ops.aten.__getattribute__('add')",
            "torch.ops.aten.__rshift__.__globals__",
            "torch.ops.aten.__rshift__.Scalar.__class__",
            "torch.ops.unapproved.__rshift__.Scalar(x, 1)",
            "x.__class__.__subclasses__()",
            "torch.__builtins__",
            "self.__init__.__globals__",
        )
        for escape in escapes:
            source = f"""
class GraphModule(torch.nn.Module):
    def forward(self, x: "i64[4]cpu"):
        y = {escape}
        return (x,)
"""
            with self.subTest(escape=escape):
                with self.assertRaisesRegex(
                    ValueError, "unsafe|unsupported call|unsupported torch"
                ):
                    load_graph_class_from_source(source, "test_graph.py")

        shadowed = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "i64[4]cpu"):
        torch = x
        return (torch.ops.aten.__rshift__.Scalar(x, 1),)
"""
        with self.assertRaisesRegex(ValueError, "unsafe"):
            load_graph_class_from_source(shadowed, "test_graph.py")

    def test_loader_traces_random_constant_buffers_registered_in_init(self):
        # fx_graph_runnable's form for buffers too large to print.
        source = """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('_tensor_constant0', torch.randint(1, size=[3], dtype=torch.int64))
        self.register_buffer('_tensor_constant1', torch.randn([3], dtype=torch.float32))

    def forward(self, x: "f32[4, 3]"):
        _tensor_constant0: "i64[3][1]cpu" = self._tensor_constant0
        _tensor_constant1: "f32[3][1]cpu" = self._tensor_constant1
        index = torch.ops.aten.index.Tensor(x, [None, _tensor_constant0])
        return (index, torch.ops.aten.mul.Tensor(_tensor_constant1, 2))
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            graphs = [load_graph_module(path, tracing_mode=mode) for mode in ("fake", "symbolic")]

        for gm in graphs:
            self.assertIsNotNone(gm)
            constants = [getattr(gm, n.target) for n in gm.graph.nodes if n.op == "get_attr"]
            self.assertEqual([torch.int64, torch.float32], [c.dtype for c in constants])
            self.assertEqual([0, 0, 0], constants[0].tolist())

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_loader_loads_random_cuda_constant_buffers_before_cuda_init(self):
        source = """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('_tensor_constant0', torch.randint(1, size=[3], dtype=torch.int64).to("cuda:0"))

    def forward(self, x: "f32[4, 3]"):
        _tensor_constant0: "i64[3][1]cuda:0" = self._tensor_constant0
        return (torch.ops.aten.index.Tensor(x, [None, _tensor_constant0]),)
"""
        script = (
            "import sys; from pathlib import Path\n"
            f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'scripts')!r}]\n"
            "import torch; from ingest_tlparse import load_graph_module\n"
            "assert not torch.cuda.is_initialized()\n"
            "gm = load_graph_module(Path(sys.argv[1]), tracing_mode='symbolic')\n"
            "print([str(getattr(gm, n.target).device) for n in gm.graph.nodes if n.op == 'get_attr'])\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            result = subprocess.run(
                [sys.executable, "-c", script, str(path)],
                capture_output=True,
                text=True,
                timeout=600,
            )

        self.assertEqual(0, result.returncode, result.stderr[-2000:])
        self.assertEqual("['cuda:0']", result.stdout.strip().splitlines()[-1])

    def test_graph_loader_limits_tensor_factories_to_buffer_constants(self):
        sources = (
            # Not one of the factories fx_graph_runnable writes.
            """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('b', torch.load('weights.pt'))
""",
            # A method other than .to on the factory result.
            """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('b', torch.randn([3]).numpy())
""",
            # .to with a non-constant argument.
            """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('b', torch.randn([3]).to(torch.serialization.os.getcwd()))
""",
            # A factory argument that escapes.
            """
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('b', torch.randn([3], dtype=torch.serialization.os.system('true')))
""",
        )
        for source in sources:
            with self.subTest(source=source):
                with self.assertRaisesRegex(
                    ValueError, "unsupported call|unsupported torch"
                ):
                    load_graph_class_from_source(source, "test_graph.py")

        for device, error in (("nowhere", "invalid device"), ("meta", "unsupported device")):
            source = f"""
class GraphModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('b', torch.randn([3]).to("{device}"))
"""
            with self.subTest(device=device):
                with self.assertRaisesRegex(ValueError, error):
                    load_graph_class_from_source(source, "test_graph.py")

    def test_loader_resolves_and_binds_symint_inputs_from_expressions(self):
        # primals_1 has no written value but its symbol is bound at module
        # level; primals_2 is an expression of two symbols.
        source = """
s0 = 6
s1 = 2


class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, primals_1, primals_2, primals_3):
        full = torch.ops.aten.full.default([primals_2], 1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
        cat = torch.ops.aten.cat.default([primals_3, full]);  primals_3 = full = None
        mul = primals_1 * 2;  primals_1 = None
        return (cat, mul)


def load_args(reader):
    reader.symint(None, expr='s0')  # primals_1
    reader.symint(8, expr='s0 + s1')  # primals_2
    buf0 = reader.storage(None, 4*s0, device=device(type='cpu'), dtype_hint=torch.float32)
    reader.tensor(buf0, (s0,), is_leaf=True)  # primals_3
load_args._version = 0
mod = Repro()
"""
        specs = _parse_input_shapes_from_reader(source)
        self.assertEqual([6, 8], [spec["value"] for spec in specs[:2]])

        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "fx_graph_runnable.py", source)
            graphs = [load_graph_module(path, tracing_mode=mode) for mode in ("real", "symbolic")]

        real, symbolic = graphs
        self.assertIsNotNone(real)
        self.assertIsNotNone(symbolic)
        self.assertTrue(symbolic.meta["better_benchmark_captured_dynamic"])
        placeholders = [n.meta["val"] for n in symbolic.graph.nodes if n.op == "placeholder"]
        self.assertTrue(all(isinstance(value, torch.SymInt) for value in placeholders[:2]))

    def test_ingest_writes_graphs_with_constant_symint_inputs(self):
        # A SymInt specialized to a constant (expr='4') traces as a plain int,
        # so its input spec must be a scalar like the captured placeholder.
        source = """
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, primals_1, primals_2):
        view = torch.ops.aten.view.default(primals_2, [primals_1, 2]);  primals_1 = primals_2 = None
        relu = torch.ops.aten.relu.default(view);  view = None
        return (relu,)


def load_args(reader):
    reader.symint(4, expr='4')  # primals_1
    buf0 = reader.storage(None, 32, device=device(type='cpu'), dtype_hint=torch.float32)
    reader.tensor(buf0, (8,), is_leaf=True)  # primals_2
load_args._version = 0
mod = Repro()
"""
        specs = _parse_input_shapes_from_reader(source)
        self.assertEqual(("scalar", 4), (specs[0]["kind"], specs[0]["value"]))

        from capture_hook import _CaptureState

        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "fx_graph_runnable.py", source)
            graph_module = load_graph_module(path, tracing_mode="symbolic")
            state = _CaptureState(str(Path(tmp) / "capture"), label="g", graph_dir=str(Path(tmp) / "g"))
            state.process_graph(graph_module)
            state.finalize()
            self.assertTrue((Path(tmp) / "g" / "full_graph_000.py").exists())

    def test_loader_still_rejects_unresolvable_symint_inputs(self):
        source = """
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, primals_1):
        mul = primals_1 * 2;  primals_1 = None
        return (mul,)


def load_args(reader):
    reader.symint(None, expr='s7')  # primals_1
load_args._version = 0
mod = Repro()
"""
        specs = _parse_input_shapes_from_reader(source)
        self.assertIsNone(specs[0]["value"])

    def test_loader_copies_only_views_that_eager_cannot_perform(self):
        # A padded matmul's output sliced back to its width has row stride 8,
        # so merging its rows cannot be a view; splitting its last dim can.
        source = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[6, 8][8, 1]cpu"):
        slice_1: "f32[6, 4][8, 1]cpu" = torch.ops.aten.slice.Tensor(x, 1, 0, -4);  x = None
        view: "f32[2, 12][12, 1]cpu" = torch.ops.aten.view.default(slice_1, [-1, 12])
        view_1: "f32[6, 2, 2][8, 2, 1]cpu" = torch.ops.aten.view.default(slice_1, [6, 2, 2]);  slice_1 = None
        return (view, view_1)
"""
        x = torch.arange(48, dtype=torch.float32).reshape(6, 8)
        expected = (x[:, :4].reshape(2, 12), x[:, :4].view(6, 2, 2))
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            graphs = {
                mode: load_graph_module(path, tracing_mode=mode)
                for mode in ("real", "fake", "symbolic")
            }

        for mode, gm in graphs.items():
            with self.subTest(mode=mode):
                self.assertIsNotNone(gm)
                targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
                self.assertEqual(1, targets.count(torch.ops.aten.view.default))
                self.assertIn(torch.ops.aten.clone.default, targets)
        out = graphs["real"](x)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(out, expected)))
        # The view eager can perform still aliases the input.
        self.assertEqual(x.data_ptr(), out[1].data_ptr())

    def test_loader_rejects_copied_views_whose_aliasing_is_observed(self):
        prefix = """
class GraphModule(torch.nn.Module):
    def forward(self, x: "f32[6, 8][8, 1]cpu"):
        slice_1: "f32[6, 4][8, 1]cpu" = torch.ops.aten.slice.Tensor(x, 1, 0, -4)
        view: "f32[24][1]cpu" = torch.ops.aten.view.default(slice_1, [-1]);  slice_1 = None
"""
        bodies = {
            "in-place op": """
        add_: "f32[24][1]cpu" = torch.ops.aten.add_.Tensor(view, 1);  view = None
        return (x,)
""",
            "as_strided": """
        as_strided: "f32[3, 4][8, 1]cpu" = torch.ops.aten.as_strided.default(view, [3, 4], [8, 1], 0);  view = None
        return (as_strided,)
""",
            "as_strided on a view": """
        view_1: "f32[2, 12][12, 1]cpu" = torch.ops.aten.view.default(view, [2, 12]);  view = None
        as_strided: "f32[3, 4][8, 1]cpu" = torch.ops.aten.as_strided.default(view_1, [3, 4], [8, 1], 0);  view_1 = None
        return (as_strided,)
""",
        }
        for case, body in bodies.items():
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                path = _write(Path(tmp) / "full_graph_000.py", prefix + body)
                self.assertIsNone(load_graph_module(path, tracing_mode="fake"))

        # as_strided on a fresh result is unaffected by the copy.
        source = prefix + """
        mul: "f32[24][1]cpu" = torch.ops.aten.mul.Tensor(view, 2);  view = None
        as_strided: "f32[3, 4][8, 1]cpu" = torch.ops.aten.as_strided.default(mul, [3, 4], [8, 1], 0);  mul = None
        return (as_strided,)
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "full_graph_000.py", source)
            self.assertIsNotNone(load_graph_module(path, tracing_mode="fake"))


class TestBuildSymbolicInputs(TestCase):
    """Unit tests for _build_symbolic_inputs symbol resolution (CPU, no CUDA).

    Regression coverage for the symint/stride/hint resolution bugs where a
    dynamic quantity silently collapsed to a constant (losing dynamism):
      - constant symint (Sym(256)) and composite symint (Sym(s0*s1))
      - a symbol appearing ONLY in a stride expr
      - a symbol whose hint is 0 or 1 (ShapeEnv 0/1-specialization)
    """

    def _build(self, specs, hints=None, definitions=None):
        import torch
        return _build_symbolic_inputs(
            specs,
            torch.device("cpu"),
            hints or {},
            symbol_definitions=definitions,
        )

    def test_constant_symint_keeps_value_not_default(self):
        import torch
        specs = [
            {"kind": "tensor", "name": "x", "shape": ["s0"],
             "dtype": "float32", "stride": ["1"], "device": "cpu"},
            {"kind": "symint", "name": "n", "value": 256},
        ]
        _mode, inputs = self._build(specs, {"s0": 8})
        self.assertEqual(inputs[1], 256)  # not collapsed to the default hint

    def test_composite_symint_stays_symbolic(self):
        import torch
        specs = [
            {"kind": "tensor", "name": "x", "shape": ["s0", "s1"],
             "dtype": "float32", "stride": ["s1", "1"], "device": "cpu"},
            {"kind": "symint", "name": "n", "expr": "s0*s1"},
        ]
        _mode, inputs = self._build(specs, {"s0": 8, "s1": 4})
        self.assertIsInstance(inputs[1], torch.SymInt)

    def test_stride_only_symbol_is_seeded(self):
        import torch
        # s2 appears ONLY in the stride, never in a shape dim or the sidecar.
        specs = [
            {"kind": "tensor", "name": "x", "shape": ["s0", "4"],
             "dtype": "float32", "stride": ["s2", "s0"], "device": "cpu"},
        ]
        res = self._build(specs, {})
        self.assertIsNotNone(res, "stride-only symbol dropped -> rebuild None")
        _mode, inputs = res
        self.assertIsInstance(inputs[0].stride()[0], torch.SymInt)

    def test_hint_one_does_not_specialize(self):
        import torch
        specs = [
            {"kind": "tensor", "name": "x", "shape": ["s0"],
             "dtype": "float32", "stride": ["1"], "device": "cpu"},
        ]
        _mode, inputs = self._build(specs, {"s0": 1})  # falsy hint
        self.assertIsInstance(inputs[0].shape[0], torch.SymInt)

    def test_unbacked_provenance_and_range_survive_rebuild(self):
        """Saved-graph replay must not silently turn an unbacked root backed."""
        specs = [
            {"kind": "tensor", "name": "x", "shape": ["s0", 3],
             "dtype": "float32", "stride": ["3", "1"], "device": "cpu"},
            {"kind": "symint", "name": "n", "expr": "s0"},
        ]
        for definition in (
            {
                "s0": {
                    "observed_value": 8,
                    "range": [0, 64],
                    "unbacked": True,
                    "optimization_hint": 16,
                },
            },
            {
                "s0": {
                    "range": [0, 64],
                    "unbacked": True,
                    "optimization_hint": 9,
                },
            },
            {
                "s0": {
                    "range": [0, 64],
                    "unbacked": True,
                },
            },
        ):
            mode, inputs = self._build(
                specs, definitions=definition)
            expr = inputs[1].node.expr
            self.assertTrue(mode.shape_env.is_unbacked_symint(expr))
            value_range = mode.shape_env.var_to_range[expr]
            self.assertEqual(int(value_range.lower), 0)
            self.assertEqual(int(value_range.upper), 64)
            self.assertEqual(inputs[0].shape[0].node.expr, expr)
            from full_graph_harness import _harvest_shape_env
            recaptured = next(iter(
                _harvest_shape_env(mode.shape_env)["symbols"].values()))
            self.assertEqual(recaptured, definition["s0"])

    def test_composite_grammar_dims_stay_symbolic(self):
        """valid saved dims using the closed torch
        grammar beyond +/-/* (floordiv, CeilToInt, PythonMod) must rebuild
        SYMBOLICALLY over the SAME base symbol — the old evaluator's charset
        gate returned None for them and the whole graph silently recaptured
        static."""
        import torch
        for dim in ("s0//2", "CeilToInt(s0/3)", "PythonMod(s0, 4)"):
            specs = [{"kind": "tensor", "name": "x", "shape": ["s0", dim],
                      "dtype": "float32", "stride": None, "device": "cpu"}]
            res = self._build(specs, {"s0": 8})
            self.assertIsNotNone(res, dim)
            _mode, inputs = res
            d0, d1 = inputs[0].shape[0], inputs[0].shape[1]
            self.assertIsInstance(d1, torch.SymInt, dim)
            self.assertIn(str(d0.node.expr), str(d1.node.expr), dim)

    def test_non_integral_dim_refuses(self):
        """A dim expr that folds to a NON-integer at the hint ('s0*1.5' at
        s0=8 -> 12.0) cannot be traced at a concrete size — the rebuild must
        return None (caller fails ingestion), never guess a coercion."""
        specs = [{"kind": "tensor", "name": "x", "shape": ["s0*1.5"],
                  "dtype": "float32", "stride": None, "device": "cpu"}]
        self.assertIsNone(self._build(specs, {"s0": 8}))


class TestSidecarSymbolHints(TestCase):
    """Sidecar point values remain typed and separate from optimizer hints."""

    def _hints(self, symbols):
        with tempfile.TemporaryDirectory() as tmp:
            g = Path(tmp) / "full_graph_000.py"
            g.write_text("# stub")
            (g.with_name("full_graph_000.meta.json")).write_text(
                __import__("json").dumps({"symbols": symbols}))
            return _sidecar_symbol_hints(g)

    def test_full_definition_keeps_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            g = Path(tmp) / "full_graph_000.py"
            g.write_text("# stub")
            symbols = {
                "s0": {
                    "observed_value": 8,
                    "range": [0, None],
                    "unbacked": True,
                    "optimization_hint": 32,
                },
            }
            (g.with_name("full_graph_000.meta.json")).write_text(
                __import__("json").dumps({"symbols": symbols}))
            self.assertEqual(_sidecar_symbol_definitions(g), symbols)

    def test_int_hint_is_kept(self):
        self.assertEqual(self._hints({"s0": {"hint": 16}}), {"s0": 16})

    def test_bool_hint_is_rejected(self):
        # isinstance(True, int) is True; a bool must not seed a size-1 hint.
        self.assertEqual(self._hints({"s0": {"hint": True}}), {})

    def test_integral_float_is_rejected_not_normalized(self):
        self.assertEqual(self._hints({"s0": {"hint": 4.0}}), {})

    def test_non_integral_and_garbage_are_dropped(self):
        self.assertEqual(
            self._hints({"a": {"hint": 3.5}, "b": {"hint": "8"},
                         "c": {"hint": None}, "d": "notadict"}),
            {})


class TestNativeLeafModules(TestCase):
    def test_retained_random_parameter_restores_exact_values(self, device):
        from full_graph_harness import instantiate_full_graph, load_full_graph_definition

        source = '''class Repro(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn([2]))
    def forward(self, x):
        return (torch.ops.aten.mul.Tensor(x, self.weight),)
def load_args(reader):
    buf = reader.storage("buf", torch.float32, 8)
    reader.tensor(buf, (2,), (1,))  # x
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source)
            paired = _write(root / "annotations.py", source[:source.index("def load_args")].replace(
                "def forward(self, x):", 'def forward(self, x: "f32[2][1]"):'))
            gm = load_graph_module(path, annotation_path=paired, tracing_mode="symbolic")
            self.assertIsNotNone(gm)
            expected = gm.meta["better_benchmark_source_tensor_attrs"]["weight"].to(device)
            state = _CaptureState(str(root / "capture"), graph_dir=str(root / "graphs"), validate=False)
            saved = state.capture_full_graph(gm, validate_partitions=False)
            restored = instantiate_full_graph(load_full_graph_definition(saved), default_device=device).to(device)
            self.assertEqual(restored.weight, expected)
            self.assertEqual(restored(torch.ones(2, device=device))[0], expected)

    def test_native_runnable_leaf_modules(self, device):
        from torch._dynamo.debug_utils import NNModuleToString
        from full_graph_harness import instantiate_full_graph, load_full_graph_definition

        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(3, 2)
                self.activation = torch.nn.ReLU()

            def forward(self, x):
                return self.activation(self.layer(x))

        gm = torch.fx.symbolic_trace(Network().to(device))
        source = NNModuleToString.convert(gm)
        graph_cls = load_graph_class_from_source(source, "native_modules.py")
        instance = graph_cls()
        x = torch.randn(4, 3, device=device)
        self.assertEqual(instance(x), instance.activation(instance.layer(x)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _write(root / "graph.py", source + '''
def load_args(reader):
    buf = reader.storage("buf", torch.float32, 48)
    reader.tensor(buf, (4, 3), (3, 1))  # x
''')
            paired = _write(root / "annotations.py", source.replace(
                "def forward(self, x):", 'def forward(self, x: "f32[s0, 3][3, 1]"):'))
            captured = load_graph_module(path, annotation_path=paired, tracing_mode="symbolic")
            self.assertIsNotNone(captured)
            attrs = captured.meta["better_benchmark_source_tensor_attrs"]
            expected_weight = attrs["layer.weight"].to(device)
            expected_bias = attrs["layer.bias"].to(device)
            expected_output = torch.nn.functional.linear(x, expected_weight, expected_bias).relu()
            for generation in range(2):
                state = _CaptureState(str(root / f"capture{generation}"),
                                      graph_dir=str(root / f"graphs{generation}"), validate=False)
                path = Path(state.capture_full_graph(captured, validate_partitions=False))
                restored = instantiate_full_graph(load_full_graph_definition(path), default_device=device).to(device)
                self.assertIsInstance(restored.layer.weight, torch.nn.Parameter)
                self.assertEqual(restored.layer.weight, expected_weight)
                self.assertEqual(restored(x), expected_output)
                captured = load_graph_module(path, tracing_mode="symbolic")
                self.assertIsNotNone(captured)


    @parametrize("kind,size", [("buffer", 3), ("buffer", 4097), ("parameter", 4097)])
    def test_native_runnable_tensor_initializers(self, device, kind, size):
        from full_graph_harness import load_graph_class_from_source
        from torch._dynamo.repro.after_aot import save_graph_repro
        from torch.fx.experimental.proxy_tensor import make_fx

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                value = torch.ones(size, device=device)
                if kind == "buffer":
                    self.register_buffer("weight", value)
                else:
                    self.weight = torch.nn.Parameter(value)

            def forward(self, x):
                return (x + self.weight,)

        example = torch.zeros(size, device=device)
        original = make_fx(Model())(example)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runnable.txt"
            with path.open("w") as source:
                save_graph_repro(source, original, (example,), "inductor")
            if kind == "buffer" and size == 4097:
                self.assertIn("torch.randn", path.read_text())
            instance = load_graph_class_from_source(path.read_text(), path)()
            value = next(instance.buffers()) if kind == "buffer" else next(instance.parameters())
            self.assertEqual(value.device, torch.device(device))
            gm = load_graph_module(path, tracing_mode="real")
            self.assertIsNotNone(gm)
            value = next(gm.buffers()) if kind == "buffer" else next(gm.parameters())
            self.assertEqual(value.shape, (size,))
            self.assertEqual(value.dtype, torch.float32)
            replay_input = example.to(value.device)
            self.assertEqual(gm(replay_input)[0], replay_input + value)

    @parametrize("name,observer,dtype_name,qscheme,extra", (
            ("FakeQuantize", "MinMaxObserver", "quint8", "per_tensor_affine", ""),
            ("FakeQuantize", "HistogramObserver", "quint8", "per_tensor_symmetric", ""),
            ("FakeQuantize", "PerChannelMinMaxObserver", "qint8", "per_channel_affine", ", ch_axis=0"),
            ("FakeQuantize", "MovingAveragePerChannelMinMaxObserver", "quint8",
             "per_channel_affine_float_qparams", ", ch_axis=0"),
            ("FusedMovingAvgObsFakeQuantize", "MovingAverageMinMaxObserver", "quint8", "per_tensor_affine", ""),
            ("FusedMovingAvgObsFakeQuantize", "MovingAveragePerChannelMinMaxObserver", "qint8",
             "per_channel_symmetric", ", ch_axis=0"),
        ))
    def test_synthetic_native_fake_quant_modules(self, device, name, observer, dtype_name, qscheme, extra):
        quant_min, quant_max = (-128, 127) if dtype_name == "qint8" else (0, 255)
        is_dynamic = observer == "MinMaxObserver"
        reduce_range = name == "FusedMovingAvgObsFakeQuantize" and observer == "MovingAverageMinMaxObserver"
        source = f'''class Repro(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.ao.quantization.fake_quantize.{name}(observer=torch.ao.quantization.observer.{observer}, quant_min={quant_min}, quant_max={quant_max}, dtype=torch.{dtype_name}, qscheme=torch.{qscheme}, is_dynamic={is_dynamic}, reduce_range={reduce_range}{extra}).to("{device}")
    def forward(self, x):
        return self.layer(x)
'''
        instance = load_graph_class_from_source(source, "native_fake_quant.py")()
        self.assertIsInstance(instance.layer, getattr(torch.ao.quantization.fake_quantize, name))
        self.assertIsInstance(instance.layer.activation_post_process,
                              getattr(torch.ao.quantization.observer, observer))
        self.assertEqual(instance.layer.dtype, getattr(torch, dtype_name))
        self.assertEqual(instance.layer.qscheme, getattr(torch, qscheme))
        self.assertEqual(instance.layer.is_dynamic, is_dynamic)
        self.assertEqual(instance.layer.quant_max, quant_max // 2 if reduce_range else quant_max)
        self.assertTrue(all(str(buffer.device) == str(torch.device(device))
                            for buffer in instance.layer.buffers()))
        x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.5, 2.0]], device=device)
        self.assertEqual(instance(x), instance.layer(x))


    @parametrize(
        "path,dim,extra,backend",
        [(f"torch.ao.nn.qat.modules.conv.Conv{dim}d", dim, "", backend)
         for dim in (1, 2, 3) for backend in ("fbgemm", "qnnpack", "onednn")]
        + [(f"torch.ao.nn.intrinsic.qat.modules.conv_fused.{name}{dim}d", dim,
            ", eps=1e-5, momentum=0.1, freeze_bn=False" if "Bn" in name else "", backend)
           for name in ("ConvBn", "ConvBnReLU", "ConvReLU") for dim in (1, 2, 3)
           for backend in ("fbgemm", "qnnpack", "onednn")]
        + [("torch.ao.nn.qat.modules.linear.Linear", 0, "", backend)
           for backend in ("fbgemm", "x86", "qnnpack", "onednn")]
        + [("torch.ao.nn.intrinsic.qat.modules.linear_relu.LinearReLU", 0, "", backend)
           for backend in ("fbgemm", "qnnpack", "onednn")],
    )
    def test_synthetic_native_qat_modules(self, device, path, dim, extra, backend):
        from torch._subclasses.fake_tensor import FakeTensorMode

        args = "2, 3, bias=True" if not dim else (
            f"2, 3, kernel_size={(1,) * dim!r}, stride={(1,) * dim!r}, "
            f"padding={(0,) * dim!r}, dilation={(1,) * dim!r}, groups=1, bias=True, padding_mode='zeros'{extra}")
        source = f'''class Repro(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = {path}({args}, qconfig=torch.ao.quantization.get_default_qat_qconfig('{backend}')).to("{device}")
    def forward(self, x):
        return self.layer(x)
'''
        instance = load_graph_class_from_source(source, "native_qat.py")()
        self.assertEqual(f"{type(instance.layer).__module__}.{type(instance.layer).__name__}", path)
        self.assertEqual(repr(instance.layer.qconfig),
                         repr(torch.ao.quantization.get_default_qat_qconfig(backend)))
        self.assertEqual(str(instance.layer.weight.device), str(torch.device(device)))
        with FakeTensorMode():
            fake_instance = load_graph_class_from_source(source, "native_qat_fake.py")()
            self.assertEqual(type(fake_instance.layer), type(instance.layer))
            self.assertEqual(str(fake_instance.layer.weight.device), str(torch.device(device)))
        x = torch.ones((2, 2, *((2,) * dim)) if dim else (2, 2), device=device)
        self.assertEqual(instance(x).shape, (2, 3, *((2,) * dim)) if dim else (2, 3))



class TestSparseAliasInputs(TestCase):
    @dtypes(torch.uint16, torch.uint32, torch.uint64, torch.int64)
    @parametrize("layout", ["sparse", "tiled"])
    def test_sparse_aliases_preserve_unsigned_values(self, device, dtype, layout):
        from full_graph_harness import make_inputs_from_full_graph_specs

        specs = [
            {"kind": "tensor", "name": f"x{i}", "shape": [3], "stride": [stride],
             "dtype": str(dtype).removeprefix("torch."), "device": device, "alias_group": 0,
             "storage_offset": offset, "gen": {"kind": "constant", "value": i}}
            for i, (stride, offset) in enumerate([(2, 0), (3, 10)])
        ]
        if layout == "tiled":
            for i, spec in enumerate(specs):
                spec.update(shape=[3, 3], stride=[6, 1], storage_offset=i * 3)
        inputs = make_inputs_from_full_graph_specs(specs, default_device=device)
        self.assertEqual(inputs[0].untyped_storage().data_ptr(),
                         inputs[1].untyped_storage().data_ptr())
        for i, tensor in enumerate(inputs):
            self.assertEqual(tensor, torch.full(specs[i]["shape"], i, dtype=dtype, device=device))
            self.assertEqual(tensor.stride(), tuple(specs[i]["stride"]))
            self.assertEqual(tensor.storage_offset(), specs[i]["storage_offset"])


    @dtypes(torch.int64)
    def test_tiled_overlaps_intersect_only_shared_columns(self, device, dtype):
        from full_graph_harness import make_inputs_from_full_graph_specs

        specs = [
            {"kind": "tensor", "name": f"x{i}", "shape": [3, 3], "stride": [8, 1],
             "dtype": "int64", "device": device, "alias_group": 0,
             "storage_offset": i * 2, "gen": {"kind": "index", "low": low, "high": high}}
            for i, (low, high) in enumerate([(0, 2), (0, 4), (2, 4)])
        ]
        a, b, c = make_inputs_from_full_graph_specs(specs, default_device=device)
        self.assertEqual(a[:, 2], b[:, 0])
        self.assertEqual(b[:, 2], c[:, 0])
        self.assertTrue(bool(((a >= 0) & (a < 2)).all()))
        self.assertTrue(bool(((b >= 0) & (b < 4)).all()))
        self.assertTrue(bool(((c >= 2) & (c < 4)).all()))

    @dtypes(torch.int64)
    def test_segmented_permutations_keep_one_logical_order(self, device, dtype):
        from full_graph_harness import make_inputs_from_full_graph_specs

        specs = [
            {"kind": "tensor", "name": "x", "shape": [5], "stride": [1],
             "storage_offset": 6, "dtype": "int64", "device": device,
             "alias_group": 0, "gen": {"kind": "permutation"}},
            {"kind": "tensor", "name": "y", "shape": [2, 2], "stride": [8, 1],
             "storage_offset": 20, "dtype": "int64", "device": device,
             "alias_group": 0, "gen": {"kind": "permutation"}},
        ]
        x, y = make_inputs_from_full_graph_specs(specs, default_device=device)
        self.assertEqual(x.sort().values, torch.arange(5, device=device))
        self.assertEqual(y.flatten().sort().values, torch.arange(4, device=device))

    def test_complex_alias_enumeration_is_bounded(self, device):
        from full_graph_harness import make_inputs_from_full_graph_specs
        from roundtrip_validation import fake_tensor_ctx

        specs = [
            {"kind": "tensor", "name": f"x{i}", "shape": [1_000_000, 1_000_000],
             "stride": [2, 3], "dtype": "int64", "device": device,
             "alias_group": 0, "storage_offset": i, "gen": {"kind": "constant", "value": i}}
            for i in range(2)
        ]
        with fake_tensor_ctx(), self.assertRaisesRegex(ValueError, "complex aliased layouts.*unsupported"):
            make_inputs_from_full_graph_specs(specs, default_device=device)


instantiate_device_type_tests(TestNativeLeafModules, globals(), only_for=("cpu", "cuda"))
instantiate_device_type_tests(TestSparseAliasInputs, globals(), only_for=("cpu", "cuda"))

if __name__ == "__main__":
    run_tests()
