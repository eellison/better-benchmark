"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_cross_entropy_v129280_train
Pattern hash: fef08d7d6b5b
Shape hash: 207ba4c3
"""
import sys
from pathlib import Path

import torch
import torch._inductor.inductor_prims  # noqa: F401
from math import inf, nan
from torch import device

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
# Fallback for a repro merged into a scratch root: parents[3] only resolves the
# harness when the canonical root sits INSIDE the repo (repros/canonical/<dir>/).
# Search upward from THIS file's RUNTIME location for the directory holding
# repro_harness.py, rather than baking the generator's absolute path — that path
# is the machine/checkout (often an ephemeral worktree) the repro was captured
# from and may not exist when the repro is later run. The runtime walk finds the
# harness co-located with the repro in its own tree; an in-repo install still
# wins via the parents[3] insert above.
for _harness_root in Path(__file__).resolve().parents:
    if (_harness_root / "repro_harness.py").exists():
        sys.path.append(str(_harness_root))
        break
from repro_harness import benchmark_repro, make_inputs_from_config, load_shape_configs

_repro_version = 3
# Input shapes/strides/dtypes live in the sibling shapes.json (structured,
# one entry per point); forward()'s annotations document the default shapes
# inline. Default inputs = the first shapes.json point.

class Repro(torch.nn.Module):
    def forward(self, arg0_1: "f32[]", arg1_1: "f32[]", arg2_1: "i64[16384]", arg3_1: "bf16[16384, 129280]", arg4_1: "f32[16384, 1]", arg5_1: "f32[16384, 1]", _shape_param_0, _shape_param_1):
        # No stacktrace found for following nodes
        div: "f32[]" = torch.ops.aten.div.Tensor(arg0_1, arg1_1);  arg0_1 = arg1_1 = None
        unsqueeze: "i64[16384, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, 1);  arg2_1 = None
        ne: "b8[16384, 1]" = torch.ops.aten.ne.Scalar(unsqueeze, -100)
        full: "i64[]" = torch.ops.aten.full.default([], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "i64[16384, 1]" = torch.ops.aten.where.self(ne, unsqueeze, full);  unsqueeze = full = None
        iota: "i64[129280]" = torch.ops.prims.iota.default(129280, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        view: "i64[1, 129280]" = torch.ops.aten.view.default(iota, _shape_param_0);  iota = _shape_param_0 = None
        expand: "i64[16384, 129280]" = torch.ops.aten.expand.default(where, _shape_param_1);  where = _shape_param_1 = None
        eq: "b8[16384, 129280]" = torch.ops.aten.eq.Tensor(expand, view);  expand = view = None
        scalar_tensor: "f32[]" = torch.ops.aten.scalar_tensor.default(0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0))
        scalar_tensor_1: "f32[]" = torch.ops.aten.scalar_tensor.default(-1.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0))
        where_1: "f32[16384, 129280]" = torch.ops.aten.where.self(eq, scalar_tensor_1, scalar_tensor);  eq = scalar_tensor_1 = scalar_tensor = None
        full_1: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "f32[16384, 1]" = torch.ops.aten.where.self(ne, div, full_1);  ne = div = full_1 = None
        mul: "f32[16384, 129280]" = torch.ops.aten.mul.Tensor(where_1, where_2);  where_1 = where_2 = None
        convert_element_type: "f32[16384, 129280]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        sub: "f32[16384, 129280]" = torch.ops.aten.sub.Tensor(convert_element_type, arg4_1);  convert_element_type = arg4_1 = None
        sub_1: "f32[16384, 129280]" = torch.ops.aten.sub.Tensor(sub, arg5_1);  sub = arg5_1 = None
        exp: "f32[16384, 129280]" = torch.ops.aten.exp.default(sub_1);  sub_1 = None
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(mul, [1], True)
        mul_1: "f32[16384, 129280]" = torch.ops.aten.mul.Tensor(exp, sum_1);  exp = sum_1 = None
        sub_2: "f32[16384, 129280]" = torch.ops.aten.sub.Tensor(mul, mul_1);  mul = mul_1 = None
        convert_element_type_1: "bf16[16384, 129280]" = torch.ops.prims.convert_element_type.default(sub_2, torch.bfloat16);  sub_2 = None
        return convert_element_type_1



def _default_make_inputs():
    configs = load_shape_configs(__file__)
    if not configs:
        raise RuntimeError(
            "no shapes.json next to this repro — pass an explicit config "
            "via make_inputs(shape_config=...)")
    return make_inputs_from_config(next(iter(configs.values())))


def make_inputs(shape_config=None):
    """Generate inputs for a specific shape config, or default."""
    if shape_config is not None:
        return make_inputs_from_config(shape_config)
    return _default_make_inputs()


if __name__ == "__main__":
    benchmark_repro(__file__, Repro, make_inputs)
