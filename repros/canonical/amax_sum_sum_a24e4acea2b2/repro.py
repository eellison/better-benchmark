"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_kimi_k3_residual_sum_dynamic_t_n7_d7168_infer
Pattern hash: a24e4acea2b2
Shape hash: a08bbd56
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
    def forward(self, arg0_1: "f32[16384, 8]", arg1_1: "bf16[16384, 7, 7168]", arg2_1: "bf16[16384, 7168]"):
        # No stacktrace found for following nodes
        amax: "f32[16384, 1]" = torch.ops.aten.amax.default(arg0_1, [-1], True)
        sub: "f32[16384, 8]" = torch.ops.aten.sub.Tensor(arg0_1, amax);  arg0_1 = amax = None
        exp: "f32[16384, 8]" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[16384, 8]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        slice_1: "f32[16384, 7]" = torch.ops.aten.slice.Tensor(div, 1, 0, -1)
        unsqueeze: "f32[16384, 7, 1]" = torch.ops.aten.unsqueeze.default(slice_1, 2);  slice_1 = None
        convert_element_type: "f32[16384, 7, 7168]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32);  arg1_1 = None
        mul: "f32[16384, 7, 7168]" = torch.ops.aten.mul.Tensor(unsqueeze, convert_element_type);  unsqueeze = convert_element_type = None
        sum_2: "f32[16384, 7168]" = torch.ops.aten.sum.dim_IntList(mul, [1]);  mul = None
        slice_2: "f32[16384, 1]" = torch.ops.aten.slice.Tensor(div, 1, -1, 9223372036854775807);  div = None
        convert_element_type_1: "f32[16384, 7168]" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        mul_1: "f32[16384, 7168]" = torch.ops.aten.mul.Tensor(slice_2, convert_element_type_1);  slice_2 = convert_element_type_1 = None
        add: "f32[16384, 7168]" = torch.ops.aten.add.Tensor(sum_2, mul_1);  sum_2 = mul_1 = None
        convert_element_type_2: "bf16[16384, 7168]" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        return convert_element_type_2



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
