"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_deepseek_v4_q_norm_partial_rope_h64_d512_train
Pattern hash: 4d3820b65501
Shape hash: 14e288d5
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
    def forward(self, arg0_1: "bf16[16384, 64, 512]", arg1_1: "f32[16384, 1, 32]", arg2_1: "f32[16384, 1, 32]", arg3_1: "bf16[16384, 64, 512]", arg4_1: "bf16[16384, 64, 1]", _shape_param_0, _shape_param_1, _shape_param_2):
        # No stacktrace found for following nodes
        slice_1: "bf16[16384, 64, 448]" = torch.ops.aten.slice.Tensor(arg0_1, 2, 0, 448)
        slice_2: "bf16[16384, 64, 64]" = torch.ops.aten.slice.Tensor(arg0_1, 2, 448, 512);  arg0_1 = None
        convert_element_type: "f32[16384, 64, 64]" = torch.ops.prims.convert_element_type.default(slice_2, torch.float32);  slice_2 = None
        view: "f32[16384, 64, 32, 2]" = torch.ops.aten.view.default(convert_element_type, _shape_param_0);  convert_element_type = _shape_param_0 = None
        select: "f32[16384, 64, 32]" = torch.ops.aten.select.int(view, -1, 0)
        select_1: "f32[16384, 64, 32]" = torch.ops.aten.select.int(view, -1, 1);  view = None
        mul: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(select_1, arg1_1)
        mul_1: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(select_1, arg2_1);  select_1 = None
        neg: "f32[16384, 64, 32]" = torch.ops.aten.neg.default(select)
        mul_2: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(neg, arg2_1);  neg = arg2_1 = None
        add: "f32[16384, 64, 32]" = torch.ops.aten.add.Tensor(mul, mul_2);  mul = mul_2 = None
        mul_3: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(select, arg1_1);  select = arg1_1 = None
        add_1: "f32[16384, 64, 32]" = torch.ops.aten.add.Tensor(mul_1, mul_3);  mul_1 = mul_3 = None
        unsqueeze: "f32[16384, 64, 32, 1]" = torch.ops.aten.unsqueeze.default(add_1, 3);  add_1 = None
        unsqueeze_1: "f32[16384, 64, 32, 1]" = torch.ops.aten.unsqueeze.default(add, 3);  add = None
        cat: "f32[16384, 64, 32, 2]" = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None
        view_1: "f32[16384, 64, 64]" = torch.ops.aten.view.default(cat, _shape_param_1);  cat = _shape_param_1 = None
        convert_element_type_1: "bf16[16384, 64, 64]" = torch.ops.prims.convert_element_type.default(view_1, torch.bfloat16);  view_1 = None
        cat_1: "bf16[16384, 64, 512]" = torch.ops.aten.cat.default([slice_1, convert_element_type_1], 2);  slice_1 = convert_element_type_1 = None
        mul_4: "bf16[16384, 64, 512]" = torch.ops.aten.mul.Tensor(cat_1, arg3_1)
        mul_5: "bf16[16384, 64, 512]" = torch.ops.aten.mul.Tensor(cat_1, arg4_1);  cat_1 = None
        sum_1: "bf16[16384, 64, 1]" = torch.ops.aten.sum.dim_IntList(mul_4, [2], True);  mul_4 = None
        mul_6: "bf16[16384, 64, 1]" = torch.ops.aten.mul.Scalar(sum_1, -0.5);  sum_1 = None
        pow_1: "bf16[16384, 64, 1]" = torch.ops.aten.pow.Tensor_Scalar(arg4_1, 3);  arg4_1 = None
        mul_7: "bf16[16384, 64, 1]" = torch.ops.aten.mul.Tensor(mul_6, pow_1);  mul_6 = pow_1 = None
        div: "bf16[16384, 64, 1]" = torch.ops.aten.div.Scalar(mul_7, 512);  mul_7 = None
        expand: "bf16[16384, 64, 512]" = torch.ops.aten.expand.default(div, _shape_param_2);  div = _shape_param_2 = None
        pow_2: "bf16[16384, 64, 512]" = torch.ops.aten.pow.Tensor_Scalar(arg3_1, 1.0);  arg3_1 = None
        mul_8: "bf16[16384, 64, 512]" = torch.ops.aten.mul.Scalar(pow_2, 2.0);  pow_2 = None
        mul_9: "bf16[16384, 64, 512]" = torch.ops.aten.mul.Tensor(expand, mul_8);  expand = mul_8 = None
        add_2: "bf16[16384, 64, 512]" = torch.ops.aten.add.Tensor(mul_5, mul_9);  mul_5 = mul_9 = None
        return add_2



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
