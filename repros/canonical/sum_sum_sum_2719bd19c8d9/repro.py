"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_qwen3_qk_norm_rope_h32_kv4_d128_train
Pattern hash: 2719bd19c8d9
Shape hash: 625436a7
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
    def forward(self, arg0_1: "bf16[16384, 4, 128]", arg1_1: "bf16[16384, 32, 128]", arg2_1: "f32[16384, 1, 256]", arg3_1: "bf16[128]", arg4_1: "bf16[16384, 4, 128]", arg5_1: "f32[16384, 4, 1]", arg6_1: "bf16[128]", arg7_1: "bf16[16384, 32, 128]", arg8_1: "f32[16384, 32, 1]", arg9_1: "bf16[16384, 4, 128]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 4, 128]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        convert_element_type_1: "f32[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32);  arg1_1 = None
        split = torch.ops.aten.split.Tensor(arg2_1, 128, -1);  arg2_1 = None
        getitem: "f32[16384, 1, 128]" = split[0]
        getitem_1: "f32[16384, 1, 128]" = split[1];  split = None
        mul: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, getitem_1)
        slice_1: "f32[16384, 4, 64]" = torch.ops.aten.slice.Tensor(mul, 2, 0, 64)
        slice_2: "f32[16384, 4, 64]" = torch.ops.aten.slice.Tensor(mul, 2, 64, 128);  mul = None
        neg: "f32[16384, 4, 64]" = torch.ops.aten.neg.default(slice_1);  slice_1 = None
        cat: "f32[16384, 4, 128]" = torch.ops.aten.cat.default([slice_2, neg], 2);  slice_2 = neg = None
        convert_element_type_2: "bf16[16384, 4, 128]" = torch.ops.prims.convert_element_type.default(cat, torch.bfloat16);  cat = None
        mul_1: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, getitem);  convert_element_type = None
        convert_element_type_3: "bf16[16384, 4, 128]" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        add: "bf16[16384, 4, 128]" = torch.ops.aten.add.Tensor(convert_element_type_2, convert_element_type_3);  convert_element_type_2 = convert_element_type_3 = None
        mul_2: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_1, getitem_1);  getitem_1 = None
        slice_3: "f32[16384, 32, 64]" = torch.ops.aten.slice.Tensor(mul_2, 2, 0, 64)
        slice_4: "f32[16384, 32, 64]" = torch.ops.aten.slice.Tensor(mul_2, 2, 64, 128);  mul_2 = None
        neg_1: "f32[16384, 32, 64]" = torch.ops.aten.neg.default(slice_3);  slice_3 = None
        cat_1: "f32[16384, 32, 128]" = torch.ops.aten.cat.default([slice_4, neg_1], 2);  slice_4 = neg_1 = None
        convert_element_type_4: "bf16[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(cat_1, torch.bfloat16);  cat_1 = None
        mul_3: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_1, getitem);  convert_element_type_1 = getitem = None
        convert_element_type_5: "bf16[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        add_1: "bf16[16384, 32, 128]" = torch.ops.aten.add.Tensor(convert_element_type_4, convert_element_type_5);  convert_element_type_4 = convert_element_type_5 = None
        convert_element_type_6: "f32[16384, 4, 128]" = torch.ops.prims.convert_element_type.default(add, torch.float32);  add = None
        convert_element_type_7: "f32[128]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        mul_4: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_6, convert_element_type_7);  convert_element_type_7 = None
        convert_element_type_8: "f32[16384, 4, 128]" = torch.ops.prims.convert_element_type.default(arg4_1, torch.float32);  arg4_1 = None
        mul_5: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_8, arg5_1);  convert_element_type_8 = None
        mul_6: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(mul_5, mul_4)
        sum_1: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_6, [2], True);  mul_6 = None
        div: "f32[16384, 4, 128]" = torch.ops.aten.div.Tensor(mul_5, 128)
        mul_7: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub: "f32[16384, 4, 128]" = torch.ops.aten.sub.Tensor(mul_4, mul_7);  mul_4 = mul_7 = None
        mul_8: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(sub, arg5_1);  sub = arg5_1 = None
        mul_9: "f32[16384, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_6, mul_5);  convert_element_type_6 = mul_5 = None
        sum_2: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_9, [0, 1]);  mul_9 = None
        convert_element_type_9: "bf16[16384, 4, 128]" = torch.ops.prims.convert_element_type.default(mul_8, torch.bfloat16);  mul_8 = None
        convert_element_type_10: "bf16[128]" = torch.ops.prims.convert_element_type.default(sum_2, torch.bfloat16);  sum_2 = None
        convert_element_type_11: "f32[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(add_1, torch.float32);  add_1 = None
        convert_element_type_12: "f32[128]" = torch.ops.prims.convert_element_type.default(arg6_1, torch.float32);  arg6_1 = None
        mul_10: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_11, convert_element_type_12);  convert_element_type_12 = None
        convert_element_type_13: "f32[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(arg7_1, torch.float32);  arg7_1 = None
        mul_11: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_13, arg8_1);  convert_element_type_13 = None
        mul_12: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(mul_11, mul_10)
        sum_3: "f32[16384, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_12, [2], True);  mul_12 = None
        div_1: "f32[16384, 32, 128]" = torch.ops.aten.div.Tensor(mul_11, 128)
        mul_13: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(div_1, sum_3);  div_1 = sum_3 = None
        sub_1: "f32[16384, 32, 128]" = torch.ops.aten.sub.Tensor(mul_10, mul_13);  mul_10 = mul_13 = None
        mul_14: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(sub_1, arg8_1);  sub_1 = arg8_1 = None
        mul_15: "f32[16384, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_11, mul_11);  convert_element_type_11 = mul_11 = None
        sum_4: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_15, [0, 1]);  mul_15 = None
        convert_element_type_14: "bf16[16384, 32, 128]" = torch.ops.prims.convert_element_type.default(mul_14, torch.bfloat16);  mul_14 = None
        convert_element_type_15: "bf16[128]" = torch.ops.prims.convert_element_type.default(sum_4, torch.bfloat16);  sum_4 = None
        view: "bf16[16384, 4, 1, 128]" = torch.ops.aten.view.default(arg9_1, _shape_param_0);  arg9_1 = _shape_param_0 = None
        view_1: "bf16[16384, 4, 1, 128]" = torch.ops.aten.view.default(convert_element_type_9, _shape_param_1);  convert_element_type_9 = _shape_param_1 = None
        view_2: "bf16[16384, 4, 8, 128]" = torch.ops.aten.view.default(convert_element_type_14, _shape_param_2);  convert_element_type_14 = _shape_param_2 = None
        cat_2: "bf16[16384, 4, 10, 128]" = torch.ops.aten.cat.default([view_2, view_1, view], 2);  view_2 = view_1 = view = None
        view_3: "bf16[16384, 5120]" = torch.ops.aten.view.default(cat_2, _shape_param_3);  cat_2 = _shape_param_3 = None
        return (convert_element_type_10, convert_element_type_15, view_3)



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
