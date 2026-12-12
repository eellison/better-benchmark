"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_flash_next_ple_gate_s4_d2560_train
Pattern hash: 5f2785346360
Shape hash: 0fd58ec5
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
    def forward(self, arg0_1: "bf16[16384, 10240]", arg1_1: "bf16[16384, 10240]", arg2_1: "f32[16384, 4, 1]", arg3_1: "bf16[10240]", arg4_1: "bf16[16384, 10240]", arg5_1: "bf16[16384, 4]", arg6_1: "bf16[16384, 2560]", arg7_1: "bf16[16384, 10240]", arg8_1: "f32[16384, 4, 1]", arg9_1: "bf16[10240]", arg10_1: "bf16[16384, 10240]", arg11_1: "f32[16384, 4, 1]", arg12_1: "bf16[10240]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5, _shape_param_6, _shape_param_7, _shape_param_8, _shape_param_9, _shape_param_10, _shape_param_11, _shape_param_12, _shape_param_13, _shape_param_14, _shape_param_15, _shape_param_16, _shape_param_17, _shape_param_18, _shape_param_19, _shape_param_20):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        view: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(arg1_1, _shape_param_0);  arg1_1 = _shape_param_0 = None
        convert_element_type_1: "f32[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        mul: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(convert_element_type_1, arg2_1);  convert_element_type_1 = None
        view_1: "f32[16384, 10240]" = torch.ops.aten.view.default(mul, _shape_param_1);  _shape_param_1 = None
        mul_1: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type, view_1);  view_1 = None
        convert_element_type_2: "f32[10240]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        add: "f32[10240]" = torch.ops.aten.add.Tensor(convert_element_type_2, 1);  convert_element_type_2 = None
        mul_2: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type, add);  convert_element_type = add = None
        sum_1: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_1, [0], True);  mul_1 = None
        view_2: "f32[10240]" = torch.ops.aten.view.default(sum_1, _shape_param_2);  sum_1 = _shape_param_2 = None
        convert_element_type_3: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view_2, torch.bfloat16);  view_2 = None
        view_3: "f32[16384, 4, 2560]" = torch.ops.aten.view.default(mul_2, _shape_param_3);  mul_2 = _shape_param_3 = None
        mul_3: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(mul, view_3)
        sum_2: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_3, [2], True);  mul_3 = None
        div: "f32[16384, 4, 2560]" = torch.ops.aten.div.Tensor(mul, 2560);  mul = None
        mul_4: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(div, sum_2);  div = sum_2 = None
        sub: "f32[16384, 4, 2560]" = torch.ops.aten.sub.Tensor(view_3, mul_4);  view_3 = mul_4 = None
        mul_5: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(sub, arg2_1);  sub = arg2_1 = None
        convert_element_type_4: "bf16[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(mul_5, torch.bfloat16);  mul_5 = None
        view_4: "bf16[16384, 10240]" = torch.ops.aten.view.default(convert_element_type_4, _shape_param_4);  convert_element_type_4 = _shape_param_4 = None
        add_1: "bf16[16384, 10240]" = torch.ops.aten.add.Tensor(arg4_1, view_4);  arg4_1 = view_4 = None
        view_5: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(add_1, _shape_param_5);  add_1 = _shape_param_5 = None
        abs_1: "bf16[16384, 4]" = torch.ops.aten.abs.default(arg5_1)
        clamp_min: "bf16[16384, 4]" = torch.ops.aten.clamp_min.default(abs_1, 1e-06)
        sqrt: "bf16[16384, 4]" = torch.ops.aten.sqrt.default(clamp_min);  clamp_min = None
        sign: "bf16[16384, 4]" = torch.ops.aten.sign.default(arg5_1)
        mul_6: "bf16[16384, 4]" = torch.ops.aten.mul.Tensor(sqrt, sign)
        sigmoid: "bf16[16384, 4]" = torch.ops.aten.sigmoid.default(mul_6);  mul_6 = None
        unsqueeze: "bf16[16384, 4, 1]" = torch.ops.aten.unsqueeze.default(sigmoid, -1)
        mul_7: "bf16[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(view_5, unsqueeze);  unsqueeze = None
        unsqueeze_1: "bf16[16384, 1, 2560]" = torch.ops.aten.unsqueeze.default(arg6_1, -2);  arg6_1 = None
        mul_8: "bf16[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(view_5, unsqueeze_1);  view_5 = unsqueeze_1 = None
        sum_3: "bf16[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_8, [2], True);  mul_8 = None
        sum_4: "bf16[16384, 1, 2560]" = torch.ops.aten.sum.dim_IntList(mul_7, [1], True);  mul_7 = None
        squeeze: "bf16[16384, 2560]" = torch.ops.aten.squeeze.dim(sum_4, -2);  sum_4 = None
        squeeze_1: "bf16[16384, 4]" = torch.ops.aten.squeeze.dim(sum_3, -1);  sum_3 = None
        convert_element_type_5: "f32[16384, 4]" = torch.ops.prims.convert_element_type.default(squeeze_1, torch.float32);  squeeze_1 = None
        convert_element_type_6: "f32[16384, 4]" = torch.ops.prims.convert_element_type.default(sigmoid, torch.float32);  sigmoid = None
        sub_1: "f32[16384, 4]" = torch.ops.aten.sub.Tensor(1, convert_element_type_6)
        mul_9: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(convert_element_type_6, sub_1);  convert_element_type_6 = sub_1 = None
        mul_10: "f32[16384, 4]" = torch.ops.aten.mul.Tensor(convert_element_type_5, mul_9);  convert_element_type_5 = mul_9 = None
        convert_element_type_7: "bf16[16384, 4]" = torch.ops.prims.convert_element_type.default(mul_10, torch.bfloat16);  mul_10 = None
        mul_11: "bf16[16384, 4]" = torch.ops.aten.mul.Tensor(convert_element_type_7, sign);  convert_element_type_7 = sign = None
        mul_12: "bf16[16384, 4]" = torch.ops.aten.mul.Scalar(sqrt, 2);  sqrt = None
        div_1: "bf16[16384, 4]" = torch.ops.aten.div.Tensor(mul_11, mul_12);  mul_11 = mul_12 = None
        gt: "b8[16384, 4]" = torch.ops.aten.gt.Scalar(abs_1, 1e-06);  abs_1 = None
        full: "bf16[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.bfloat16, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "bf16[16384, 4]" = torch.ops.aten.where.self(gt, div_1, full);  gt = div_1 = full = None
        convert_element_type_8: "f32[16384, 4]" = torch.ops.prims.convert_element_type.default(arg5_1, torch.float32);  arg5_1 = None
        sign_1: "f32[16384, 4]" = torch.ops.aten.sign.default(convert_element_type_8);  convert_element_type_8 = None
        convert_element_type_9: "bf16[16384, 4]" = torch.ops.prims.convert_element_type.default(sign_1, torch.bfloat16);  sign_1 = None
        mul_13: "bf16[16384, 4]" = torch.ops.aten.mul.Tensor(where, convert_element_type_9);  where = convert_element_type_9 = None
        mul_14: "bf16[16384, 4]" = torch.ops.aten.mul.Tensor(mul_13, 0.01976423537605237);  mul_13 = None
        unsqueeze_2: "bf16[16384, 4, 1]" = torch.ops.aten.unsqueeze.default(mul_14, -1);  mul_14 = None
        expand: "bf16[16384, 4, 2560]" = torch.ops.aten.expand.default(unsqueeze_2, _shape_param_6);  unsqueeze_2 = _shape_param_6 = None
        view_6: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(arg7_1, _shape_param_7);  arg7_1 = _shape_param_7 = None
        convert_element_type_10: "f32[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(view_6, torch.float32);  view_6 = None
        mul_15: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(convert_element_type_10, arg8_1);  convert_element_type_10 = None
        view_7: "f32[16384, 10240]" = torch.ops.aten.view.default(mul_15, _shape_param_8);  _shape_param_8 = None
        convert_element_type_11: "f32[10240]" = torch.ops.prims.convert_element_type.default(arg9_1, torch.float32);  arg9_1 = None
        add_2: "f32[10240]" = torch.ops.aten.add.Tensor(convert_element_type_11, 1);  convert_element_type_11 = None
        mul_16: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(view_7, add_2)
        convert_element_type_12: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_16, torch.bfloat16);  mul_16 = None
        view_8: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(convert_element_type_12, _shape_param_9);  convert_element_type_12 = _shape_param_9 = None
        mul_17: "bf16[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(expand, view_8);  view_8 = None
        view_9: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(arg10_1, _shape_param_10);  arg10_1 = _shape_param_10 = None
        convert_element_type_13: "f32[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(view_9, torch.float32);  view_9 = None
        mul_18: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(convert_element_type_13, arg11_1);  convert_element_type_13 = None
        view_10: "f32[16384, 10240]" = torch.ops.aten.view.default(mul_18, _shape_param_11);  _shape_param_11 = None
        convert_element_type_14: "f32[10240]" = torch.ops.prims.convert_element_type.default(arg12_1, torch.float32);  arg12_1 = None
        add_3: "f32[10240]" = torch.ops.aten.add.Tensor(convert_element_type_14, 1);  convert_element_type_14 = None
        mul_19: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(view_10, add_3)
        convert_element_type_15: "bf16[16384, 10240]" = torch.ops.prims.convert_element_type.default(mul_19, torch.bfloat16);  mul_19 = None
        view_11: "bf16[16384, 4, 2560]" = torch.ops.aten.view.default(convert_element_type_15, _shape_param_12);  convert_element_type_15 = _shape_param_12 = None
        mul_20: "bf16[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(expand, view_11);  expand = view_11 = None
        view_12: "bf16[16384, 10240]" = torch.ops.aten.view.default(mul_17, _shape_param_13);  mul_17 = _shape_param_13 = None
        convert_element_type_16: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(view_12, torch.float32);  view_12 = None
        mul_21: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_16, view_10);  view_10 = None
        mul_22: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_16, add_3);  convert_element_type_16 = add_3 = None
        sum_5: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_21, [0], True);  mul_21 = None
        view_13: "f32[10240]" = torch.ops.aten.view.default(sum_5, _shape_param_14);  sum_5 = _shape_param_14 = None
        convert_element_type_17: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view_13, torch.bfloat16);  view_13 = None
        view_14: "f32[16384, 4, 2560]" = torch.ops.aten.view.default(mul_22, _shape_param_15);  mul_22 = _shape_param_15 = None
        mul_23: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(mul_18, view_14)
        sum_6: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_23, [2], True);  mul_23 = None
        div_2: "f32[16384, 4, 2560]" = torch.ops.aten.div.Tensor(mul_18, 2560);  mul_18 = None
        mul_24: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(div_2, sum_6);  div_2 = sum_6 = None
        sub_2: "f32[16384, 4, 2560]" = torch.ops.aten.sub.Tensor(view_14, mul_24);  view_14 = mul_24 = None
        mul_25: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(sub_2, arg11_1);  sub_2 = arg11_1 = None
        convert_element_type_18: "bf16[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(mul_25, torch.bfloat16);  mul_25 = None
        view_15: "bf16[16384, 10240]" = torch.ops.aten.view.default(convert_element_type_18, _shape_param_16);  convert_element_type_18 = _shape_param_16 = None
        view_16: "bf16[16384, 10240]" = torch.ops.aten.view.default(mul_20, _shape_param_17);  mul_20 = _shape_param_17 = None
        convert_element_type_19: "f32[16384, 10240]" = torch.ops.prims.convert_element_type.default(view_16, torch.float32);  view_16 = None
        mul_26: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_19, view_7);  view_7 = None
        mul_27: "f32[16384, 10240]" = torch.ops.aten.mul.Tensor(convert_element_type_19, add_2);  convert_element_type_19 = add_2 = None
        sum_7: "f32[1, 10240]" = torch.ops.aten.sum.dim_IntList(mul_26, [0], True);  mul_26 = None
        view_17: "f32[10240]" = torch.ops.aten.view.default(sum_7, _shape_param_18);  sum_7 = _shape_param_18 = None
        convert_element_type_20: "bf16[10240]" = torch.ops.prims.convert_element_type.default(view_17, torch.bfloat16);  view_17 = None
        view_18: "f32[16384, 4, 2560]" = torch.ops.aten.view.default(mul_27, _shape_param_19);  mul_27 = _shape_param_19 = None
        mul_28: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(mul_15, view_18)
        sum_8: "f32[16384, 4, 1]" = torch.ops.aten.sum.dim_IntList(mul_28, [2], True);  mul_28 = None
        div_3: "f32[16384, 4, 2560]" = torch.ops.aten.div.Tensor(mul_15, 2560);  mul_15 = None
        mul_29: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(div_3, sum_8);  div_3 = sum_8 = None
        sub_3: "f32[16384, 4, 2560]" = torch.ops.aten.sub.Tensor(view_18, mul_29);  view_18 = mul_29 = None
        mul_30: "f32[16384, 4, 2560]" = torch.ops.aten.mul.Tensor(sub_3, arg8_1);  sub_3 = arg8_1 = None
        convert_element_type_21: "bf16[16384, 4, 2560]" = torch.ops.prims.convert_element_type.default(mul_30, torch.bfloat16);  mul_30 = None
        view_19: "bf16[16384, 10240]" = torch.ops.aten.view.default(convert_element_type_21, _shape_param_20);  convert_element_type_21 = _shape_param_20 = None
        return (convert_element_type_3, squeeze, convert_element_type_17, view_15, convert_element_type_20, view_19)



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
