"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_muse_spark_qk_norm_pair_rope_h128_kv16_d64_train
Pattern hash: 4c28cc8f6fad
Shape hash: ba4707c5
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
    def forward(self, arg0_1: "bf16[16384, 16, 64]", arg1_1: "f32[16384, 1, 32]", arg2_1: "f32[16384, 1, 32]", arg3_1: "bf16[16384, 128, 64]", arg4_1: "bf16[16384, 16, 64]", arg5_1: "f32[16384, 16, 1]", arg6_1: "bf16[16384, 128, 64]", arg7_1: "f32[16384, 128, 1]", arg8_1: "bf16[16384, 16, 64]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3):
        # No stacktrace found for following nodes
        view: "i32[16384, 16, 32]" = torch.ops.aten.view.dtype(arg0_1, torch.int32);  arg0_1 = None
        alias: "i32[16384, 16, 32]" = torch.ops.aten.alias.default(view);  view = None
        bitwise_left_shift: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(alias, 16)
        view_1: "f32[16384, 16, 32]" = torch.ops.aten.view.dtype(bitwise_left_shift, torch.float32);  bitwise_left_shift = None
        alias_1: "f32[16384, 16, 32]" = torch.ops.aten.alias.default(view_1);  view_1 = None
        bitwise_and: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_and.Scalar(alias, -65536);  alias = None
        view_2: "f32[16384, 16, 32]" = torch.ops.aten.view.dtype(bitwise_and, torch.float32);  bitwise_and = None
        alias_2: "f32[16384, 16, 32]" = torch.ops.aten.alias.default(view_2);  view_2 = None
        mul: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_1, arg1_1)
        neg: "f32[16384, 1, 32]" = torch.ops.aten.neg.default(arg2_1);  arg2_1 = None
        mul_1: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_2, neg)
        sub: "f32[16384, 16, 32]" = torch.ops.aten.sub.Tensor(mul, mul_1);  mul = mul_1 = None
        convert_element_type: "bf16[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(sub, torch.bfloat16);  sub = None
        mul_2: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_1, neg);  alias_1 = None
        mul_3: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_2, arg1_1);  alias_2 = None
        add: "f32[16384, 16, 32]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        convert_element_type_1: "bf16[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        view_3: "i16[16384, 16, 32]" = torch.ops.aten.view.dtype(convert_element_type, torch.int16);  convert_element_type = None
        alias_3: "i16[16384, 16, 32]" = torch.ops.aten.alias.default(view_3);  view_3 = None
        convert_element_type_2: "i32[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(alias_3, torch.int32);  alias_3 = None
        bitwise_and_1: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_2, 65535);  convert_element_type_2 = None
        view_4: "i16[16384, 16, 32]" = torch.ops.aten.view.dtype(convert_element_type_1, torch.int16);  convert_element_type_1 = None
        alias_4: "i16[16384, 16, 32]" = torch.ops.aten.alias.default(view_4);  view_4 = None
        convert_element_type_3: "i32[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(alias_4, torch.int32);  alias_4 = None
        bitwise_left_shift_1: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_3, 16);  convert_element_type_3 = None
        bitwise_or: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_1, bitwise_left_shift_1);  bitwise_and_1 = bitwise_left_shift_1 = None
        view_5: "bf16[16384, 16, 64]" = torch.ops.aten.view.dtype(bitwise_or, torch.bfloat16);  bitwise_or = None
        alias_5: "bf16[16384, 16, 64]" = torch.ops.aten.alias.default(view_5);  view_5 = None
        view_6: "i32[16384, 128, 32]" = torch.ops.aten.view.dtype(arg3_1, torch.int32);  arg3_1 = None
        alias_6: "i32[16384, 128, 32]" = torch.ops.aten.alias.default(view_6);  view_6 = None
        bitwise_left_shift_2: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(alias_6, 16)
        view_7: "f32[16384, 128, 32]" = torch.ops.aten.view.dtype(bitwise_left_shift_2, torch.float32);  bitwise_left_shift_2 = None
        alias_7: "f32[16384, 128, 32]" = torch.ops.aten.alias.default(view_7);  view_7 = None
        bitwise_and_2: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_and.Scalar(alias_6, -65536);  alias_6 = None
        view_8: "f32[16384, 128, 32]" = torch.ops.aten.view.dtype(bitwise_and_2, torch.float32);  bitwise_and_2 = None
        alias_8: "f32[16384, 128, 32]" = torch.ops.aten.alias.default(view_8);  view_8 = None
        mul_4: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_7, arg1_1)
        mul_5: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_8, neg)
        sub_1: "f32[16384, 128, 32]" = torch.ops.aten.sub.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        convert_element_type_4: "bf16[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(sub_1, torch.bfloat16);  sub_1 = None
        mul_6: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_7, neg);  alias_7 = neg = None
        mul_7: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_8, arg1_1);  alias_8 = arg1_1 = None
        add_1: "f32[16384, 128, 32]" = torch.ops.aten.add.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
        convert_element_type_5: "bf16[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        view_9: "i16[16384, 128, 32]" = torch.ops.aten.view.dtype(convert_element_type_4, torch.int16);  convert_element_type_4 = None
        alias_9: "i16[16384, 128, 32]" = torch.ops.aten.alias.default(view_9);  view_9 = None
        convert_element_type_6: "i32[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(alias_9, torch.int32);  alias_9 = None
        bitwise_and_3: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_6, 65535);  convert_element_type_6 = None
        view_10: "i16[16384, 128, 32]" = torch.ops.aten.view.dtype(convert_element_type_5, torch.int16);  convert_element_type_5 = None
        alias_10: "i16[16384, 128, 32]" = torch.ops.aten.alias.default(view_10);  view_10 = None
        convert_element_type_7: "i32[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(alias_10, torch.int32);  alias_10 = None
        bitwise_left_shift_3: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_7, 16);  convert_element_type_7 = None
        bitwise_or_1: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_3, bitwise_left_shift_3);  bitwise_and_3 = bitwise_left_shift_3 = None
        view_11: "bf16[16384, 128, 64]" = torch.ops.aten.view.dtype(bitwise_or_1, torch.bfloat16);  bitwise_or_1 = None
        alias_11: "bf16[16384, 128, 64]" = torch.ops.aten.alias.default(view_11);  view_11 = None
        convert_element_type_8: "f32[16384, 16, 64]" = torch.ops.prims.convert_element_type.default(alias_5, torch.float32);  alias_5 = None
        convert_element_type_9: "f32[16384, 16, 64]" = torch.ops.prims.convert_element_type.default(arg4_1, torch.float32);  arg4_1 = None
        mul_8: "f32[16384, 16, 64]" = torch.ops.aten.mul.Tensor(convert_element_type_9, arg5_1);  convert_element_type_9 = None
        mul_9: "f32[16384, 16, 64]" = torch.ops.aten.mul.Tensor(mul_8, convert_element_type_8)
        sum_1: "f32[16384, 16, 1]" = torch.ops.aten.sum.dim_IntList(mul_9, [2], True);  mul_9 = None
        div: "f32[16384, 16, 64]" = torch.ops.aten.div.Tensor(mul_8, 64);  mul_8 = None
        mul_10: "f32[16384, 16, 64]" = torch.ops.aten.mul.Tensor(div, sum_1);  div = sum_1 = None
        sub_2: "f32[16384, 16, 64]" = torch.ops.aten.sub.Tensor(convert_element_type_8, mul_10);  convert_element_type_8 = mul_10 = None
        mul_11: "f32[16384, 16, 64]" = torch.ops.aten.mul.Tensor(sub_2, arg5_1);  sub_2 = arg5_1 = None
        convert_element_type_10: "bf16[16384, 16, 64]" = torch.ops.prims.convert_element_type.default(mul_11, torch.bfloat16);  mul_11 = None
        mul_12: "bf16[16384, 128, 64]" = torch.ops.aten.mul.Tensor(alias_11, 5.4730064863875);  alias_11 = None
        convert_element_type_11: "f32[16384, 128, 64]" = torch.ops.prims.convert_element_type.default(mul_12, torch.float32);  mul_12 = None
        convert_element_type_12: "f32[16384, 128, 64]" = torch.ops.prims.convert_element_type.default(arg6_1, torch.float32);  arg6_1 = None
        mul_13: "f32[16384, 128, 64]" = torch.ops.aten.mul.Tensor(convert_element_type_12, arg7_1);  convert_element_type_12 = None
        mul_14: "f32[16384, 128, 64]" = torch.ops.aten.mul.Tensor(mul_13, convert_element_type_11)
        sum_2: "f32[16384, 128, 1]" = torch.ops.aten.sum.dim_IntList(mul_14, [2], True);  mul_14 = None
        div_1: "f32[16384, 128, 64]" = torch.ops.aten.div.Tensor(mul_13, 64);  mul_13 = None
        mul_15: "f32[16384, 128, 64]" = torch.ops.aten.mul.Tensor(div_1, sum_2);  div_1 = sum_2 = None
        sub_3: "f32[16384, 128, 64]" = torch.ops.aten.sub.Tensor(convert_element_type_11, mul_15);  convert_element_type_11 = mul_15 = None
        mul_16: "f32[16384, 128, 64]" = torch.ops.aten.mul.Tensor(sub_3, arg7_1);  sub_3 = arg7_1 = None
        convert_element_type_13: "bf16[16384, 128, 64]" = torch.ops.prims.convert_element_type.default(mul_16, torch.bfloat16);  mul_16 = None
        view_12: "bf16[16384, 16, 1, 64]" = torch.ops.aten.view.default(arg8_1, _shape_param_0);  arg8_1 = _shape_param_0 = None
        view_13: "bf16[16384, 16, 1, 64]" = torch.ops.aten.view.default(convert_element_type_10, _shape_param_1);  convert_element_type_10 = _shape_param_1 = None
        view_14: "bf16[16384, 16, 8, 64]" = torch.ops.aten.view.default(convert_element_type_13, _shape_param_2);  convert_element_type_13 = _shape_param_2 = None
        cat: "bf16[16384, 16, 10, 64]" = torch.ops.aten.cat.default([view_14, view_13, view_12], 2);  view_14 = view_13 = view_12 = None
        view_15: "bf16[16384, 10240]" = torch.ops.aten.view.default(cat, _shape_param_3);  cat = _shape_param_3 = None
        return view_15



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
