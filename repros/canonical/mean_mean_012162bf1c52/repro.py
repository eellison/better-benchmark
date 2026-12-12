"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_muse_spark_qk_norm_pair_rope_h128_kv16_d64_infer
Pattern hash: 012162bf1c52
Shape hash: 8f132906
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
    def forward(self, arg0_1: "bf16[16384, 10240]", arg1_1: "f32[16384, 1, 32]", arg2_1: "f32[16384, 1, 32]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4):
        # No stacktrace found for following nodes
        view: "bf16[16384, 16, 10, 64]" = torch.ops.aten.view.default(arg0_1, _shape_param_0);  arg0_1 = _shape_param_0 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(view, _shape_param_1, -2);  view = _shape_param_1 = None
        getitem: "bf16[16384, 16, 8, 64]" = split_with_sizes[0]
        getitem_1: "bf16[16384, 16, 1, 64]" = split_with_sizes[1]
        getitem_2: "bf16[16384, 16, 1, 64]" = split_with_sizes[2];  split_with_sizes = None
        clone: "bf16[16384, 16, 8, 64]" = torch.ops.aten.clone.default(getitem, memory_format = torch.contiguous_format);  getitem = None
        view_1: "bf16[16384, 128, 64]" = torch.ops.aten.view.default(clone, _shape_param_2);  clone = _shape_param_2 = None
        convert_element_type: "f32[16384, 128, 64]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        pow_1: "f32[16384, 128, 64]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 128, 1]" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[16384, 128, 1]" = torch.ops.aten.add.Scalar(mean, 1e-05);  mean = None
        rsqrt: "f32[16384, 128, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 128, 64]" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = rsqrt = None
        convert_element_type_1: "bf16[16384, 128, 64]" = torch.ops.prims.convert_element_type.default(mul, torch.bfloat16);  mul = None
        mul_1: "bf16[16384, 128, 64]" = torch.ops.aten.mul.Tensor(convert_element_type_1, 5.4730064863875);  convert_element_type_1 = None
        view_2: "i32[16384, 128, 32]" = torch.ops.aten.view.dtype(mul_1, torch.int32);  mul_1 = None
        alias: "i32[16384, 128, 32]" = torch.ops.aten.alias.default(view_2);  view_2 = None
        bitwise_left_shift: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(alias, 16)
        view_3: "f32[16384, 128, 32]" = torch.ops.aten.view.dtype(bitwise_left_shift, torch.float32);  bitwise_left_shift = None
        alias_1: "f32[16384, 128, 32]" = torch.ops.aten.alias.default(view_3);  view_3 = None
        mul_2: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_1, arg1_1)
        bitwise_and: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_and.Scalar(alias, -65536);  alias = None
        view_4: "f32[16384, 128, 32]" = torch.ops.aten.view.dtype(bitwise_and, torch.float32);  bitwise_and = None
        alias_2: "f32[16384, 128, 32]" = torch.ops.aten.alias.default(view_4);  view_4 = None
        mul_3: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_2, arg2_1)
        sub: "f32[16384, 128, 32]" = torch.ops.aten.sub.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        convert_element_type_2: "bf16[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(sub, torch.bfloat16);  sub = None
        view_5: "i16[16384, 128, 32]" = torch.ops.aten.view.dtype(convert_element_type_2, torch.int16);  convert_element_type_2 = None
        alias_3: "i16[16384, 128, 32]" = torch.ops.aten.alias.default(view_5);  view_5 = None
        convert_element_type_3: "i32[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(alias_3, torch.int32);  alias_3 = None
        bitwise_and_1: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_3, 65535);  convert_element_type_3 = None
        mul_4: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_1, arg2_1);  alias_1 = None
        mul_5: "f32[16384, 128, 32]" = torch.ops.aten.mul.Tensor(alias_2, arg1_1);  alias_2 = None
        add_1: "f32[16384, 128, 32]" = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        convert_element_type_4: "bf16[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        view_6: "i16[16384, 128, 32]" = torch.ops.aten.view.dtype(convert_element_type_4, torch.int16);  convert_element_type_4 = None
        alias_4: "i16[16384, 128, 32]" = torch.ops.aten.alias.default(view_6);  view_6 = None
        convert_element_type_5: "i32[16384, 128, 32]" = torch.ops.prims.convert_element_type.default(alias_4, torch.int32);  alias_4 = None
        bitwise_left_shift_1: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_5, 16);  convert_element_type_5 = None
        bitwise_or: "i32[16384, 128, 32]" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_1, bitwise_left_shift_1);  bitwise_and_1 = bitwise_left_shift_1 = None
        view_7: "bf16[16384, 128, 64]" = torch.ops.aten.view.dtype(bitwise_or, torch.bfloat16);  bitwise_or = None
        alias_5: "bf16[16384, 128, 64]" = torch.ops.aten.alias.default(view_7);  view_7 = None
        view_8: "bf16[16384, 16, 64]" = torch.ops.aten.view.default(getitem_1, _shape_param_3);  getitem_1 = _shape_param_3 = None
        clone_1: "bf16[16384, 16, 64]" = torch.ops.aten.clone.default(view_8, memory_format = torch.contiguous_format);  view_8 = None
        convert_element_type_6: "f32[16384, 16, 64]" = torch.ops.prims.convert_element_type.default(clone_1, torch.float32);  clone_1 = None
        pow_2: "f32[16384, 16, 64]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_6, 2)
        mean_1: "f32[16384, 16, 1]" = torch.ops.aten.mean.dim(pow_2, [2], True);  pow_2 = None
        add_2: "f32[16384, 16, 1]" = torch.ops.aten.add.Scalar(mean_1, 1e-05);  mean_1 = None
        rsqrt_1: "f32[16384, 16, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul_6: "f32[16384, 16, 64]" = torch.ops.aten.mul.Tensor(convert_element_type_6, rsqrt_1);  convert_element_type_6 = rsqrt_1 = None
        convert_element_type_7: "bf16[16384, 16, 64]" = torch.ops.prims.convert_element_type.default(mul_6, torch.bfloat16);  mul_6 = None
        view_9: "i32[16384, 16, 32]" = torch.ops.aten.view.dtype(convert_element_type_7, torch.int32);  convert_element_type_7 = None
        alias_6: "i32[16384, 16, 32]" = torch.ops.aten.alias.default(view_9);  view_9 = None
        bitwise_left_shift_2: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(alias_6, 16)
        view_10: "f32[16384, 16, 32]" = torch.ops.aten.view.dtype(bitwise_left_shift_2, torch.float32);  bitwise_left_shift_2 = None
        alias_7: "f32[16384, 16, 32]" = torch.ops.aten.alias.default(view_10);  view_10 = None
        mul_7: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_7, arg1_1)
        bitwise_and_2: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_and.Scalar(alias_6, -65536);  alias_6 = None
        view_11: "f32[16384, 16, 32]" = torch.ops.aten.view.dtype(bitwise_and_2, torch.float32);  bitwise_and_2 = None
        alias_8: "f32[16384, 16, 32]" = torch.ops.aten.alias.default(view_11);  view_11 = None
        mul_8: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_8, arg2_1)
        sub_1: "f32[16384, 16, 32]" = torch.ops.aten.sub.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        convert_element_type_8: "bf16[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(sub_1, torch.bfloat16);  sub_1 = None
        view_12: "i16[16384, 16, 32]" = torch.ops.aten.view.dtype(convert_element_type_8, torch.int16);  convert_element_type_8 = None
        alias_9: "i16[16384, 16, 32]" = torch.ops.aten.alias.default(view_12);  view_12 = None
        convert_element_type_9: "i32[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(alias_9, torch.int32);  alias_9 = None
        bitwise_and_3: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_and.Scalar(convert_element_type_9, 65535);  convert_element_type_9 = None
        mul_9: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_7, arg2_1);  alias_7 = arg2_1 = None
        mul_10: "f32[16384, 16, 32]" = torch.ops.aten.mul.Tensor(alias_8, arg1_1);  alias_8 = arg1_1 = None
        add_3: "f32[16384, 16, 32]" = torch.ops.aten.add.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
        convert_element_type_10: "bf16[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(add_3, torch.bfloat16);  add_3 = None
        view_13: "i16[16384, 16, 32]" = torch.ops.aten.view.dtype(convert_element_type_10, torch.int16);  convert_element_type_10 = None
        alias_10: "i16[16384, 16, 32]" = torch.ops.aten.alias.default(view_13);  view_13 = None
        convert_element_type_11: "i32[16384, 16, 32]" = torch.ops.prims.convert_element_type.default(alias_10, torch.int32);  alias_10 = None
        bitwise_left_shift_3: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_left_shift.Tensor_Scalar(convert_element_type_11, 16);  convert_element_type_11 = None
        bitwise_or_1: "i32[16384, 16, 32]" = torch.ops.aten.bitwise_or.Tensor(bitwise_and_3, bitwise_left_shift_3);  bitwise_and_3 = bitwise_left_shift_3 = None
        view_14: "bf16[16384, 16, 64]" = torch.ops.aten.view.dtype(bitwise_or_1, torch.bfloat16);  bitwise_or_1 = None
        alias_11: "bf16[16384, 16, 64]" = torch.ops.aten.alias.default(view_14);  view_14 = None
        view_15: "bf16[16384, 16, 64]" = torch.ops.aten.view.default(getitem_2, _shape_param_4);  getitem_2 = _shape_param_4 = None
        clone_2: "bf16[16384, 16, 64]" = torch.ops.aten.clone.default(view_15, memory_format = torch.contiguous_format);  view_15 = None
        return (alias_5, alias_11, clone_2)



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
