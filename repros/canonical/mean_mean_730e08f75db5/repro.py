"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_qwen3_qk_norm_rope_h32_kv4_d128_infer
Pattern hash: 730e08f75db5
Shape hash: c5f5e5e5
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
    def forward(self, arg0_1: "bf16[65536, 5120]", arg1_1: "f32[65536, 1, 256]", arg2_1: "bf16[128]", arg3_1: "bf16[128]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4):
        # No stacktrace found for following nodes
        view: "bf16[65536, 4, 10, 128]" = torch.ops.aten.view.default(arg0_1, _shape_param_0);  arg0_1 = _shape_param_0 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(view, _shape_param_1, -2);  view = _shape_param_1 = None
        getitem: "bf16[65536, 4, 8, 128]" = split_with_sizes[0]
        getitem_1: "bf16[65536, 4, 1, 128]" = split_with_sizes[1]
        getitem_2: "bf16[65536, 4, 1, 128]" = split_with_sizes[2];  split_with_sizes = None
        split = torch.ops.aten.split.Tensor(arg1_1, 128, -1);  arg1_1 = None
        getitem_3: "f32[65536, 1, 128]" = split[0]
        getitem_4: "f32[65536, 1, 128]" = split[1];  split = None
        clone: "bf16[65536, 4, 8, 128]" = torch.ops.aten.clone.default(getitem, memory_format = torch.contiguous_format);  getitem = None
        view_1: "bf16[65536, 32, 128]" = torch.ops.aten.view.default(clone, _shape_param_2);  clone = _shape_param_2 = None
        convert_element_type: "f32[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(view_1, torch.float32);  view_1 = None
        pow_1: "f32[65536, 32, 128]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[65536, 32, 1]" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[65536, 32, 1]" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[65536, 32, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[65536, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = rsqrt = None
        mul_1: "f32[65536, 32, 128]" = torch.ops.aten.mul.Tensor(mul, arg2_1);  mul = arg2_1 = None
        convert_element_type_1: "bf16[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        convert_element_type_2: "f32[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(convert_element_type_1, torch.float32)
        split_1 = torch.ops.aten.split.Tensor(convert_element_type_2, 64, -1);  convert_element_type_2 = None
        getitem_5: "f32[65536, 32, 64]" = split_1[0]
        getitem_6: "f32[65536, 32, 64]" = split_1[1];  split_1 = None
        view_2: "bf16[65536, 4, 128]" = torch.ops.aten.view.default(getitem_1, _shape_param_3);  getitem_1 = _shape_param_3 = None
        clone_1: "bf16[65536, 4, 128]" = torch.ops.aten.clone.default(view_2, memory_format = torch.contiguous_format);  view_2 = None
        convert_element_type_3: "f32[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(clone_1, torch.float32);  clone_1 = None
        pow_2: "f32[65536, 4, 128]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type_3, 2)
        mean_1: "f32[65536, 4, 1]" = torch.ops.aten.mean.dim(pow_2, [2], True);  pow_2 = None
        add_1: "f32[65536, 4, 1]" = torch.ops.aten.add.Scalar(mean_1, 1e-06);  mean_1 = None
        rsqrt_1: "f32[65536, 4, 1]" = torch.ops.aten.rsqrt.default(add_1);  add_1 = None
        mul_2: "f32[65536, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_3, rsqrt_1);  convert_element_type_3 = rsqrt_1 = None
        mul_3: "f32[65536, 4, 128]" = torch.ops.aten.mul.Tensor(mul_2, arg3_1);  mul_2 = arg3_1 = None
        convert_element_type_4: "bf16[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(mul_3, torch.bfloat16);  mul_3 = None
        convert_element_type_5: "f32[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(convert_element_type_4, torch.float32)
        split_2 = torch.ops.aten.split.Tensor(convert_element_type_5, 64, -1);  convert_element_type_5 = None
        getitem_7: "f32[65536, 4, 64]" = split_2[0]
        getitem_8: "f32[65536, 4, 64]" = split_2[1];  split_2 = None
        convert_element_type_6: "f32[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(convert_element_type_1, torch.float32);  convert_element_type_1 = None
        mul_4: "f32[65536, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_6, getitem_3);  convert_element_type_6 = None
        neg: "f32[65536, 32, 64]" = torch.ops.aten.neg.default(getitem_6);  getitem_6 = None
        cat: "f32[65536, 32, 128]" = torch.ops.aten.cat.default([neg, getitem_5], -1);  neg = getitem_5 = None
        mul_5: "f32[65536, 32, 128]" = torch.ops.aten.mul.Tensor(cat, getitem_4);  cat = None
        add_2: "f32[65536, 32, 128]" = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        convert_element_type_7: "bf16[65536, 32, 128]" = torch.ops.prims.convert_element_type.default(add_2, torch.bfloat16);  add_2 = None
        convert_element_type_8: "f32[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(convert_element_type_4, torch.float32);  convert_element_type_4 = None
        mul_6: "f32[65536, 4, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_8, getitem_3);  convert_element_type_8 = getitem_3 = None
        neg_1: "f32[65536, 4, 64]" = torch.ops.aten.neg.default(getitem_8);  getitem_8 = None
        cat_1: "f32[65536, 4, 128]" = torch.ops.aten.cat.default([neg_1, getitem_7], -1);  neg_1 = getitem_7 = None
        mul_7: "f32[65536, 4, 128]" = torch.ops.aten.mul.Tensor(cat_1, getitem_4);  cat_1 = getitem_4 = None
        add_3: "f32[65536, 4, 128]" = torch.ops.aten.add.Tensor(mul_6, mul_7);  mul_6 = mul_7 = None
        convert_element_type_9: "bf16[65536, 4, 128]" = torch.ops.prims.convert_element_type.default(add_3, torch.bfloat16);  add_3 = None
        view_3: "bf16[65536, 4, 128]" = torch.ops.aten.view.default(getitem_2, _shape_param_4);  getitem_2 = _shape_param_4 = None
        clone_2: "bf16[65536, 4, 128]" = torch.ops.aten.clone.default(view_3, memory_format = torch.contiguous_format);  view_3 = None
        return (convert_element_type_7, convert_element_type_9, clone_2)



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
