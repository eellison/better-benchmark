"""
Standalone repro captured via capture_hook.
Label: deepseek-ai/DeepSeek-V4-Flash-Base-layers0-4-41-42-bf16-eager-grouped-mm-b1-s2176
Pattern hash: 09545890aae7
Shape hash: ff51c386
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
    def forward(self, arg0_1: "bf16[2176, 512]", arg1_1: "f32[512]", arg2_1: "bf16[1, 2176, 32]", arg3_1: "bf16[1, 2176, 32]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3, _shape_param_4, _shape_param_5, _shape_param_6, _shape_param_7, _shape_param_8, _shape_param_9, _shape_param_10, _shape_param_11, _shape_param_12, _shape_param_13, _shape_param_14):
        # No stacktrace found for following nodes
        view: "bf16[1, 2176, 512]" = torch.ops.aten.view.default(arg0_1, _shape_param_0);  arg0_1 = _shape_param_0 = None
        convert_element_type: "f32[1, 2176, 512]" = torch.ops.prims.convert_element_type.default(view, torch.float32);  view = None
        pow_1: "f32[1, 2176, 512]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[1, 2176, 1]" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add: "f32[1, 2176, 1]" = torch.ops.aten.add.Tensor(mean, 1e-06);  mean = None
        rsqrt: "f32[1, 2176, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[1, 2176, 512]" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = rsqrt = None
        mul_1: "f32[1, 2176, 512]" = torch.ops.aten.mul.Tensor(arg1_1, mul);  arg1_1 = mul = None
        convert_element_type_1: "bf16[1, 2176, 512]" = torch.ops.prims.convert_element_type.default(mul_1, torch.bfloat16);  mul_1 = None
        view_1: "bf16[1, 2176, 1, 512]" = torch.ops.aten.view.default(convert_element_type_1, _shape_param_1);  convert_element_type_1 = _shape_param_1 = None
        permute: "bf16[1, 1, 2176, 512]" = torch.ops.aten.permute.default(view_1, [0, 2, 1, 3]);  view_1 = None
        slice_1: "bf16[1, 1, 2176, 448]" = torch.ops.aten.slice.Tensor(permute, 3, 0, -64)
        slice_2: "bf16[1, 1, 2176, 64]" = torch.ops.aten.slice.Tensor(permute, 3, -64, 9223372036854775807);  permute = None
        convert_element_type_2: "f32[1, 1, 2176, 64]" = torch.ops.prims.convert_element_type.default(slice_2, torch.float32)
        unsqueeze: "bf16[1, 2176, 32, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, 3);  arg2_1 = None
        expand: "bf16[1, 2176, 32, 2]" = torch.ops.aten.expand.default(unsqueeze, _shape_param_2);  unsqueeze = _shape_param_2 = None
        clone: "bf16[1, 2176, 32, 2]" = torch.ops.aten.clone.default(expand, memory_format = torch.contiguous_format);  expand = None
        view_2: "bf16[1, 2176, 64]" = torch.ops.aten.view.default(clone, _shape_param_3);  clone = _shape_param_3 = None
        unsqueeze_1: "bf16[1, 1, 2176, 64]" = torch.ops.aten.unsqueeze.default(view_2, 1);  view_2 = None
        mul_2: "f32[1, 1, 2176, 64]" = torch.ops.aten.mul.Tensor(convert_element_type_2, unsqueeze_1);  convert_element_type_2 = unsqueeze_1 = None
        slice_3: "bf16[1, 1, 2176, 32]" = torch.ops.aten.slice.Tensor(slice_2, 3, 1, 9223372036854775807, 2)
        neg: "bf16[1, 1, 2176, 32]" = torch.ops.aten.neg.default(slice_3);  slice_3 = None
        unsqueeze_2: "bf16[1, 1, 2176, 32, 1]" = torch.ops.aten.unsqueeze.default(neg, 4);  neg = None
        slice_4: "bf16[1, 1, 2176, 32]" = torch.ops.aten.slice.Tensor(slice_2, 3, 0, 9223372036854775807, 2);  slice_2 = None
        unsqueeze_3: "bf16[1, 1, 2176, 32, 1]" = torch.ops.aten.unsqueeze.default(slice_4, 4);  slice_4 = None
        cat: "bf16[1, 1, 2176, 32, 2]" = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], -1);  unsqueeze_2 = unsqueeze_3 = None
        view_3: "bf16[1, 1, 2176, 64]" = torch.ops.aten.view.default(cat, _shape_param_4);  cat = _shape_param_4 = None
        convert_element_type_3: "f32[1, 1, 2176, 64]" = torch.ops.prims.convert_element_type.default(view_3, torch.float32);  view_3 = None
        unsqueeze_4: "bf16[1, 2176, 32, 1]" = torch.ops.aten.unsqueeze.default(arg3_1, 3);  arg3_1 = None
        expand_1: "bf16[1, 2176, 32, 2]" = torch.ops.aten.expand.default(unsqueeze_4, _shape_param_5);  unsqueeze_4 = _shape_param_5 = None
        clone_1: "bf16[1, 2176, 32, 2]" = torch.ops.aten.clone.default(expand_1, memory_format = torch.contiguous_format);  expand_1 = None
        view_4: "bf16[1, 2176, 64]" = torch.ops.aten.view.default(clone_1, _shape_param_6);  clone_1 = _shape_param_6 = None
        unsqueeze_5: "bf16[1, 1, 2176, 64]" = torch.ops.aten.unsqueeze.default(view_4, 1);  view_4 = None
        mul_3: "f32[1, 1, 2176, 64]" = torch.ops.aten.mul.Tensor(convert_element_type_3, unsqueeze_5);  convert_element_type_3 = unsqueeze_5 = None
        add_1: "f32[1, 1, 2176, 64]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        convert_element_type_4: "bf16[1, 1, 2176, 64]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
        cat_1: "bf16[1, 1, 2176, 512]" = torch.ops.aten.cat.default([slice_1, convert_element_type_4], -1);  slice_1 = convert_element_type_4 = None
        unsqueeze_6: "bf16[1, 1, 1, 2176, 512]" = torch.ops.aten.unsqueeze.default(cat_1, 2)
        expand_2: "bf16[1, 1, 64, 2176, 512]" = torch.ops.aten.expand.default(unsqueeze_6, _shape_param_7);  unsqueeze_6 = _shape_param_7 = None
        view_5: "bf16[1, 64, 2176, 512]" = torch.ops.aten.view.default(expand_2, _shape_param_8);  expand_2 = _shape_param_8 = None
        permute_1: "bf16[1, 64, 512, 2176]" = torch.ops.aten.permute.default(view_5, [0, 1, 3, 2]);  view_5 = None
        expand_3: "bf16[1, 64, 512, 2176]" = torch.ops.aten.expand.default(permute_1, _shape_param_9);  permute_1 = _shape_param_9 = None
        view_6: "bf16[64, 512, 2176]" = torch.ops.aten.view.default(expand_3, _shape_param_10);  expand_3 = _shape_param_10 = None
        unsqueeze_7: "bf16[1, 1, 1, 2176, 512]" = torch.ops.aten.unsqueeze.default(cat_1, 2);  cat_1 = None
        expand_4: "bf16[1, 1, 64, 2176, 512]" = torch.ops.aten.expand.default(unsqueeze_7, _shape_param_11);  unsqueeze_7 = _shape_param_11 = None
        view_7: "bf16[1, 64, 2176, 512]" = torch.ops.aten.view.default(expand_4, _shape_param_12);  expand_4 = _shape_param_12 = None
        expand_5: "bf16[1, 64, 2176, 512]" = torch.ops.aten.expand.default(view_7, _shape_param_13);  view_7 = _shape_param_13 = None
        view_8: "bf16[64, 2176, 512]" = torch.ops.aten.view.default(expand_5, _shape_param_14);  expand_5 = _shape_param_14 = None
        return (view_6, view_8)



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
