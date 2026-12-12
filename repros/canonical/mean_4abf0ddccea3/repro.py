"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_deepseek_v4_q_norm_partial_rope_h64_d512_train
Pattern hash: 4abf0ddccea3
Shape hash: 4d49b637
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
    def forward(self, arg0_1: "bf16[16384, 64, 512]", arg1_1: "f32[16384, 1, 32]", arg2_1: "f32[16384, 1, 32]", _shape_param_0, _shape_param_1, _shape_param_2):
        # No stacktrace found for following nodes
        pow_1: "bf16[16384, 64, 512]" = torch.ops.aten.pow.Tensor_Scalar(arg0_1, 2)
        mean: "bf16[16384, 64, 1]" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add: "bf16[16384, 64, 1]" = torch.ops.aten.add.Tensor(mean, 1e-06);  mean = None
        rsqrt: "bf16[16384, 64, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "bf16[16384, 64, 512]" = torch.ops.aten.mul.Tensor(arg0_1, rsqrt);  arg0_1 = None
        split_with_sizes = torch.ops.aten.split_with_sizes.default(mul, _shape_param_0, -1);  mul = _shape_param_0 = None
        getitem: "bf16[16384, 64, 448]" = split_with_sizes[0]
        getitem_1: "bf16[16384, 64, 64]" = split_with_sizes[1];  split_with_sizes = None
        convert_element_type: "f32[16384, 64, 64]" = torch.ops.prims.convert_element_type.default(getitem_1, torch.float32);  getitem_1 = None
        view: "f32[16384, 64, 32, 2]" = torch.ops.aten.view.default(convert_element_type, _shape_param_1);  convert_element_type = _shape_param_1 = None
        unbind = torch.ops.aten.unbind.int(view, -1);  view = None
        getitem_2: "f32[16384, 64, 32]" = unbind[0]
        getitem_3: "f32[16384, 64, 32]" = unbind[1];  unbind = None
        mul_1: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(getitem_2, arg1_1)
        mul_2: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(getitem_3, arg2_1)
        sub: "f32[16384, 64, 32]" = torch.ops.aten.sub.Tensor(mul_1, mul_2);  mul_1 = mul_2 = None
        mul_3: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(getitem_2, arg2_1);  getitem_2 = arg2_1 = None
        mul_4: "f32[16384, 64, 32]" = torch.ops.aten.mul.Tensor(getitem_3, arg1_1);  getitem_3 = arg1_1 = None
        add_1: "f32[16384, 64, 32]" = torch.ops.aten.add.Tensor(mul_3, mul_4);  mul_3 = mul_4 = None
        unsqueeze: "f32[16384, 64, 32, 1]" = torch.ops.aten.unsqueeze.default(sub, 3);  sub = None
        unsqueeze_1: "f32[16384, 64, 32, 1]" = torch.ops.aten.unsqueeze.default(add_1, 3);  add_1 = None
        cat: "f32[16384, 64, 32, 2]" = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None
        view_1: "f32[16384, 64, 64]" = torch.ops.aten.view.default(cat, _shape_param_2);  cat = _shape_param_2 = None
        convert_element_type_1: "bf16[16384, 64, 64]" = torch.ops.prims.convert_element_type.default(view_1, torch.bfloat16);  view_1 = None
        cat_1: "bf16[16384, 64, 512]" = torch.ops.aten.cat.default([getitem, convert_element_type_1], -1);  getitem = convert_element_type_1 = None
        return (rsqrt, cat_1)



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
