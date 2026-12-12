"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_cross_entropy_and_logsumexp_v151936_train
Pattern hash: 839e7b45f3d1
Shape hash: 6fc74a4f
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
    def forward(self, arg0_1: "f32[]", arg1_1: "f32[16384]", arg2_1: "i64[16384, 1]", arg3_1: "bf16[16384, 151936]", _shape_param_0, _shape_param_1, _shape_param_2):
        # No stacktrace found for following nodes
        mul: "f32[]" = torch.ops.aten.mul.Tensor(arg0_1, 0.0001)
        expand: "f32[16384]" = torch.ops.aten.expand.default(mul, _shape_param_0);  mul = _shape_param_0 = None
        pow_1: "f32[16384]" = torch.ops.aten.pow.Tensor_Scalar(arg1_1, 1.0)
        mul_1: "f32[16384]" = torch.ops.aten.mul.Scalar(pow_1, 2.0);  pow_1 = None
        mul_2: "f32[16384]" = torch.ops.aten.mul.Tensor(expand, mul_1);  expand = mul_1 = None
        expand_1: "f32[16384]" = torch.ops.aten.expand.default(arg0_1, _shape_param_1);  arg0_1 = _shape_param_1 = None
        neg: "f32[16384]" = torch.ops.aten.neg.default(expand_1)
        add: "f32[16384]" = torch.ops.aten.add.Tensor(mul_2, expand_1);  mul_2 = expand_1 = None
        unsqueeze: "f32[16384, 1]" = torch.ops.aten.unsqueeze.default(neg, 1);  neg = None
        full: "f32[16384, 151936]" = torch.ops.aten.full.default(_shape_param_2, 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_2 = None
        scatter_add: "f32[16384, 151936]" = torch.ops.aten.scatter_add.default(full, -1, arg2_1, unsqueeze);  full = arg2_1 = unsqueeze = None
        unsqueeze_1: "f32[16384, 1]" = torch.ops.aten.unsqueeze.default(add, -1);  add = None
        unsqueeze_2: "f32[16384, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, -1);  arg1_1 = None
        convert_element_type: "f32[16384, 151936]" = torch.ops.prims.convert_element_type.default(arg3_1, torch.float32);  arg3_1 = None
        sub: "f32[16384, 151936]" = torch.ops.aten.sub.Tensor(convert_element_type, unsqueeze_2);  convert_element_type = unsqueeze_2 = None
        exp: "f32[16384, 151936]" = torch.ops.aten.exp.default(sub);  sub = None
        mul_3: "f32[16384, 151936]" = torch.ops.aten.mul.Tensor(unsqueeze_1, exp);  unsqueeze_1 = exp = None
        add_1: "f32[16384, 151936]" = torch.ops.aten.add.Tensor(scatter_add, mul_3);  scatter_add = mul_3 = None
        convert_element_type_1: "bf16[16384, 151936]" = torch.ops.prims.convert_element_type.default(add_1, torch.bfloat16);  add_1 = None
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
