"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_logprobs_and_entropy_v151936_train
Pattern hash: 5c37027295ba
Shape hash: 7787c0ec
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
    def forward(self, arg0_1: "f32[]", arg1_1: "bf16[16384, 151936]", arg2_1: "f32[16384, 1]", arg3_1: "f32[16384, 1]", arg4_1: "i64[16384, 1]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3):
        # No stacktrace found for following nodes
        mul: "f32[]" = torch.ops.aten.mul.Tensor(arg0_1, 0.01)
        expand: "f32[16384]" = torch.ops.aten.expand.default(mul, _shape_param_0);  mul = _shape_param_0 = None
        expand_1: "f32[16384]" = torch.ops.aten.expand.default(arg0_1, _shape_param_1);  arg0_1 = _shape_param_1 = None
        neg: "f32[16384]" = torch.ops.aten.neg.default(expand);  expand = None
        unsqueeze: "f32[16384, 1]" = torch.ops.aten.unsqueeze.default(neg, -1);  neg = None
        expand_2: "f32[16384, 151936]" = torch.ops.aten.expand.default(unsqueeze, _shape_param_2);  unsqueeze = _shape_param_2 = None
        convert_element_type: "f32[16384, 151936]" = torch.ops.prims.convert_element_type.default(arg1_1, torch.float32);  arg1_1 = None
        sub: "f32[16384, 151936]" = torch.ops.aten.sub.Tensor(convert_element_type, arg2_1);  convert_element_type = arg2_1 = None
        sub_1: "f32[16384, 151936]" = torch.ops.aten.sub.Tensor(sub, arg3_1);  sub = arg3_1 = None
        exp: "f32[16384, 151936]" = torch.ops.aten.exp.default(sub_1)
        mul_1: "f32[16384, 151936]" = torch.ops.aten.mul.Tensor(expand_2, exp)
        mul_2: "f32[16384, 151936]" = torch.ops.aten.mul.Tensor(expand_2, sub_1);  expand_2 = sub_1 = None
        mul_3: "f32[16384, 151936]" = torch.ops.aten.mul.Tensor(mul_2, exp);  mul_2 = None
        add: "f32[16384, 151936]" = torch.ops.aten.add.Tensor(mul_1, mul_3);  mul_1 = mul_3 = None
        unsqueeze_1: "f32[16384, 1]" = torch.ops.aten.unsqueeze.default(expand_1, 1);  expand_1 = None
        full: "f32[16384, 151936]" = torch.ops.aten.full.default(_shape_param_3, 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_3 = None
        scatter_add: "f32[16384, 151936]" = torch.ops.aten.scatter_add.default(full, -1, arg4_1, unsqueeze_1);  full = arg4_1 = unsqueeze_1 = None
        add_1: "f32[16384, 151936]" = torch.ops.aten.add.Tensor(add, scatter_add);  add = scatter_add = None
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(add_1, [-1], True)
        mul_4: "f32[16384, 151936]" = torch.ops.aten.mul.Tensor(exp, sum_1);  exp = sum_1 = None
        sub_2: "f32[16384, 151936]" = torch.ops.aten.sub.Tensor(add_1, mul_4);  add_1 = mul_4 = None
        convert_element_type_1: "bf16[16384, 151936]" = torch.ops.prims.convert_element_type.default(sub_2, torch.bfloat16);  sub_2 = None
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
