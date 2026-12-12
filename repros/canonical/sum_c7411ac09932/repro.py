"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_moe_router_topk_bwd_e256_k8_train
Pattern hash: c7411ac09932
Shape hash: e5cfde4b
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
    def forward(self, arg0_1: "bf16[16384, 8]", arg1_1: "f32[16384, 8]", arg2_1: "f32[16384, 1]", arg3_1: "i64[16384, 8]", arg4_1: "bf16[16384, 256]", _shape_param_0, _shape_param_1):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 8]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        neg: "f32[16384, 8]" = torch.ops.aten.neg.default(convert_element_type)
        mul: "f32[16384, 8]" = torch.ops.aten.mul.Tensor(neg, arg1_1);  neg = arg1_1 = None
        div: "f32[16384, 8]" = torch.ops.aten.div.Tensor(convert_element_type, arg2_1);  convert_element_type = arg2_1 = None
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(mul, [1], True);  mul = None
        expand: "f32[16384, 8]" = torch.ops.aten.expand.default(sum_1, _shape_param_0);  sum_1 = _shape_param_0 = None
        add: "f32[16384, 8]" = torch.ops.aten.add.Tensor(div, expand);  div = expand = None
        full: "f32[16384, 256]" = torch.ops.aten.full.default(_shape_param_1, 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  _shape_param_1 = None
        scatter_add: "f32[16384, 256]" = torch.ops.aten.scatter_add.default(full, -1, arg3_1, add);  full = arg3_1 = add = None
        convert_element_type_1: "f32[16384, 256]" = torch.ops.prims.convert_element_type.default(arg4_1, torch.float32);  arg4_1 = None
        sigmoid: "f32[16384, 256]" = torch.ops.aten.sigmoid.default(convert_element_type_1);  convert_element_type_1 = None
        sub: "f32[16384, 256]" = torch.ops.aten.sub.Tensor(1, sigmoid)
        mul_1: "f32[16384, 256]" = torch.ops.aten.mul.Tensor(sigmoid, sub);  sigmoid = sub = None
        mul_2: "f32[16384, 256]" = torch.ops.aten.mul.Tensor(scatter_add, mul_1);  scatter_add = mul_1 = None
        convert_element_type_2: "bf16[16384, 256]" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        return convert_element_type_2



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
