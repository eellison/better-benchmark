"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_qwen3_5_gated_rms_norm_h16_d128_train
Pattern hash: c1b49aaad447
Shape hash: 216905de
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
    def forward(self, arg0_1: "bf16[16384, 16, 128]", arg1_1: "f32[128]", arg2_1: "bf16[16384, 16, 128]"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        pow_1: "f32[16384, 16, 128]" = torch.ops.aten.pow.Tensor_Scalar(convert_element_type, 2)
        mean: "f32[16384, 16, 1]" = torch.ops.aten.mean.dim(pow_1, [2], True);  pow_1 = None
        add: "f32[16384, 16, 1]" = torch.ops.aten.add.Scalar(mean, 1e-06);  mean = None
        rsqrt: "f32[16384, 16, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(convert_element_type, rsqrt);  convert_element_type = None
        mul_1: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None
        convert_element_type_1: "f32[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(arg2_1, torch.float32);  arg2_1 = None
        neg: "f32[16384, 16, 128]" = torch.ops.aten.neg.default(convert_element_type_1)
        exp: "f32[16384, 16, 128]" = torch.ops.aten.exp.default(neg);  neg = None
        add_1: "f32[16384, 16, 128]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 16, 128]" = torch.ops.aten.div.Tensor(convert_element_type_1, add_1);  convert_element_type_1 = add_1 = None
        mul_2: "f32[16384, 16, 128]" = torch.ops.aten.mul.Tensor(mul_1, div);  mul_1 = div = None
        convert_element_type_2: "bf16[16384, 16, 128]" = torch.ops.prims.convert_element_type.default(mul_2, torch.bfloat16);  mul_2 = None
        return (rsqrt, convert_element_type_2)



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
