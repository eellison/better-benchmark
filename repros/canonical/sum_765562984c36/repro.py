"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_deepseek_v4_hc_post_m4_d4096_infer
Pattern hash: 765562984c36
Shape hash: e74fa6a9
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
    def forward(self, arg0_1: "f32[16384, 4]", arg1_1: "bf16[16384, 4096]", arg2_1: "f32[16384, 4, 4]", arg3_1: "bf16[16384, 4, 4096]"):
        # No stacktrace found for following nodes
        unsqueeze: "f32[16384, 4, 1]" = torch.ops.aten.unsqueeze.default(arg0_1, -1);  arg0_1 = None
        unsqueeze_1: "bf16[16384, 1, 4096]" = torch.ops.aten.unsqueeze.default(arg1_1, -2);  arg1_1 = None
        mul: "f32[16384, 4, 4096]" = torch.ops.aten.mul.Tensor(unsqueeze, unsqueeze_1);  unsqueeze = unsqueeze_1 = None
        unsqueeze_2: "f32[16384, 4, 4, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_3: "bf16[16384, 4, 1, 4096]" = torch.ops.aten.unsqueeze.default(arg3_1, -2);  arg3_1 = None
        mul_1: "f32[16384, 4, 4, 4096]" = torch.ops.aten.mul.Tensor(unsqueeze_2, unsqueeze_3);  unsqueeze_2 = unsqueeze_3 = None
        sum_1: "f32[16384, 4, 4096]" = torch.ops.aten.sum.dim_IntList(mul_1, [1]);  mul_1 = None
        add: "f32[16384, 4, 4096]" = torch.ops.aten.add.Tensor(mul, sum_1);  mul = sum_1 = None
        convert_element_type: "bf16[16384, 4, 4096]" = torch.ops.prims.convert_element_type.default(add, torch.bfloat16);  add = None
        return convert_element_type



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
