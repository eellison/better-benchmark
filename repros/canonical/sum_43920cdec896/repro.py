"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_moe_router_topk_bwd_e256_k8_train
Pattern hash: 43920cdec896
Shape hash: 28eef5cf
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
    def forward(self, arg0_1: "bf16[16384, 256]", arg1_1: "i64[16384, 8]"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 256]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        sigmoid: "f32[16384, 256]" = torch.ops.aten.sigmoid.default(convert_element_type);  convert_element_type = None
        gather: "f32[16384, 8]" = torch.ops.aten.gather.default(sigmoid, -1, arg1_1);  sigmoid = arg1_1 = None
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(gather, [-1], True)
        add: "f32[16384, 1]" = torch.ops.aten.add.Tensor(sum_1, 1e-06);  sum_1 = None
        div: "f32[16384, 8]" = torch.ops.aten.div.Tensor(gather, add)
        convert_element_type_1: "bf16[16384, 8]" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        div_1: "f32[16384, 8]" = torch.ops.aten.div.Tensor(gather, add);  gather = None
        div_2: "f32[16384, 8]" = torch.ops.aten.div.Tensor(div_1, add);  div_1 = None
        return (add, convert_element_type_1, div_2)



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
