"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_swiglu_f18432_infer
Pattern hash: 520ef65916c6
Shape hash: 84ac1e43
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
    def forward(self, arg0_1: "bf16[16384, 2, 18432]"):
        # No stacktrace found for following nodes
        unbind = torch.ops.aten.unbind.int(arg0_1, -2);  arg0_1 = None
        getitem: "bf16[16384, 18432]" = unbind[0]
        getitem_1: "bf16[16384, 18432]" = unbind[1];  unbind = None
        convert_element_type: "f32[16384, 18432]" = torch.ops.prims.convert_element_type.default(getitem, torch.float32);  getitem = None
        neg: "f32[16384, 18432]" = torch.ops.aten.neg.default(convert_element_type)
        exp: "f32[16384, 18432]" = torch.ops.aten.exp.default(neg);  neg = None
        add: "f32[16384, 18432]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[16384, 18432]" = torch.ops.aten.div.Tensor(convert_element_type, add);  convert_element_type = add = None
        convert_element_type_1: "bf16[16384, 18432]" = torch.ops.prims.convert_element_type.default(div, torch.bfloat16);  div = None
        mul: "bf16[16384, 18432]" = torch.ops.aten.mul.Tensor(convert_element_type_1, getitem_1);  convert_element_type_1 = getitem_1 = None
        return mul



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
