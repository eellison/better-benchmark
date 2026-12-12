"""
Standalone repro captured via capture_hook.
Label: deepseek-ai/DeepSeek-V4-Flash-Base-layers0-4-41-42-bf16-eager-grouped-mm-b1-s2176
Pattern hash: 15194fc480f9
Shape hash: a35a9fd1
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
    def forward(self, arg0_1: "bf16[64, 2176, 2176]", arg1_1: "bf16[1, 1, 2176, 2176]", arg2_1: "f32[64]", _shape_param_0, _shape_param_1, _shape_param_2, _shape_param_3):
        # No stacktrace found for following nodes
        view: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.view.default(arg0_1, _shape_param_0);  arg0_1 = _shape_param_0 = None
        mul: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.mul.Tensor(view, 0.04419417382415922);  view = None
        add: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.add.Tensor(mul, arg1_1);  mul = arg1_1 = None
        view_1: "f32[1, 64, 1, 1]" = torch.ops.aten.view.default(arg2_1, [1, -1, 1, 1]);  arg2_1 = None
        expand: "f32[1, 64, 2176, 1]" = torch.ops.aten.expand.default(view_1, _shape_param_1);  view_1 = _shape_param_1 = None
        cat: "f32[1, 64, 2176, 2177]" = torch.ops.aten.cat.default([add, expand], -1);  add = expand = None
        max_1 = torch.ops.aten.max.dim(cat, -1, True)
        getitem: "f32[1, 64, 2176, 1]" = max_1[0]
        getitem_1: "i64[1, 64, 2176, 1]" = max_1[1];  max_1 = getitem_1 = None
        sub: "f32[1, 64, 2176, 2177]" = torch.ops.aten.sub.Tensor(cat, getitem);  cat = getitem = None
        amax: "f32[1, 64, 2176, 1]" = torch.ops.aten.amax.default(sub, [-1], True)
        sub_1: "f32[1, 64, 2176, 2177]" = torch.ops.aten.sub.Tensor(sub, amax);  sub = amax = None
        exp: "f32[1, 64, 2176, 2177]" = torch.ops.aten.exp.default(sub_1);  sub_1 = None
        sum_1: "f32[1, 64, 2176, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[1, 64, 2176, 2177]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None
        slice_1: "f32[1, 64, 2176, 2176]" = torch.ops.aten.slice.Tensor(div, 3, 0, -1);  div = None
        convert_element_type: "bf16[1, 64, 2176, 2176]" = torch.ops.prims.convert_element_type.default(slice_1, torch.bfloat16);  slice_1 = None
        expand_1: "bf16[1, 64, 2176, 2176]" = torch.ops.aten.expand.default(convert_element_type, _shape_param_2);  convert_element_type = _shape_param_2 = None
        view_2: "bf16[64, 2176, 2176]" = torch.ops.aten.view.default(expand_1, _shape_param_3);  expand_1 = _shape_param_3 = None
        return view_2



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
