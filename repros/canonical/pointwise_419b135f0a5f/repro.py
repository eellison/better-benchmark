"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_deepseek_v3_mla_q_rope_h128_infer
Pattern hash: 419b135f0a5f
Shape hash: 2792d12e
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
    def forward(self, arg0_1: "bf16[16384, 64]", arg1_1: "f32[16384, 1, 32]", arg2_1: "f32[16384, 1, 32]", _shape_param_0, _shape_param_1):
        # No stacktrace found for following nodes
        unsqueeze: "bf16[16384, 1, 64]" = torch.ops.aten.unsqueeze.default(arg0_1, 1);  arg0_1 = None
        convert_element_type: "f32[16384, 1, 64]" = torch.ops.prims.convert_element_type.default(unsqueeze, torch.float32);  unsqueeze = None
        view: "f32[16384, 1, 32, 2]" = torch.ops.aten.view.default(convert_element_type, _shape_param_0);  convert_element_type = _shape_param_0 = None
        unbind = torch.ops.aten.unbind.int(view, -1);  view = None
        getitem: "f32[16384, 1, 32]" = unbind[0]
        getitem_1: "f32[16384, 1, 32]" = unbind[1];  unbind = None
        mul: "f32[16384, 1, 32]" = torch.ops.aten.mul.Tensor(getitem, arg1_1)
        mul_1: "f32[16384, 1, 32]" = torch.ops.aten.mul.Tensor(getitem_1, arg2_1)
        sub: "f32[16384, 1, 32]" = torch.ops.aten.sub.Tensor(mul, mul_1);  mul = mul_1 = None
        unsqueeze_1: "f32[16384, 1, 32, 1]" = torch.ops.aten.unsqueeze.default(sub, 3);  sub = None
        mul_2: "f32[16384, 1, 32]" = torch.ops.aten.mul.Tensor(getitem, arg2_1);  getitem = arg2_1 = None
        mul_3: "f32[16384, 1, 32]" = torch.ops.aten.mul.Tensor(getitem_1, arg1_1);  getitem_1 = arg1_1 = None
        add: "f32[16384, 1, 32]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        unsqueeze_2: "f32[16384, 1, 32, 1]" = torch.ops.aten.unsqueeze.default(add, 3);  add = None
        cat: "f32[16384, 1, 32, 2]" = torch.ops.aten.cat.default([unsqueeze_1, unsqueeze_2], -1);  unsqueeze_1 = unsqueeze_2 = None
        view_1: "f32[16384, 1, 64]" = torch.ops.aten.view.default(cat, _shape_param_1);  cat = _shape_param_1 = None
        convert_element_type_1: "bf16[16384, 1, 64]" = torch.ops.prims.convert_element_type.default(view_1, torch.bfloat16);  view_1 = None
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
