"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_logprobs_and_entropy_v151936_train
Pattern hash: e983051310d8
Shape hash: b1b1b0a4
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
    def forward(self, arg0_1: "bf16[16384, 151936]", arg1_1: "i64[16384]"):
        # No stacktrace found for following nodes
        convert_element_type: "f32[16384, 151936]" = torch.ops.prims.convert_element_type.default(arg0_1, torch.float32);  arg0_1 = None
        amax: "f32[16384, 1]" = torch.ops.aten.amax.default(convert_element_type, [-1], True)
        sub: "f32[16384, 151936]" = torch.ops.aten.sub.Tensor(convert_element_type, amax);  convert_element_type = None
        exp: "f32[16384, 151936]" = torch.ops.aten.exp.default(sub)
        sum_1: "f32[16384, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True);  exp = None
        log: "f32[16384, 1]" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        sub_1: "f32[16384, 151936]" = torch.ops.aten.sub.Tensor(sub, log);  sub = None
        unsqueeze: "i64[16384, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, -1);  arg1_1 = None
        gather: "f32[16384, 1]" = torch.ops.aten.gather.default(sub_1, -1, unsqueeze)
        squeeze: "f32[16384]" = torch.ops.aten.squeeze.dim(gather, -1);  gather = None
        exp_1: "f32[16384, 151936]" = torch.ops.aten.exp.default(sub_1)
        mul: "f32[16384, 151936]" = torch.ops.aten.mul.Tensor(exp_1, sub_1);  exp_1 = sub_1 = None
        sum_2: "f32[16384]" = torch.ops.aten.sum.dim_IntList(mul, [-1]);  mul = None
        neg: "f32[16384]" = torch.ops.aten.neg.default(sum_2);  sum_2 = None
        sum_3: "f32[]" = torch.ops.aten.sum.default(squeeze);  squeeze = None
        sum_4: "f32[]" = torch.ops.aten.sum.default(neg);  neg = None
        mul_1: "f32[]" = torch.ops.aten.mul.Tensor(sum_4, 0.01);  sum_4 = None
        add: "f32[]" = torch.ops.aten.add.Tensor(sum_3, mul_1);  sum_3 = mul_1 = None
        return (amax, log, unsqueeze, add)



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
