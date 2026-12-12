"""
Standalone repro captured via capture_hook.
Label: genai_torchtitan_cross_entropy_and_logsumexp_v151936_train
Pattern hash: 01c29c20f25a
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
        abs_1: "f32[16384, 1]" = torch.ops.aten.abs.default(amax)
        eq: "b8[16384, 1]" = torch.ops.aten.eq.Scalar(abs_1, inf);  abs_1 = None
        full: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[16384, 1]" = torch.ops.aten.where.self(eq, full, amax);  eq = full = amax = None
        squeeze: "f32[16384]" = torch.ops.aten.squeeze.dims(where, [-1])
        sub: "f32[16384, 151936]" = torch.ops.aten.sub.Tensor(convert_element_type, where);  where = None
        exp: "f32[16384, 151936]" = torch.ops.aten.exp.default(sub);  sub = None
        sum_1: "f32[16384]" = torch.ops.aten.sum.dim_IntList(exp, [-1]);  exp = None
        log: "f32[16384]" = torch.ops.aten.log.default(sum_1);  sum_1 = None
        add: "f32[16384]" = torch.ops.aten.add.Tensor(log, squeeze);  log = squeeze = None
        unsqueeze: "i64[16384, 1]" = torch.ops.aten.unsqueeze.default(arg1_1, -1);  arg1_1 = None
        gather: "f32[16384, 1]" = torch.ops.aten.gather.default(convert_element_type, -1, unsqueeze);  convert_element_type = None
        squeeze_1: "f32[16384]" = torch.ops.aten.squeeze.dim(gather, -1);  gather = None
        sub_1: "f32[16384]" = torch.ops.aten.sub.Tensor(add, squeeze_1);  squeeze_1 = None
        sum_2: "f32[]" = torch.ops.aten.sum.default(sub_1);  sub_1 = None
        pow_1: "f32[16384]" = torch.ops.aten.pow.Tensor_Scalar(add, 2)
        sum_3: "f32[]" = torch.ops.aten.sum.default(pow_1);  pow_1 = None
        mul: "f32[]" = torch.ops.aten.mul.Tensor(sum_3, 0.0001);  sum_3 = None
        add_1: "f32[]" = torch.ops.aten.add.Tensor(sum_2, mul);  sum_2 = mul = None
        return (add, unsqueeze, add_1)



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
