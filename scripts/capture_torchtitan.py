#!/usr/bin/env python3
"""Capture TorchTitan microbenchmark graphs into the corpus (genai suite).

Each case is a small function compiled at several token counts T with the
capture hook installed and merged into the canonical corpus under
models/genai/<mode>/<name>:

- moe_gather_combine_*: MoE combine as a gather and a sum. Each token sums its
  K routed expert outputs, weighted by the router scores:
  (rows[idx].view(T, K, D).float() * scores[..., None]).sum(1).to(bf16)
  TorchTitan's main combines with a deterministic scatter-add; this is the
  gather-sum form proposed for its MoE.
- moe_dispatch_bwd_sum_*: the backward of a gather dispatch. Each token sums
  the gradients of its K routed copies: rows[idx].view(T, K, D).float().sum(1).
- *_interleaved_rope: interleaved RoPE as a stack of two lanes, each cast to
  the input dtype first. TorchTitan keeps this form for fp32/fp16 only; for
  bf16 it writes each pair as one int32 word (and reads one, if contiguous),
  because Inductor's lowering of the stack is 1.2-1.5x slower forward and
  2.0-2.4x backward (that int32 kernel is the RoPE oracle here).

- kimi_k3_residual_sum_*: Kimi K3 attention-residual weighted sum,
  softmax(scores) over N stacked layer outputs plus a partial sum. "bounded"
  marks N dynamic with torch._check(N <= 8); "dynamic_t" marks T dynamic.
- qwen3_5_moe_combine_dynamic_t_*: Qwen3.5 MoE combine unrolled over its 8
  routes, with T dynamic.
- deepseek_v4_*_partial_rope_*: split the last dim, rotate the last 64
  channels, cat back (DeepSeek-V4 attention output and q norm).
- cross_entropy_v129280: F.cross_entropy on fp32 logits, DeepSeek-V3 vocab.
- flash_next_grouped_offset_rms_norm_*: (1 + w) RMSNorm over each of S=4
  residual streams of D=2560 channels, one row of S * D per token.
- higher_precision_fp64_rms_norm_*: RMSNorm with the sum of squares, rstd and
  scale in fp64, rounded once to bf16.
- qwen3_5_gated_rms_norm_*: per-head RMSNorm with an fp32 weight, times
  silu(gate), rounded once at the end. flash_next_input_dtype_gated_rms_norm_*
  rounds the norm to bf16 before the weight and gates with sigmoid.
- muse_spark_input_scaled_rms_norm_*: RMSNorm of (w + 1) * x, no weight after.
- qwen3_cos_sin_rope_*: rotate-half RoPE on q and k from a [T, 1, 2 * head_dim]
  cos/sin cache. qwen3_qk_norm_rope_* adds the qkv split and per-head q/k norms.
- deepseek_v3_mla_q_rope_*: split q into 128 + 64 channels, rotate the 64 rope
  channels as pairs, cat back; also rotate the shared k_pe.
- swiglu_*: silu(gate) * up from gate_up [T, 2, F], as w13 returns it.
- flash_next_ple_gate_* / flash_next_ple_conv_*: Flash-Next per-layer embedding:
  a sigmoid gate from grouped-norm key/query scores, then a dilated depthwise
  causal conv (kernel 4, dilation 3) that resets at document starts.
- deepseek_v4_mhc_sinkhorn_*: DeepSeek-V4 hyper-connection mix weights: sigmoid
  pre/post weights and 20 Sinkhorn rounds on a 4x4 matrix per token.
  deepseek_v4_hc_post_* mixes the 4 residual streams with those weights.
- moe_combine_bwd_evict_*: MoE combine backward indirect-gather cases
  (K=8 D=4096, K=6 D=7168).
- qwen3_5_gdn_causal_conv1d_*: Qwen3.5 GatedDeltaNet causal depthwise Conv1d
  (groups == C, kW == 4).
- moe_router_topk_bwd_*: MoE router score normalization over top-K selected
  experts (backward lowers to scatter_add into [T, E]).
- deepseek_v3_mxfp8_*block_permute_*: DeepSeek-V3 671B MXFP8's 8-row block
  permutation, cat(x.split(8, dim=1), dim=0) on x [2, 2048, 7168]: alone (x
  comes from an MXFP8 GEMM) and after a silu. The cat has 256 inputs, more
  than max_pointwise_cat_inputs, so it is in no region: the full graphs hold it.
- *_linears_*: two narrow linears that read the same x. Flash-Next
  GatedResidual: down 10240 -> 320 and inject 10240 -> 4. Kimi K3.1 DSA
  indexer: wk 7168 -> 128 and weights_proj 7168 -> 32, on a detached x. GEMMs
  are in no region, so the full graphs hold them; the GatedResidual
  backward's dx add is the only region.
- adamw_foreach_*: one compiled torch.optim.AdamW(foreach=True) step with
  TorchTitan's default lr, betas, eps and weight decay, over one Llama-3-8B
  layer: 7 bf16 matrices and 2 fp32 norm weights. step() graph-breaks around
  its grad-mode switch, so it compiles without fullgraph. It runs without
  grad, so it is captured as infer.
- muse_glimmer_gain_center_rms_norm_d6656: Muse Glimmer RMSGainCenterNorm,
  F.rms_norm with weight + 1 over D=6656 (not a power of 2).
- flux_strided_qk_rms_norm_*: Flux QKNorm: RMSNorm (D=128) of the q and k
  views of qkv [2, L, 3 * 24 * 128], normed as strided views with no copy.
- llama3_8b_gathered_cache_rope_*: Llama-3-8B ComplexRoPE as compiled: one
  gather of the real cos/sin cache rows by position feeds both the q (32
  heads) and k (8 heads) rotations.
- flux_embed_nd_rope_*: Flux EmbedND 3D RoPE: for each position axis (16, 56
  and 56 dims), frequencies by pow, angles, a [cos, -sin, sin, cos] stack,
  then a cat over the 3 axes.
- dist_muon_newton_schulz_*: DistMuon's 5 Newton-Schulz steps on a batch of
  bf16 matrices: per step one bmm and two baddbmm. Inductor runs both as
  extern ATen calls (cuBLAS), so the full graphs hold all the GEMM time.
- qwen3_5_moe_grouped_mm_*: Qwen3.5-35B-A3B's routed expert GEMMs, w13 and w2,
  as torch._grouped_mm (an extern ATen call) at decode token counts.
- muse_spark_qk_norm_pair_rope_*: Muse Spark's q/k RMSNorm (no weight), the
  query scale, then bf16 pair RoPE through int32 views: each (x[2i], x[2i+1])
  bf16 pair is read and written as one int32 word (view(torch.int32)).

idx is a route map: every (token, k) owns its own row. After each merge its
generator is set to a permutation (see FULL_RANGE_INDEX_GENS).

infer = no_grad forward; train = forward + a real backward.

Usage:
    python scripts/capture_torchtitan.py --corpus-root repros \
        [--cases moe_gather_combine_k8_d4096,...] [--modes infer,train] [--gpu 0]
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MOE_INFER_T = (16384, 2048, 64)
MOE_TRAIN_T = (16384, 4096)
ROPE_INFER_T = (65536, 16384, 2048, 64)
ROPE_TRAIN_T = (16384, 4096)
RMSNORM_WIDE_TRAIN_T = (262144, 65536, 16384)
NORM_INFER_T = (16384, 2048, 64)
NORM_TRAIN_T = (16384, 8192, 4096)
LOSS_TRAIN_T = (16384, 4096)
RESIDUAL_INFER_T = (16384, 2048, 64)
RESIDUAL_TRAIN_T = (16384, 4096)
COMBINE_INFER_T = (65536, 16384, 4096)
ROPE_CAT_TRAIN_T = (16384, 4096)
TRAIN_T = (16384, 4096)
# One T per mode: arange(T) bakes T into the graph, so each T would be its own canonical repro.
PLE_CONV_T = (16384,)
# One optimizer step: the parameter shapes do not depend on T.
OPTIMIZER_T = (1,)
# Decode token counts: 0.25, 4 and 64 routed rows per expert with 256 experts and top-8.
MOE_DECODE_T = (8, 128, 2048)


def rmsnorm_fn(x, weight):
    return F.rms_norm(x, (x.shape[-1],), weight, 1e-6)


def offset_rms_norm(x, w):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
    return ((1.0 + w.float()) * xf).to(x.dtype)


def softmax_weighted_sum(scores, stack):
    n = stack.size(1)
    probs = F.pad(torch.softmax(scores, dim=-1), (0, 8 - n))
    out = probs[:, 0:1] * stack[:, 0].float()
    for i in range(1, 8):
        out = out + probs[:, i : i + 1] * stack.select(1, torch.sym_min(i, n - 1)).float()
    return out.to(stack.dtype)


def cross_entropy_and_logsumexp(pred, labels):
    logits = pred.float()
    lse = torch.logsumexp(logits, dim=-1)
    target = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return (lse - target).sum() + 1e-4 * lse.square().sum()



def logprobs_and_entropy(pred, labels):
    logits = pred.float()
    log_probs = F.log_softmax(logits, dim=-1)
    target_lp = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    return target_lp.sum() + 0.01 * entropy.sum()

def residual_weighted_sum(scores, stack, partial):
    probs = torch.softmax(scores, dim=-1)
    out = (probs[:, :-1, None] * stack.float()).sum(dim=1) + probs[:, -1:] * partial.float()
    return out.to(stack.dtype)


def residual_weighted_sum_bounded(scores, stack, partial):
    torch._check(stack.size(1) <= 8)
    return residual_weighted_sum(scores, stack, partial)


def moe_combine_unrolled(rows, idx, scores):
    T, K = scores.shape
    x = rows[idx].view(T, K, -1)
    out = x[:, 0].float() * scores[:, 0:1]
    for k in range(1, K):
        out = out + x[:, k].float() * scores[:, k : k + 1]
    return out.to(rows.dtype)


def rotate_pairs(x, cos, sin):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).type_as(x)


def inverse_partial_rope(o, cos, sin):
    nope, rope = torch.split(o, [o.shape[-1] - 2 * cos.shape[-1], 2 * cos.shape[-1]], dim=-1)
    return torch.cat([nope, rotate_pairs(rope, cos, -sin)], dim=-1)


def q_norm_partial_rope(q, cos, sin):
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6)
    nope, rope = torch.split(q, [q.shape[-1] - 2 * cos.shape[-1], 2 * cos.shape[-1]], dim=-1)
    return torch.cat([nope, rotate_pairs(rope, cos, sin)], dim=-1)


def cross_entropy_loss(pred, labels):
    return F.cross_entropy(pred.float(), labels)


def residual_inputs(N, D):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        scores = torch.randn(T, N + 1, device="cuda", generator=g)
        stack = torch.randn(T, N, D, device="cuda", generator=g).bfloat16()
        partial = torch.randn(T, D, device="cuda", generator=g).bfloat16()
        return [t.requires_grad_(requires_grad) for t in (scores, stack, partial)]
    return make


def partial_rope_inputs(H, D, R):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(T, H, D, device="cuda", generator=g).bfloat16()
        angles = torch.randn(T, 1, R // 2, device="cuda", generator=g)
        return [x.requires_grad_(requires_grad), angles.cos(), angles.sin()]
    return make


def rmsnorm_inputs(D):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(T, D, device="cuda", generator=g).bfloat16()
        w = (torch.randn(D, device="cuda", generator=g) * 0.1).bfloat16()
        return [x.requires_grad_(requires_grad), w.requires_grad_(requires_grad)]
    return make


def stack_inputs(N, D):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        scores = torch.randn(T, N, device="cuda", generator=g)
        stack = torch.randn(T, N, D, device="cuda", generator=g).bfloat16()
        return [scores.requires_grad_(requires_grad), stack.requires_grad_(requires_grad)]
    return make


def loss_inputs(V):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        pred = torch.randn(T, V, device="cuda", generator=g).bfloat16()
        labels = torch.randint(0, V, (T,), device="cuda", generator=g)
        return [pred.requires_grad_(requires_grad), labels]
    return make


def gather_combine(rows, idx, scores):
    T, K = idx.shape
    x = rows[idx.flatten()].view(T, K, rows.shape[-1]).float()
    return (x * scores[..., None]).sum(1).to(rows.dtype)


def dispatch_bwd_sum(rows, idx):
    T, K = idx.shape
    x = rows[idx.flatten()].view(T, K, rows.shape[-1]).float()
    return x.sum(1).to(rows.dtype)


def rope_castfirst(x, cos, sin):
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    real = (a * cos - b * sin).to(x.dtype)
    imag = (a * sin + b * cos).to(x.dtype)
    return torch.stack((real, imag), -1).flatten(-2)


def moe_inputs(K, D, with_scores):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        rows = torch.randn(T * K, D, device="cuda", generator=g).bfloat16()
        idx = torch.randperm(T * K, device="cuda", generator=g).view(T, K)
        args = [rows.requires_grad_(requires_grad), idx]
        if with_scores:
            scores = torch.rand(T, K, device="cuda", generator=g)
            args.append(scores.requires_grad_(requires_grad))
        return args
    return make


def rope_inputs(H, D):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(T, H, D, device="cuda", generator=g).bfloat16()
        freqs = torch.rand(T, 1, D // 2, device="cuda", generator=g) * 6.28
        return [x.requires_grad_(requires_grad), freqs.cos(), freqs.sin()]
    return make



def attention_sink_rescale(out, lse, sinks):
    sinks = sinks.view(*([1] * (lse.ndim - 1)), -1)
    sink_scale = torch.sigmoid(lse - sinks).unsqueeze(-1)
    return out * sink_scale.to(out.dtype)


def attention_sink_inputs(H, D):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        out = torch.randn(T, H, D, device="cuda", generator=g).bfloat16()
        lse = torch.randn(T, H, device="cuda", generator=g)
        sinks = torch.randn(H, device="cuda", generator=g)
        return [
            out.requires_grad_(requires_grad),
            lse.requires_grad_(requires_grad),
            sinks.requires_grad_(requires_grad),
        ]
    return make


def grouped_offset_rms_norm(x, w, group_size):
    x_TSD = x.unflatten(-1, (-1, group_size)).float()
    normed = F.rms_norm(x_TSD, (group_size,), None, 1e-6)
    return (normed.flatten(-2) * (1 + w.float())).to(x.dtype)


def fp64_rms_norm(x, w):
    xd = x.double()
    out = xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + 1e-6) * w.double()
    return out.to(x.dtype)


def gated_rms_norm(x, gate, w):
    normed = F.rms_norm(x.float(), (x.shape[-1],), w.float(), 1e-6)
    return (normed * F.silu(gate.float())).to(x.dtype)


def input_dtype_sigmoid_gated_rms_norm(x, gate, w):
    normed = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6).to(x.dtype) * w
    return (normed * torch.sigmoid(gate.float())).to(x.dtype)


def input_scaled_rms_norm(x, w):
    return F.rms_norm((w + 1.0) * x, (x.shape[-1],), None, 1e-8).to(x.dtype)


def mla_q_rope(q, k_pe, cos, sin):
    q_nope, q_pe = torch.split(q, [q.shape[-1] - k_pe.shape[-1], k_pe.shape[-1]], dim=-1)
    return torch.cat([q_nope, rotate_pairs(q_pe, cos, sin)], dim=-1), rotate_pairs(k_pe.unsqueeze(1), cos, sin)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def cos_sin_rope(q, k, cache):
    cos, sin = cache.chunk(2, dim=-1)
    q_out = q.float() * cos + rotate_half(q.float()) * sin
    k_out = k.float() * cos + rotate_half(k.float()) * sin
    return q_out.type_as(q), k_out.type_as(k)


def qk_norm_rope(qkv, q_weight, k_weight, cache, heads_per_kv):
    # qkv is grouped by KV head: [T, n_kv_heads * (heads_per_kv + 2) * head_dim].
    head_dim = q_weight.shape[0]
    q, k, v = qkv.unflatten(-1, (-1, heads_per_kv + 2, head_dim)).split([heads_per_kv, 1, 1], dim=-2)
    q, k, v = (t.reshape(qkv.shape[0], -1, head_dim).contiguous() for t in (q, k, v))
    q = F.rms_norm(q, (head_dim,), q_weight, 1e-6)
    k = F.rms_norm(k, (head_dim,), k_weight, 1e-6)
    q, k = cos_sin_rope(q, k, cache)
    return q, k, v


def swiglu(gate_up):
    gate, up = gate_up.unbind(-2)
    return F.silu(gate) * up


def ple_gate(key, x, value, w_key, w_query, w_conv, group_size):
    num_streams = key.shape[-1] // group_size
    key_TSD = grouped_offset_rms_norm(key, w_key, group_size).unflatten(-1, (num_streams, group_size))
    query_TSD = grouped_offset_rms_norm(x, w_query, group_size).unflatten(-1, (num_streams, group_size))
    score = (key_TSD * query_TSD).sum(-1) * group_size**-0.5
    score = score.abs().clamp_min(1e-6).sqrt() * score.sign()
    gated = (score.sigmoid().unsqueeze(-1) * value.unsqueeze(-2)).flatten(-2)
    return gated, grouped_offset_rms_norm(gated, w_conv, group_size)


def ple_conv(gated, normed, starts, conv_weight, dilation):
    indices = torch.arange(gated.shape[0], device=gated.device)
    kernel_size = conv_weight.shape[-1]
    # Start from the first tap: a zeros start leaves a dead full() in the graph.
    conv = None
    for tap in range(kernel_size):
        source = indices - (kernel_size - 1 - tap) * dilation
        shifted = normed[source.clamp_min(0)].float() * (source >= starts).unsqueeze(-1)
        term = shifted * conv_weight[:, 0, tap].float()
        conv = term if conv is None else conv + term
    return gated + F.silu(conv.to(gated.dtype))


def mhc_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, iters=20, eps=1e-6):
    pre, post, comb = mixes.split([hc_mult, hc_mult, hc_mult * hc_mult], dim=-1)
    comb = comb.unflatten(-1, (hc_mult, hc_mult))
    pre = torch.sigmoid(pre * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(post * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult])
    comb = comb * hc_scale[2] + hc_base[2 * hc_mult :].view(hc_mult, hc_mult)
    comb = torch.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def hc_post(x, residual, post, comb):
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=1)
    return y.type_as(x)


def tensor_inputs(*specs):
    """Inputs from (shape with "T" for the token count, dtype, scale, grad) specs; all grads off at infer."""
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        args = []
        for shape, dtype, scale, grad in specs:
            shape = [T if dim == "T" else dim for dim in shape]
            t = (torch.randn(shape, device="cuda", generator=g) * scale).to(dtype)
            args.append(t.requires_grad_(requires_grad and grad))
        return args
    return make


def rope_cache_inputs(*specs, head_dim):
    """`tensor_inputs` plus a [T, 1, 2 * head_dim] cos/sin cache, as CosSinRoPE stores it."""
    def make(T, requires_grad):
        args = tensor_inputs(*specs)(T, requires_grad)
        g = torch.Generator(device="cuda").manual_seed(1)
        angles = torch.rand(T, 1, head_dim // 2, device="cuda", generator=g) * 6.28
        angles = torch.cat([angles, angles], dim=-1)
        return args + [torch.cat([angles.cos(), angles.sin()], dim=-1)]
    return make


def ple_conv_inputs(C, kernel_size):
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        gated = torch.randn(T, C, device="cuda", generator=g).bfloat16()
        normed = torch.randn(T, C, device="cuda", generator=g).bfloat16()
        # each token's document start, for documents of 1024 tokens
        starts = torch.arange(T, device="cuda") // 1024 * 1024
        # bf16, as FSDP mixed precision casts conv1d.weight
        conv_weight = (torch.randn(C, 1, kernel_size, device="cuda", generator=g) * 0.1).bfloat16()
        return [
            gated.requires_grad_(requires_grad),
            normed.requires_grad_(requires_grad),
            starts,
            conv_weight.requires_grad_(requires_grad),
        ]
    return make


def pair_rope_inputs(*specs, num_pairs):
    """`tensor_inputs` plus [T, 1, num_pairs] cos and sin, as ComplexRoPE's cache gives them."""
    def make(T, requires_grad):
        args = tensor_inputs(*specs)(T, requires_grad)
        g = torch.Generator(device="cuda").manual_seed(1)
        angles = torch.rand(T, 1, num_pairs, device="cuda", generator=g) * 6.28
        return args + [angles.cos(), angles.sin()]
    return make


def moe_combine_bwd_evict(table, idx, dy, w):
    g = table[idx]
    return (g.float() * dy.float()).sum(dim=-1), g * w


def moe_combine_bwd_evict_inputs(K, D):
    def make(T, requires_grad=False):
        torch.manual_seed(0)
        table = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
        idx = torch.randint(0, T, (T * K,), device="cuda", dtype=torch.int64)
        dy = torch.randn(T * K, D, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(T * K, 1, device="cuda", dtype=torch.bfloat16)
        return (table, idx, dy, w)
    return make


def gdn_causal_conv1d(x, weight):
    # TorchTitan Qwen3.5 / KDA GatedDeltaNet causal depthwise Conv1d (groups == C, kW == 4).
    x_pad = F.pad(x, (3, 0))
    return F.conv1d(x_pad, weight, bias=None, stride=1, padding=0, dilation=1, groups=x.shape[1])


def gdn_causal_conv1d_inputs(C, kW=4):
    def make(T, requires_grad=False):
        torch.manual_seed(0)
        x = torch.randn(1, C, T, device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)
        w = torch.randn(C, 1, kW, device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)
        return (x, w)
    return make


def moe_router_gather_norm(logits, idx):
    # TorchTitan MoE router score normalization over top-K selected experts;
    # backward lowers to scatter_add(dim=-1, idx, grad) into [T, E].
    probs = torch.sigmoid(logits.float())
    vals = torch.gather(probs, -1, idx)
    return (vals / (vals.sum(dim=-1, keepdim=True) + 1e-6)).to(logits.dtype)


def moe_router_gather_inputs(E, K):
    def make(T, requires_grad=False):
        torch.manual_seed(0)
        logits = torch.randn(T, E, device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)
        idx = torch.argsort(torch.rand(T, E, device="cuda"), dim=-1)[:, :K].contiguous()
        return (logits, idx)
    return make


def block_permute(x, block_size):
    """[B, S, D] -> [B * S / block_size, block_size, D]; row i * B + b holds block i of batch b."""
    return torch.cat(x.split(block_size, dim=1), dim=0)


def silu_block_permute(x, block_size):
    return block_permute(F.silu(x), block_size)


def sibling_linears(x, w1, w2):
    return F.linear(x, w1), F.linear(x, w2)


def adamw_step(optimizer):
    optimizer.step()


def adamw_inputs(*param_specs):
    """A torch.optim.AdamW(foreach=True) with TorchTitan's default hyperparameters over (shape, dtype) params."""
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        params = []
        for shape, dtype in param_specs:
            param = torch.nn.Parameter((torch.randn(shape, device="cuda", generator=g) * 0.02).to(dtype))
            param.grad = (torch.randn(shape, device="cuda", generator=g) * 1e-3).to(dtype)
            params.append(param)
        optimizer = torch.optim.AdamW(params, lr=8e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, foreach=True)
        return [optimizer]
    return make


# wq, wk, wv, wo, w1, w2, w3 in bf16; the attention and FFN norm weights in fp32.
LLAMA3_8B_LAYER_PARAMS = (
    ([4096, 4096], torch.bfloat16), ([1024, 4096], torch.bfloat16), ([1024, 4096], torch.bfloat16),
    ([4096, 4096], torch.bfloat16), ([14336, 4096], torch.bfloat16), ([4096, 14336], torch.bfloat16),
    ([14336, 4096], torch.bfloat16), ([4096], torch.float32), ([4096], torch.float32),
)


def gain_center_rms_norm(x, w, gain_center):
    return F.rms_norm(x, (x.shape[-1],), w + gain_center, 1e-5)


def strided_qk_rms_norm(qkv, q_weight, k_weight, num_heads):
    # Flux's rearrange(qkv, "B L (K H D) -> K B L H D", K=3): q, k and v are strided [B, L, H, D] views.
    q, k, v = qkv.unflatten(-1, (3, num_heads, -1)).unbind(2)
    q = F.rms_norm(q, (q.shape[-1],), q_weight, 1e-5)
    k = F.rms_norm(k, (k.shape[-1],), k_weight, 1e-5)
    # v is returned so the backward builds d(qkv) from dq, dk and dv, as in the model.
    return q, k, v


def gathered_cache_rope(q, k, cache, positions):
    cos_sin = cache[positions].view(q.shape[0], 1, -1).unflatten(-1, (-1, 2))
    cos, sin = cos_sin[..., 0], cos_sin[..., 1]
    return rotate_pairs(q, cos, sin), rotate_pairs(k, cos, sin)


def gathered_cache_rope_inputs(num_heads, num_kv_heads, head_dim, num_cached_positions, doc_len):
    """q [T, H, D], k [T, H_kv, D], ComplexRoPE's cache as real [P, D] (cos, sin pairs), positions.

    Positions restart every doc_len tokens, as in packed documents.
    """
    def make(T, requires_grad):
        q, k = tensor_inputs(
            (["T", num_heads, head_dim], torch.bfloat16, 1.0, True),
            (["T", num_kv_heads, head_dim], torch.bfloat16, 1.0, True),
        )(T, requires_grad)
        g = torch.Generator(device="cuda").manual_seed(1)
        angles = torch.rand(num_cached_positions, head_dim // 2, device="cuda", generator=g) * 6.28
        cache = torch.stack([angles.cos(), angles.sin()], dim=-1).flatten(-2)
        positions = torch.arange(T, device="cuda") % doc_len
        return [q, k, cache, positions]
    return make


def flux_axis_rope(pos, dim, theta):
    scale = torch.arange(0, dim, 2, dtype=pos.dtype, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.unflatten(-1, (2, 2)).float()


def flux_embed_nd(ids, axes_dim, theta):
    emb = torch.cat([flux_axis_rope(ids[..., i], axes_dim[i], theta) for i in range(ids.shape[-1])], dim=-3)
    return emb.unsqueeze(2)


def newton_schulz(update, ns_steps=5, a=3.4445, b=-4.7750, c=2.0315, eps=1e-7):
    """DistMuon's approximate polar factor of each [rows, cols] matrix, rows <= cols, in bf16."""
    result = update.to(dtype=torch.bfloat16, copy=True)
    norm = result.norm(dim=(-2, -1), keepdim=True)
    result.div_(norm.clamp_min(eps))

    matrices = result.reshape(-1, *result.shape[-2:])
    for _ in range(ns_steps):
        gram = matrices @ matrices.transpose(-2, -1)
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        matrices = torch.baddbmm(matrices, gram_update, matrices, beta=a)
    return matrices.reshape(result.shape)


def moe_expert_grouped_mm(x, hidden, w13, w2, offsets):
    """The w13 and w2 GEMMs of routed experts: expert 0 owns rows 0:offsets[0], expert e rows offsets[e - 1]:offsets[e]."""
    gate_up = torch._grouped_mm(x, w13.transpose(-2, -1), offs=offsets)
    out = torch._grouped_mm(hidden, w2.transpose(-2, -1), offs=offsets)
    return gate_up, out


def moe_grouped_mm_inputs(num_experts, dim, hidden_dim, top_k):
    """Expert-sorted rows of T tokens, w13 [E, 2F, D], w2 [E, D, F] and cumulative rows per expert.

    Example (E=4, T=2, top_k=2): expert ids [2, 0, 2, 3] -> rows per expert [1, 0, 2, 1] -> offsets [1, 1, 3, 4].
    """
    def make(T, requires_grad):
        g = torch.Generator(device="cuda").manual_seed(0)
        rows = T * top_k
        x = torch.randn(rows, dim, device="cuda", generator=g).bfloat16()
        hidden = torch.randn(rows, hidden_dim, device="cuda", generator=g).bfloat16()
        w13 = (torch.randn(num_experts, 2 * hidden_dim, dim, device="cuda", generator=g) * 0.02).bfloat16()
        w2 = (torch.randn(num_experts, dim, hidden_dim, device="cuda", generator=g) * 0.02).bfloat16()
        expert_ids = torch.randint(0, num_experts, (rows,), device="cuda", generator=g)
        offsets = torch.bincount(expert_ids, minlength=num_experts).cumsum(0).to(torch.int32)
        return [x, hidden, w13, w2, offsets]
    return make


class RotatePairsBf16(torch.autograd.Function):
    """Rotate each bf16 (x[2i], x[2i + 1]) pair by (cos[i], sin[i]), reading and writing a pair as one int32.

    A bf16 shifted into the high 16 bits of an int32 is its exact fp32. The backward rotates by -sin.
    The shifts call torch.bitwise_left_shift: the full-graph loader rejects the dunder op that `<<` records.
    """

    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return RotatePairsBf16.rotate(x, cos, sin)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return RotatePairsBf16.rotate(grad, cos, -sin), None, None

    @staticmethod
    def rotate(x, cos, sin):
        pairs = x.view(torch.int32)
        x_real = torch.bitwise_left_shift(pairs, 16).view(torch.float32)
        x_imag = (pairs & ~0xFFFF).view(torch.float32)
        real = (x_real * cos - x_imag * sin).to(torch.bfloat16)
        imag = (x_real * sin + x_imag * cos).to(torch.bfloat16)
        low = real.view(torch.int16).to(torch.int32) & 0xFFFF
        high = torch.bitwise_left_shift(imag.view(torch.int16).to(torch.int32), 16)
        return (low | high).view(torch.bfloat16)


def qk_norm_pair_rope(qkv, cos, sin, heads_per_kv, query_scale):
    # qkv is grouped by KV head: [T, n_kv_heads * (heads_per_kv + 2) * head_dim].
    head_dim = 2 * cos.shape[-1]
    q, k, v = qkv.unflatten(-1, (-1, heads_per_kv + 2, head_dim)).split([heads_per_kv, 1, 1], dim=-2)
    q, k, v = (t.reshape(qkv.shape[0], -1, head_dim).contiguous() for t in (q, k, v))
    q = F.rms_norm(q, (head_dim,), None, 1e-5) * query_scale
    k = F.rms_norm(k, (head_dim,), None, 1e-5)
    return RotatePairsBf16.apply(q, cos, sin), RotatePairsBf16.apply(k, cos, sin), v


# name: (fn, make_inputs, infer T, train T)
CASES = {
    "moe_gather_combine_k8_d4096": (gather_combine, lambda: moe_inputs(8, 4096, True), MOE_INFER_T, MOE_TRAIN_T),
    "moe_gather_combine_k16_d7168": (gather_combine, lambda: moe_inputs(16, 7168, True), MOE_INFER_T, MOE_TRAIN_T),
    "moe_dispatch_bwd_sum_k8_d4096": (dispatch_bwd_sum, lambda: moe_inputs(8, 4096, False), MOE_INFER_T, MOE_TRAIN_T),
    "moe_dispatch_bwd_sum_k16_d7168": (dispatch_bwd_sum, lambda: moe_inputs(16, 7168, False), MOE_INFER_T, MOE_TRAIN_T),
    "llama3_8b_interleaved_rope": (rope_castfirst, lambda: rope_inputs(32, 128), ROPE_INFER_T, ROPE_TRAIN_T),
    "muse_spark_interleaved_rope": (rope_castfirst, lambda: rope_inputs(128, 64), ROPE_INFER_T, ROPE_TRAIN_T),
    "rmsnorm_wide_d7168": (rmsnorm_fn, lambda: rmsnorm_inputs(7168), (16384,), RMSNORM_WIDE_TRAIN_T),
    "qwen3_5_offset_rms_norm_d4096": (offset_rms_norm, lambda: rmsnorm_inputs(4096), NORM_INFER_T, NORM_TRAIN_T),
    "kimi_k3_softmax_weighted_sum_n7_d7168": (softmax_weighted_sum, lambda: stack_inputs(7, 7168), (16384, 2048, 64), ()),
    "cross_entropy_and_logsumexp_v151936": (cross_entropy_and_logsumexp, lambda: loss_inputs(151936), (), LOSS_TRAIN_T),
    "logprobs_and_entropy_v151936": (logprobs_and_entropy, lambda: loss_inputs(151936), (), LOSS_TRAIN_T),
    "kimi_k3_residual_sum_bounded_n7_d7168": (residual_weighted_sum_bounded, lambda: residual_inputs(7, 7168), (), RESIDUAL_TRAIN_T),
    "kimi_k3_residual_sum_dynamic_t_n7_d7168": (residual_weighted_sum, lambda: residual_inputs(7, 7168), RESIDUAL_INFER_T, ()),
    "qwen3_5_moe_combine_dynamic_t_k8_d2048": (moe_combine_unrolled, lambda: moe_inputs(8, 2048, True), COMBINE_INFER_T, ()),
    "deepseek_v4_inverse_partial_rope_h64_d512": (inverse_partial_rope, lambda: partial_rope_inputs(64, 512, 64), (), ROPE_CAT_TRAIN_T),
    "deepseek_v4_q_norm_partial_rope_h64_d512": (q_norm_partial_rope, lambda: partial_rope_inputs(64, 512, 64), (), ROPE_CAT_TRAIN_T),
    "cross_entropy_v129280": (cross_entropy_loss, lambda: loss_inputs(129280), (), LOSS_TRAIN_T),
    "gpt_oss_attention_sink_h64_d64": (attention_sink_rescale, lambda: attention_sink_inputs(64, 64), (), (16384, 4096)),
    "flash_next_grouped_offset_rms_norm_s4_d2560": (partial(grouped_offset_rms_norm, group_size=2560), lambda: rmsnorm_inputs(10240), NORM_INFER_T, TRAIN_T),
    "higher_precision_fp64_rms_norm_d7168": (fp64_rms_norm, lambda: rmsnorm_inputs(7168), NORM_INFER_T, TRAIN_T),
    "qwen3_5_gated_rms_norm_h16_d128": (gated_rms_norm, lambda: tensor_inputs((["T", 16, 128], torch.bfloat16, 1.0, True), (["T", 16, 128], torch.bfloat16, 1.0, True), ([128], torch.float32, 1.0, True)), NORM_INFER_T, TRAIN_T),
    "flash_next_input_dtype_gated_rms_norm_h48_d128": (input_dtype_sigmoid_gated_rms_norm, lambda: tensor_inputs((["T", 48, 128], torch.bfloat16, 1.0, True), (["T", 48, 128], torch.bfloat16, 1.0, True), ([128], torch.bfloat16, 1.0, True)), NORM_INFER_T, TRAIN_T),
    "muse_spark_input_scaled_rms_norm_d8192": (input_scaled_rms_norm, lambda: rmsnorm_inputs(8192), NORM_INFER_T, TRAIN_T),
    "deepseek_v3_mla_q_rope_h128": (mla_q_rope, lambda: pair_rope_inputs((["T", 128, 192], torch.bfloat16, 1.0, True), (["T", 64], torch.bfloat16, 1.0, True), num_pairs=32), NORM_INFER_T, TRAIN_T),
    "qwen3_cos_sin_rope_h32_kv4_d128": (cos_sin_rope, lambda: rope_cache_inputs((["T", 32, 128], torch.bfloat16, 1.0, True), (["T", 4, 128], torch.bfloat16, 1.0, True), head_dim=128), ROPE_INFER_T, ROPE_TRAIN_T),
    "qwen3_qk_norm_rope_h32_kv4_d128": (partial(qk_norm_rope, heads_per_kv=8), lambda: rope_cache_inputs((["T", 5120], torch.bfloat16, 1.0, True), ([128], torch.bfloat16, 1.0, True), ([128], torch.bfloat16, 1.0, True), head_dim=128), ROPE_INFER_T, ROPE_TRAIN_T),
    "swiglu_f18432": (swiglu, lambda: tensor_inputs((["T", 2, 18432], torch.bfloat16, 1.0, True)), NORM_INFER_T, TRAIN_T),
    "flash_next_ple_gate_s4_d2560": (partial(ple_gate, group_size=2560), lambda: tensor_inputs((["T", 10240], torch.bfloat16, 1.0, True), (["T", 10240], torch.bfloat16, 1.0, True), (["T", 2560], torch.bfloat16, 1.0, True), ([10240], torch.bfloat16, 0.1, True), ([10240], torch.bfloat16, 0.1, True), ([10240], torch.bfloat16, 0.1, True)), NORM_INFER_T, TRAIN_T),
    "flash_next_ple_conv_s4_d2560_k4": (partial(ple_conv, dilation=3), lambda: ple_conv_inputs(10240, 4), PLE_CONV_T, PLE_CONV_T),
    "deepseek_v4_mhc_sinkhorn_m4": (mhc_sinkhorn, lambda: tensor_inputs((["T", 24], torch.float32, 1.0, True), ([3], torch.float32, 1.0, True), ([24], torch.float32, 1.0, True)), NORM_INFER_T, TRAIN_T),
    "deepseek_v4_hc_post_m4_d4096": (hc_post, lambda: tensor_inputs((["T", 4096], torch.bfloat16, 1.0, True), (["T", 4, 4096], torch.bfloat16, 1.0, True), (["T", 4], torch.float32, 1.0, True), (["T", 4, 4], torch.float32, 1.0, True)), NORM_INFER_T, TRAIN_T),
    "moe_combine_bwd_evict_k8_d4096": (moe_combine_bwd_evict, lambda: moe_combine_bwd_evict_inputs(8, 4096), (4096, 2048), ()),
    "moe_combine_bwd_evict_k6_d7168": (moe_combine_bwd_evict, lambda: moe_combine_bwd_evict_inputs(6, 7168), (4096,), ()),
    "qwen3_5_gdn_causal_conv1d_c4096_k4": (gdn_causal_conv1d, lambda: gdn_causal_conv1d_inputs(4096, 4), (8192, 4096), (8192, 4096)),
    "moe_router_topk_bwd_e256_k8": (moe_router_gather_norm, lambda: moe_router_gather_inputs(256, 8), (16384, 4096), (16384, 4096)),
    "moe_router_topk_bwd_e128_k4": (moe_router_gather_norm, lambda: moe_router_gather_inputs(128, 4), (16384, 4096), (16384, 4096)),
    "deepseek_v3_mxfp8_block_permute_b2_d7168": (partial(block_permute, block_size=8), lambda: tensor_inputs(([2, "T", 7168], torch.bfloat16, 1.0, True)), (2048,), (2048,)),
    "deepseek_v3_mxfp8_silu_block_permute_b2_d7168": (partial(silu_block_permute, block_size=8), lambda: tensor_inputs(([2, "T", 7168], torch.bfloat16, 1.0, True)), (2048,), (2048,)),
    "flash_next_gated_residual_linears_c10240_r320_s4": (sibling_linears, lambda: tensor_inputs((["T", 10240], torch.bfloat16, 1.0, True), ([320, 10240], torch.bfloat16, 0.01, True), ([4, 10240], torch.bfloat16, 0.01, True)), (), (2048,)),
    "kimi_k3_1_dsa_indexer_linears_d7168_e128_i32": (sibling_linears, lambda: tensor_inputs((["T", 7168], torch.bfloat16, 1.0, False), ([128, 7168], torch.bfloat16, 0.01, True), ([32, 7168], torch.bfloat16, 0.01, True)), (), (8192, 4096)),
    "adamw_foreach_llama3_8b_layer_bf16_fp32": (adamw_step, lambda: adamw_inputs(*LLAMA3_8B_LAYER_PARAMS), OPTIMIZER_T, ()),
    "muse_glimmer_gain_center_rms_norm_d6656": (partial(gain_center_rms_norm, gain_center=1.0), lambda: rmsnorm_inputs(6656), (), TRAIN_T),
    "flux_strided_qk_rms_norm_h24_d128": (partial(strided_qk_rms_norm, num_heads=24), lambda: tensor_inputs(([2, "T", 3 * 24 * 128], torch.bfloat16, 1.0, True), ([128], torch.bfloat16, 1.0, True), ([128], torch.bfloat16, 1.0, True)), (), (1536, 1024)),
    "llama3_8b_gathered_cache_rope_h32_kv8_d128": (gathered_cache_rope, lambda: gathered_cache_rope_inputs(32, 8, 128, 8192, 2048), (), ROPE_TRAIN_T),
    "flux_embed_nd_rope_d16_56_56": (partial(flux_embed_nd, axes_dim=(16, 56, 56), theta=10_000), lambda: tensor_inputs(([2, "T", 3], torch.float32, 32.0, False)), (1536, 768), ()),
    "dist_muon_newton_schulz_b128_m512_n2048": (newton_schulz, lambda: tensor_inputs(([128, 512, 2048], torch.float32, 1.0, False)), OPTIMIZER_T, ()),
    "qwen3_5_moe_grouped_mm_e256_k8_d2048_f512": (moe_expert_grouped_mm, lambda: moe_grouped_mm_inputs(256, 2048, 512, 8), MOE_DECODE_T, ()),
    # Muse Spark 816B-A42B: 128 q heads, 16 kv heads, head_dim 64, query scale 43.784 / sqrt(64).
    "muse_spark_qk_norm_pair_rope_h128_kv16_d64": (partial(qk_norm_pair_rope, heads_per_kv=8, query_scale=43.7840518911 / 8), lambda: pair_rope_inputs((["T", 10240], torch.bfloat16, 1.0, True), num_pairs=32), NORM_INFER_T, TRAIN_T),
}
# Cases compiled without fullgraph: Optimizer.step() graph-breaks around its grad-mode switch.
NOT_FULLGRAPH_CASES = {"adamw_foreach_llama3_8b_layer_bf16_fp32"}
# name: the dim to mark dynamic in each input (None = static); other cases compile fully static
DYNAMIC_DIMS = {
    "kimi_k3_softmax_weighted_sum_n7_d7168": (1, 1),
    "kimi_k3_residual_sum_bounded_n7_d7168": (1, 1, None),
    "kimi_k3_residual_sum_dynamic_t_n7_d7168": (0, 0, 0),
    "qwen3_5_moe_combine_dynamic_t_k8_d2048": (0, 0, 0),
}


# name: the generator for each integer input whose id range equals its element count.
# MoE route maps are permutations; the PLE conv's tap rows clamp_min(arange(T) - shift, 0) are sorted.
FULL_RANGE_INDEX_GENS = {
    "moe_gather_combine_k8_d4096": "perm",
    "moe_gather_combine_k16_d7168": "perm",
    "moe_dispatch_bwd_sum_k8_d4096": "perm",
    "moe_dispatch_bwd_sum_k16_d7168": "perm",
    "qwen3_5_moe_combine_dynamic_t_k8_d2048": "perm",
    "flash_next_ple_conv_s4_d2560_k4": "sorted",
}


def set_full_range_index_gens(corpus_root: Path, model_key: str, kind: str) -> int:
    """Redraw this model's full-range integer inputs as permutations or sorted ids.

    The capture records an integer input whose id range equals its element count
    as ["index", 0, N]: uniform ids drawn with replacement, which add duplicate
    rows to the gathers and atomic conflicts to the backward index_put.
    kind "perm" writes ["perm", N]; kind "sorted" writes ["runs", 0, N, N, N, 1],
    N sorted distinct ids (arange(N)). Later merges keep both over "index"
    (merge_captures._upgrade_runs_gens). A point shared with another model
    changes for every model on it, the same optimistic rule _upgrade_runs_gens
    uses. Returns the inputs changed.
    """
    from full_graph_harness import _OneLine, dumps_with_onelines
    from merge_captures import _atomic_write_text

    changed = 0
    for path in sorted((corpus_root / "canonical").glob("*/shapes.json")):
        data = json.loads(path.read_text())
        hits = 0
        for point in data.get("points", []):
            if model_key not in point.get("models", {}):
                continue
            for entry in point.get("inputs") or []:
                gen = entry[2].get("gen") if len(entry) > 2 and isinstance(entry[2], dict) else None
                if gen and gen[0] == "index" and gen[1] == 0 and gen[2] == math.prod(entry[0]):
                    entry[2]["gen"] = ["perm", gen[2]] if kind == "perm" else ["runs", 0, gen[2], gen[2], gen[2], 1]
                    hits += 1
        if hits:
            for point in data["points"]:
                if isinstance(point.get("inputs"), list):
                    point["inputs"] = [_OneLine(e) for e in point["inputs"]]
            _atomic_write_text(path, dumps_with_onelines(data) + "\n")
            changed += hits
    return changed


# name: high. Each float input is drawn as integers in [0, high) instead of randn.
# AdamW's exp_avg_sq feeds a sqrt and each step feeds (1 - beta2**step) ** 0.5: randn makes NaNs.
NONNEGATIVE_FLOAT_GENS = {"adamw_foreach_llama3_8b_layer_bf16_fp32": 8}
FLOAT_DTYPES = {"f16", "bf16", "f32", "f64"}


def set_nonnegative_float_gens(corpus_root: Path, model_key: str, high: int) -> int:
    """Write gen ["index", 0, high] on this model's float inputs, in its canonical points and full graphs.

    Example: [[4096], "f32"] -> [[4096], "f32", {"gen": ["index", 0, 8]}], values 0.0 to 7.0.
    Returns the inputs changed.
    """
    from full_graph_harness import _OneLine, _dumps_compact_entries, dumps_with_onelines
    from merge_captures import _atomic_write_text

    def set_gens(entries) -> int:
        hits = 0
        for entry in entries:
            if isinstance(entry[0], list) and entry[1] in FLOAT_DTYPES:
                if len(entry) == 2:
                    entry.append({})
                entry[2]["gen"] = ["index", 0, high]
                hits += 1
        return hits

    changed = 0
    for path in sorted((corpus_root / "canonical").glob("*/shapes.json")):
        data = json.loads(path.read_text())
        hits = sum(set_gens(point["inputs"]) for point in data["points"] if model_key in point["models"])
        if hits:
            for point in data["points"]:
                point["inputs"] = [_OneLine(e) for e in point["inputs"]]
            _atomic_write_text(path, dumps_with_onelines(data) + "\n")
            changed += hits

    for path in sorted((corpus_root / "models" / model_key).glob("full_graph_*.meta.json")):
        data = json.loads(path.read_text())
        changed += set_gens(data["inputs"])
        _atomic_write_text(path, _dumps_compact_entries(data) + "\n")
    return changed


# name: position of the input holding _grouped_mm offsets. The full graphs keep its captured values:
# generated ids can end below the row count, and _grouped_mm leaves rows past offsets[-1] unwritten.
EXACT_OFFSETS_INPUTS = {"qwen3_5_moe_grouped_mm_e256_k8_d2048_f512": 4}


def set_exact_offsets(corpus_root: Path, model_key: str, offsets_per_graph: list[list[int]]) -> None:
    """Replace the generator of each full graph's int32 offsets input with its captured values.

    Example: [[256], "i32", {"gen": ["index", 0, 1025], ...}] -> [[256], "i32", {"data": [5, 9, ..., 1024], ...}]
    """
    from full_graph_harness import _dumps_compact_entries
    from merge_captures import _atomic_write_text

    paths = sorted((corpus_root / "models" / model_key).glob("full_graph_*.meta.json"))
    if len(paths) != len(offsets_per_graph):
        raise RuntimeError(f"{model_key}: {len(paths)} full graphs but {len(offsets_per_graph)} captured offsets")
    for path, offsets in zip(paths, offsets_per_graph):
        data = json.loads(path.read_text())
        entry = next(e for e in data["inputs"] if e[1] == "i32" and e[0] == [len(offsets)])
        del entry[2]["gen"]
        entry[2]["data"] = offsets
        _atomic_write_text(path, _dumps_compact_entries(data) + "\n")


def _raise_timeout(signum, frame):
    raise TimeoutError("capture timed out")


def capture_one(name: str, mode: str, corpus_root: Path, timeout_s: int) -> dict:
    from torch._inductor.utils import fresh_inductor_cache
    from capture_hook import install_capture_hook, uninstall_capture_hook
    from run_recapture import write_run_log_entry, _count_roundtrips
    from merge_captures import temporary_capture_for_merge

    fn, make_factory, infer_t, train_t = CASES[name]
    make_inputs = make_factory()
    model_name = f"torchtitan_{name}"
    t0 = time.time()
    entry = {
        "model_key": f"genai/{mode}/{model_name}",
        "suite": "genai",
        "model": model_name,
        "mode": mode,
        "status": "failed",
        "wall_time_s": 0.0,
        "region_count": 0,
        "roundtrip_summary": {"ok": 0, "failed": 0},
        "error_tail": None,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    model_dir = corpus_root / "models" / "genai" / mode / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    offsets_per_graph = []

    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(timeout_s)
    try:
        with temporary_capture_for_merge(
                corpus_root, model_name, suite="genai", mode=mode) as capture:
            install_capture_hook(
                output_dir=str(capture.capture_dir),
                label=f"genai_{model_name}_{mode}",
                graph_dir=str(model_dir),
                validate=True,
                strip_source_locations=True,
            )
            try:
                with fresh_inductor_cache():
                    for T in infer_t if mode == "infer" else train_t:
                        torch._dynamo.reset()
                        args = make_inputs(T, requires_grad=mode == "train")
                        if name in EXACT_OFFSETS_INPUTS:
                            offsets_per_graph.append(args[EXACT_OFFSETS_INPUTS[name]].tolist())
                        if name in DYNAMIC_DIMS:
                            for t, dim in zip(args, DYNAMIC_DIMS[name]):
                                if dim is not None:
                                    torch._dynamo.mark_dynamic(t, dim)
                            compiled = torch.compile(fn, fullgraph=True)
                        else:
                            compiled = torch.compile(fn, fullgraph=name not in NOT_FULLGRAPH_CASES, dynamic=False)
                        if mode == "train":
                            outs = compiled(*args)
                            outs = [o for o in (outs if isinstance(outs, tuple) else (outs,)) if o.requires_grad]
                            torch.autograd.backward(outs, [torch.randn_like(o) for o in outs])
                        else:
                            with torch.no_grad():
                                compiled(*args)
                        torch.cuda.synchronize()
                        del args
                        torch.cuda.empty_cache()
            finally:
                uninstall_capture_hook()

            # fail-hard on drops, same as run_recapture
            index_path = capture.capture_dir / "index.json"
            if index_path.exists():
                idx = json.loads(index_path.read_text())
                dropped = (idx.get("dropped", [])
                           if isinstance(idx, dict) else [])
                if dropped:
                    raise RuntimeError(
                        f"{len(dropped)} region(s) DROPPED: "
                        f"{dropped[0].get('reason', '?')[:200]}")

            n = capture.merge()
        if name in FULL_RANGE_INDEX_GENS:
            set_full_range_index_gens(corpus_root, entry["model_key"], FULL_RANGE_INDEX_GENS[name])
        if name in NONNEGATIVE_FLOAT_GENS:
            set_nonnegative_float_gens(corpus_root, entry["model_key"], NONNEGATIVE_FLOAT_GENS[name])
        if name in EXACT_OFFSETS_INPUTS:
            set_exact_offsets(corpus_root, entry["model_key"], offsets_per_graph)

        rt_ok, rt_failed = _count_roundtrips(model_dir)
        entry["status"] = "ok"
        entry["region_count"] = n
        entry["roundtrip_summary"] = {"ok": rt_ok, "failed": rt_failed}
    except Exception:  # noqa: BLE001 -- per-case isolation
        import traceback
        entry["error_tail"] = traceback.format_exc()[-1500:]
    finally:
        signal.alarm(0)
    entry["wall_time_s"] = time.time() - t0
    write_run_log_entry(corpus_root, entry)
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-root", type=Path, required=True)
    ap.add_argument("--cases", default="all")
    ap.add_argument("--modes", default="infer,train")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--timeout", type=int, default=900, help="per case and mode, seconds")
    args = ap.parse_args()

    import os
    # safe after `import torch`: CUDA isn't initialized until the first CUDA call
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

    names = list(CASES) if args.cases == "all" else [c for c in args.cases.split(",") if c]
    modes = [m for m in args.modes.split(",") if m]
    print(f"torchtitan capture: {len(names)} cases x {modes}")
    ok = failed = 0
    for name in names:
        for mode in modes:
            if not CASES[name][2 if mode == "infer" else 3]:
                continue
            e = capture_one(name, mode, args.corpus_root, args.timeout)
            ok += e["status"] == "ok"
            failed += e["status"] != "ok"
            print(f"  {name} {mode}: {e['status']} ({e['region_count']} regions, "
                  f"{e['wall_time_s']:.0f}s)"
                  + (f" — {e['error_tail'][-300:]}" if e["error_tail"] else ""))
    print(f"torchtitan: {ok} ok, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
