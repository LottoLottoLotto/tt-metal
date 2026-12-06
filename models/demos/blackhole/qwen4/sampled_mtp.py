"""Exact host-side top-K distribution builder + lossless Leviathan MTP-1 speculative sampling.

Supports:
  - J2: Exact speculative sampling (temperature, top_k, top_p, min_p) with Philox4x32-10 RNG.
  - J3: Exact repetition / presence / frequency penalties on the fast top-K path with rigorous
        tail upper-bound check and automatic exact full-vocab fallback.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import torch

_MASK32 = 0xFFFFFFFF
SAMPLING_EPS = 1e-5

# Philox4x32-10 purpose constants (matching qwen36/tt/device_sampling.py)
P_SAMPLE = 1
P_ACCEPT = 2
P_RESIDUAL = 3
P_DRAFT = 4


def philox4x32(counter: tuple[int, int, int, int], key: tuple[int, int]) -> list[int]:
    c = [int(v) & _MASK32 for v in counter]
    k0, k1 = int(key[0]) & _MASK32, int(key[1]) & _MASK32
    for _ in range(10):
        p0 = 0xD2511F53 * c[0]
        p1 = 0xCD9E8D57 * c[2]
        c = [
            ((p1 >> 32) ^ c[1] ^ k0) & _MASK32,
            p1 & _MASK32,
            ((p0 >> 32) ^ c[3] ^ k1) & _MASK32,
            p0 & _MASK32,
        ]
        k0 = (k0 + 0x9E3779B9) & _MASK32
        k1 = (k1 + 0xBB67AE85) & _MASK32
    return c


def philox_uniform(seed: int, position: int, purpose: int) -> float:
    """Deterministic uniform draw in [0, 1) using 52 bits of Philox4x32-10."""
    c = philox4x32((position, purpose, 0, 0), (seed & _MASK32, (seed >> 32) & _MASK32))
    mant = ((c[0] << 20) | (c[1] >> 12)) & ((1 << 52) - 1)
    return mant / float(1 << 52)


@dataclass(frozen=True)
class SamplingSpec:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int = 0

    @property
    def greedy(self) -> bool:
        return self.temperature < SAMPLING_EPS

    @property
    def has_penalties(self) -> bool:
        return (
            self.repetition_penalty != 1.0
            or self.presence_penalty != 0.0
            or self.frequency_penalty != 0.0
        )

    @property
    def monotone_penalties(self) -> bool:
        return (
            self.repetition_penalty >= 1.0
            and self.presence_penalty >= 0.0
            and self.frequency_penalty >= 0.0
        )


def apply_penalties_to_subset(
    vals: torch.Tensor,
    ids: torch.Tensor,
    spec: SamplingSpec,
    prompt_set: set[int] | None,
    output_counts: dict[int, int] | None,
) -> torch.Tensor:
    """Apply exact vLLM repetition/presence/frequency penalties in-place on a 1D float32 subset."""
    if not spec.has_penalties:
        return vals
    vals = vals.clone()
    ids_list = ids.tolist()
    rep = spec.repetition_penalty
    pres = spec.presence_penalty
    freq = spec.frequency_penalty
    for i, tid in enumerate(ids_list):
        in_out = (output_counts.get(tid, 0) if output_counts else 0)
        in_prompt = (tid in prompt_set) if prompt_set is not None else False
        if rep != 1.0 and (in_out > 0 or in_prompt):
            v = float(vals[i].item())
            vals[i] = (v / rep) if v > 0.0 else (v * rep)
        if in_out > 0:
            if freq != 0.0:
                vals[i] = vals[i] - freq * in_out
            if pres != 0.0:
                vals[i] = vals[i] - pres
    return vals


def apply_penalties_full(
    logits: torch.Tensor,
    spec: SamplingSpec,
    prompt_set: set[int] | None,
    output_counts: dict[int, int] | None,
) -> torch.Tensor:
    """Apply exact vLLM penalties to a full [V] float32 logits vector."""
    if not spec.has_penalties:
        return logits
    out = logits.clone()
    V = int(out.shape[0])
    rep = spec.repetition_penalty
    pres = spec.presence_penalty
    freq = spec.frequency_penalty
    if rep != 1.0:
        seen = set()
        if prompt_set:
            seen.update(prompt_set)
        if output_counts:
            seen.update(output_counts.keys())
        seen_ids = [t for t in seen if 0 <= t < V]
        if seen_ids:
            idx = torch.tensor(seen_ids, dtype=torch.long)
            v = out[idx]
            out[idx] = torch.where(v > 0.0, v / rep, v * rep)
    if output_counts and (freq != 0.0 or pres != 0.0):
        out_ids = [t for t, c in output_counts.items() if c > 0 and 0 <= t < V]
        if out_ids:
            idx = torch.tensor(out_ids, dtype=torch.long)
            if freq != 0.0:
                cnts = torch.tensor([output_counts[t] for t in out_ids], dtype=torch.float32)
                out[idx] = out[idx] - freq * cnts
            if pres != 0.0:
                out[idx] = out[idx] - pres
    return out


def _filter_sorted_probs(
    vals_s: torch.Tensor,
    ids_s: torch.Tensor,
    spec: SamplingSpec,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply temperature, min_p, top_k, top_p to descending-sorted (vals_s, ids_s).

    Returns (kept_ids [M] int64, probs [M] float32) summing to 1.0.
    """
    if spec.greedy:
        return ids_s[:1], torch.ones(1, dtype=torch.float32)

    temp = spec.temperature
    scaled = (vals_s - vals_s[0]) / temp

    # min_p (matching vLLM: mask tokens with prob < min_p * max_prob before top-k/top-p)
    if spec.min_p > 0.0:
        p_raw = torch.softmax(scaled, dim=-1)
        keep_mp = p_raw >= (spec.min_p * p_raw[0])
        keep_mp[0] = True
        scaled = scaled[keep_mp]
        ids_s = ids_s[keep_mp]

    # top_k
    tk = spec.top_k
    if 0 < tk < int(scaled.shape[0]):
        # Preserve ties at the k-th boundary (matching vLLM)
        kth = scaled[tk - 1]
        if scaled[tk] < kth:
            scaled = scaled[:tk]
            ids_s = ids_s[:tk]
        else:
            keep_tk = scaled >= kth
            scaled = scaled[keep_tk]
            ids_s = ids_s[keep_tk]

    probs = torch.softmax(scaled, dim=-1)

    # top_p
    tp = spec.top_p
    if tp < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        keep = (cum - probs) < tp
        keep[0] = True
        probs = probs[keep]
        ids_s = ids_s[keep]
        probs = probs / probs.sum().clamp(min=1e-12)

    return ids_s, probs


def build_processed_dist_from_raw(
    raw_logits: torch.Tensor,
    spec: SamplingSpec,
    *,
    prompt_set: set[int] | None = None,
    output_counts: dict[int, int] | None = None,
    k_cand: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Build exact processed categorical distribution (ids, probs) from raw 1D logits [V].

    Uses a fast top-K (K=256) path whenever mathematically proven exact (including with monotone
    penalties), and falls back to exact full-vocab processing otherwise.
    Returns (ids [M] int64, probs [M] float32, used_fast_topk: bool).
    """
    V = int(raw_logits.shape[0])
    K = min(k_cand, V)

    # Fast path is eligible when penalties are monotone (never raise any tail logit) and min_p == 0
    can_try_fast = (
        (not spec.has_penalties or spec.monotone_penalties)
        and spec.min_p == 0.0
        and (spec.greedy or (0 < spec.top_k < K) or spec.top_p < 1.0)
    )

    if can_try_fast:
        top_vals_raw, top_ids = torch.topk(raw_logits, K, largest=True, sorted=True)
        top_vals = top_vals_raw.float()
        tail_upper = float(top_vals[-1].item())  # every unseen/tail token has raw (and penalized) logit <= tail_upper

        if spec.has_penalties:
            top_vals = apply_penalties_to_subset(top_vals, top_ids, spec, prompt_set, output_counts)
            vals_s, order = torch.sort(top_vals, descending=True)
            ids_s = top_ids[order]
        else:
            vals_s, ids_s = top_vals, top_ids

        # Exactness certificate
        exact_ok = False
        if spec.greedy:
            exact_ok = float(vals_s[0].item()) > tail_upper
        elif 0 < spec.top_k < K:
            # Strict inequality guarantees no tail token can enter top_k or tie at the k-th boundary
            exact_ok = float(vals_s[spec.top_k - 1].item()) > tail_upper
        elif spec.top_p < 1.0:
            v0 = float(vals_s[0].item())
            temp = spec.temperature
            tail_diff = (tail_upper - v0) / temp
            if tail_diff < 40.0:
                exp_k = torch.exp((vals_s - v0) / temp)
                s_k = float(exp_k.sum().item())
                z_tail_ub = (V - K) * math.exp(tail_diff)
                z_ub = s_k + z_tail_ub
                if s_k / z_ub >= spec.top_p:
                    # Verify boundary agreement between lower and upper cumulative bounds
                    cum_k = torch.cumsum(exp_k, dim=-1)
                    keep_ub = ((cum_k - exp_k) / s_k) < spec.top_p
                    keep_lb = ((cum_k - exp_k) / z_ub) < spec.top_p
                    keep_ub[0] = True
                    keep_lb[0] = True
                    if bool(torch.equal(keep_ub, keep_lb)):
                        exact_ok = True

        if exact_ok:
            ids_out, probs_out = _filter_sorted_probs(vals_s, ids_s, spec)
            return ids_out, probs_out, True

    # Exact full-vocab fallback
    full = apply_penalties_full(raw_logits.float(), spec, prompt_set, output_counts)
    if spec.greedy:
        best = int(full.argmax().item())
        return torch.tensor([best], dtype=torch.int64), torch.ones(1, dtype=torch.float32), False

    # For full-vocab with top_k > 0 and min_p == 0, we can still avoid sorting all 248K!
    if 0 < spec.top_k < V and spec.min_p == 0.0:
        kk = min(V, spec.top_k + 8)
        vals_s, ids_s = torch.topk(full, kk, largest=True, sorted=True)
        if kk == V or vals_s[spec.top_k - 1] > vals_s[-1]:
            ids_out, probs_out = _filter_sorted_probs(vals_s, ids_s, spec)
            return ids_out, probs_out, False

    vals_s, ids_s = torch.sort(full, descending=True)
    ids_out, probs_out = _filter_sorted_probs(vals_s, ids_s, spec)
    return ids_out, probs_out, False


def sample_from_dist(ids: torch.Tensor, probs: torch.Tensor, u: float) -> int:
    """Sample a single token ID from (ids, probs) given uniform u in [0, 1)."""
    if int(ids.shape[0]) == 1:
        return int(ids[0].item())
    cdf = torch.cumsum(probs, dim=-1)
    idx = int(torch.searchsorted(cdf, u).item())
    if idx >= int(ids.shape[0]):
        idx = int(ids.shape[0]) - 1
    return int(ids[idx].item())


def speculative_accept_reject(
    draft_tok: int,
    p0_ids: torch.Tensor,
    p0_probs: torch.Tensor,
    q_ids: torch.Tensor,
    q_probs: torch.Tensor,
    u_accept: float,
    u_residual: float,
) -> tuple[bool, int]:
    """Exact Leviathan speculative sampling for one draft token.

    Accepts `draft_tok` with probability min(1, p0(draft_tok) / q(draft_tok)).
    On reject, samples from normalize(max(0, p0 - q)).
    Returns (accepted: bool, emitted_t0: int).
    """
    # Build lookup for p0 and q over their small supports (typically <= 256 tokens)
    p0_map = {int(tid): float(pr) for tid, pr in zip(p0_ids.tolist(), p0_probs.tolist())}
    q_map = {int(tid): float(pr) for tid, pr in zip(q_ids.tolist(), q_probs.tolist())}

    p_x = p0_map.get(draft_tok, 0.0)
    q_x = q_map.get(draft_tok, 0.0)

    if q_x > 0.0 and p_x > 0.0:
        acc_prob = 1.0 if p_x >= q_x else (p_x / q_x)
        if u_accept < acc_prob:
            return True, draft_tok

    # Rejected: sample from normalized residual r(v) = max(0, p0(v) - q(v))
    res_ids = []
    res_vals = []
    res_sum = 0.0
    for tid, pv in p0_map.items():
        diff = pv - q_map.get(tid, 0.0)
        if diff > 0.0:
            res_ids.append(tid)
            res_vals.append(diff)
            res_sum += diff

    if res_sum <= 1e-12 or not res_ids:
        # Numerical corner case (p0 == q everywhere): sample directly from p0
        return False, sample_from_dist(p0_ids, p0_probs, u_residual)

    r_ids_t = torch.tensor(res_ids, dtype=torch.int64)
    r_probs_t = torch.tensor(res_vals, dtype=torch.float32) / res_sum
    return False, sample_from_dist(r_ids_t, r_probs_t, u_residual)
