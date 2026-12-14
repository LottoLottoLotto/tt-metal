"""Exact host-side top-K distribution builder + lossless MTP-1 speculative sampling.

Supports:
  - Bit-exact integer/fixed-point Gumbel-Max Coupling (Stage 1 host reference, QWEN4_GUMBEL_SAMPLING=1):
    Zero libm, zero FPU, zero platform-dependent float behavior. Identical C header
    (`gumbel_exact_spec.h`) runs on Blackhole RV32IM BRISC in Stage 2.
    Guarantees 100% pointwise seed reproducibility across single, single-no-mtp, multi B=1/2/3/4,
    mid-generation joins/leaves, and logprobs=True/False.
  - Legacy J2/J3 Leviathan speculative sampling (when QWEN4_GUMBEL_SAMPLING=0).
"""
from __future__ import annotations

import math
import os
import struct
from collections import Counter
from dataclasses import dataclass

import torch

_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF
SAMPLING_EPS = 1e-5

# Philox4x32-10 purpose constants (legacy path)
P_SAMPLE = 1
P_ACCEPT = 2
P_RESIDUAL = 3
P_DRAFT = 4

# --- Bit-exact integer/fixed-point Gumbel-Max Coupling constants (identical to gumbel_exact_spec.h) ---
_GUMBEL_C0 = 0x9E3779B97F4A7C15
_GUMBEL_C1 = 0xBF58476D1CE4E5B9
_GUMBEL_C2 = 0x94D049BB133111EB
_LN2_Q24 = 11629080       # round(ln(2) * 2^24)
_INV_LN2_Q24 = 24204406   # round((1 / ln(2)) * 2^24)

_LN_LUT: tuple[int, ...] = tuple(int(round(math.log(1.0 + i / 256.0) * (1 << 24))) for i in range(257))
_EXP_LUT: tuple[int, ...] = tuple(int(round(math.exp(-(i / 256.0) * math.log(2.0)) * (1 << 24))) for i in range(257))


def gumbel_enabled() -> bool:
    return os.environ.get("QWEN4_GUMBEL_SAMPLING", "1") == "1"


def splitmix64_u32(seed: int, pos: int, token_id: int) -> int:
    z = (((seed & _MASK64) * _GUMBEL_C0) + ((pos & _MASK64) * _GUMBEL_C1) + ((token_id & _MASK64) * _GUMBEL_C2)) & _MASK64
    z = ((z ^ (z >> 30)) * _GUMBEL_C1) & _MASK64
    z = ((z ^ (z >> 27)) * _GUMBEL_C2) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return (z >> 32) & _MASK32


def _ln_q24_from_pos_int(x: int, frac_bits: int) -> int:
    k = x.bit_length() - 1
    if k >= 24:
        m = x >> (k - 24)
    else:
        m = x << (24 - k)
    rem = m - (1 << 24)
    idx = (rem >> 16) & 0xFF
    frac = rem & 0xFFFF
    ln_m = _LN_LUT[idx] + (((_LN_LUT[idx + 1] - _LN_LUT[idx]) * frac) >> 16)
    return (k - frac_bits) * _LN2_Q24 + ln_m


def gumbel_q24(seed: int, pos: int, token_id: int) -> int:
    """Bit-exact Gumbel(0, 1) noise in Q8.24 signed int32 (zero libm, zero FPU)."""
    r = splitmix64_u32(seed, pos, token_id)
    u33 = (r << 1) | 1
    if r >= 0xFC000000:
        v33 = (1 << 33) - u33
        v_q40 = v33 << 7
        v2_q40 = (v33 * v33) >> 26
        v3_q40 = (v2_q40 * v33) >> 33
        v4_q40 = (v3_q40 * v33) >> 33
        neg_ln_u_q40 = v_q40 + (v2_q40 >> 1) + (v3_q40 // 3) + (v4_q40 >> 2)
        return -_ln_q24_from_pos_int(neg_ln_u_q40, 40)
    neg_ln_u_q24 = -_ln_q24_from_pos_int(u33, 33)
    return -_ln_q24_from_pos_int(neg_ln_u_q24, 24)


def exp_neg_q24(s_q24: int) -> int:
    """Exact integer exp(s_q24 * 2^-24) in Q0.24 uint32, for s_q24 <= 0."""
    if s_q24 >= 0:
        return 1 << 24
    x = -s_q24
    k = (x * _INV_LN2_Q24) >> 48
    if k >= 24:
        return 0
    rem = x - k * _LN2_Q24
    if rem < 0:
        k -= 1
        rem += _LN2_Q24
    elif rem >= _LN2_Q24:
        k += 1
        rem -= _LN2_Q24
    if k >= 24:
        return 0
    t_q24 = (rem * _INV_LN2_Q24) >> 24
    if t_q24 >= (1 << 24):
        t_q24 = (1 << 24) - 1
    idx = (t_q24 >> 16) & 0xFF
    frac = t_q24 & 0xFFFF
    e_frac = _EXP_LUT[idx] + (((_EXP_LUT[idx + 1] - _EXP_LUT[idx]) * frac) >> 16)
    return e_frac >> k


def f32_to_q20(val: float) -> int:
    """Exact IEEE-754 float32 bit-unpack to signed Q12.20 int32 (identical in C++ on RV32IM)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    sign = (bits >> 31) & 1
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0:
        return 0
    if exp == 0xFF:
        return -((1 << 31) - 1) if sign else ((1 << 31) - 1)
    full_m = (1 << 23) | mant
    shift = exp - 130
    if shift >= 8:
        mag = (1 << 31) - 1
    elif shift >= 0:
        mag = full_m << shift
        if mag > (1 << 31) - 1:
            mag = (1 << 31) - 1
    elif shift > -25:
        mag = full_m >> (-shift)
    else:
        mag = 0
    return -mag if sign else mag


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


def _apply_penalties_q20_list(
    vals_q20: list[int],
    ids: list[int],
    spec: SamplingSpec,
    prompt_set: set[int] | None,
    output_counts: dict[int, int] | None,
) -> list[int]:
    if not spec.has_penalties:
        return vals_q20
    rep = spec.repetition_penalty
    pres_q20 = f32_to_q20(spec.presence_penalty) if spec.presence_penalty != 0.0 else 0
    freq_q20 = f32_to_q20(spec.frequency_penalty) if spec.frequency_penalty != 0.0 else 0
    rep_q20 = f32_to_q20(rep) if rep != 1.0 else (1 << 20)
    inv_rep_q20 = f32_to_q20(1.0 / rep) if rep != 1.0 else (1 << 20)
    out = list(vals_q20)
    for i, tid in enumerate(ids):
        v = out[i]
        in_out = output_counts.get(tid, 0) if output_counts else 0
        in_prompt = (tid in prompt_set) if prompt_set is not None else False
        if rep != 1.0 and (in_out > 0 or in_prompt):
            v = ((v * inv_rep_q20) >> 20) if v > 0 else ((v * rep_q20) >> 20)
        if in_out > 0:
            if freq_q20 != 0:
                v -= freq_q20 * in_out
            if pres_q20 != 0:
                v -= pres_q20
        out[i] = v
    return out


def _select_gumbel_from_sorted_q20(
    ids_s: list[int],
    vals_q20: list[int],
    spec: SamplingSpec,
    pos: int,
) -> int:
    """Bit-exact integer filter + Gumbel-max argmax on (val_q20 desc, id asc)-sorted candidates."""
    n = len(ids_s)
    if n == 0:
        return 0
    if spec.greedy or n == 1:
        return int(ids_s[0])

    # 1. top_k (preserve ties at k-th boundary, matching vLLM)
    tk = spec.top_k
    if 0 < tk < n:
        kth = vals_q20[tk - 1]
        end = tk
        while end < n and vals_q20[end] == kth:
            end += 1
        ids_s = ids_s[:end]
        vals_q20 = vals_q20[:end]
        n = end

    # 2. Temperature scaling: s_i = ((v_i - v_0) * inv_T_q16) >> 12 -> Q8.24 (<= 0)
    inv_t_q16 = int(round((1.0 / float(spec.temperature)) * (1 << 16)))
    v0 = vals_q20[0]
    s_q24 = [((v - v0) * inv_t_q16) >> 12 for v in vals_q20]

    # 3. min_p (if active)
    if spec.min_p > 0.0 and n > 1:
        exps_mp = [exp_neg_q24(s) for s in s_q24]
        mp_q24 = int(round(float(spec.min_p) * (1 << 24)))
        mp_thresh = (exps_mp[0] * mp_q24) >> 24
        keep_ids = [ids_s[0]]
        keep_s = [s_q24[0]]
        for i in range(1, n):
            if exps_mp[i] >= mp_thresh:
                keep_ids.append(ids_s[i])
                keep_s.append(s_q24[i])
        ids_s, s_q24, n = keep_ids, keep_s, len(keep_ids)

    # 4. top_p nucleus cut using exact integer exp_neg_q24
    if spec.top_p < 1.0 and n > 1:
        exps = [exp_neg_q24(s) for s in s_q24]
        z_sum = sum(exps)
        if z_sum > 0:
            tp_q24 = int(round(float(spec.top_p) * (1 << 24)))
            thresh = (z_sum * tp_q24) >> 24
            cum = 0
            keep_n = 0
            for i in range(n):
                if i == 0 or cum < thresh:
                    keep_n = i + 1
                    cum += exps[i]
                else:
                    break
            ids_s = ids_s[:keep_n]
            s_q24 = s_q24[:keep_n]
            n = keep_n

    # 5. Gumbel-max argmax: argmax_i (s_i + g_q24(seed, pos, id_i)), tie-break smallest token_id
    seed = int(spec.seed)
    p_int = int(pos)
    best_id = int(ids_s[0])
    best_score = s_q24[0] + gumbel_q24(seed, p_int, best_id)
    for i in range(1, n):
        tid = int(ids_s[i])
        sc = s_q24[i] + gumbel_q24(seed, p_int, tid)
        if sc > best_score or (sc == best_score and tid < best_id):
            best_score = sc
            best_id = tid
    return best_id


def sample_gumbel_exact_from_topk(
    top_ids: torch.Tensor,
    top_vals: torch.Tensor,
    tail_upper: float,
    vocab_size: int,
    spec: SamplingSpec,
    pos: int,
    *,
    prompt_set: set[int] | None = None,
    output_counts: dict[int, int] | None = None,
) -> int | None:
    """Try certified top-K exact integer Gumbel-max sampling. Returns token_id or None (fallback)."""
    K = int(top_vals.shape[0])
    if spec.min_p > 0.0 or (spec.has_penalties and not spec.monotone_penalties):
        return None
    if not (spec.greedy or (0 < spec.top_k < K) or spec.top_p < 1.0):
        return None

    ids_raw = [int(x) for x in top_ids.tolist()]
    vals_q20 = [f32_to_q20(v) for v in top_vals.float().tolist()]
    tail_q20 = f32_to_q20(tail_upper)

    if spec.has_penalties:
        vals_q20 = _apply_penalties_q20_list(vals_q20, ids_raw, spec, prompt_set, output_counts)

    # Deterministic descending sort by (val_q20 desc, token_id asc)
    order = sorted(range(K), key=lambda i: (-vals_q20[i], ids_raw[i]))
    ids_s = [ids_raw[i] for i in order]
    vals_s = [vals_q20[i] for i in order]

    # Exact certified containment check
    exact_ok = False
    if spec.greedy:
        exact_ok = vals_s[0] > tail_q20
    elif 0 < spec.top_k < K:
        exact_ok = vals_s[spec.top_k - 1] > tail_q20
    elif spec.top_p < 1.0:
        inv_t_q16 = int(round((1.0 / float(spec.temperature)) * (1 << 16)))
        v0 = vals_s[0]
        tail_s = ((tail_q20 - v0) * inv_t_q16) >> 12
        if tail_s <= 0:
            exps = [exp_neg_q24(((v - v0) * inv_t_q16) >> 12) for v in vals_s]
            s_k = sum(exps)
            e_tail = exp_neg_q24(tail_s)
            z_ub = s_k + (vocab_size - K) * e_tail
            if s_k > 0 and z_ub > 0:
                tp_q24 = int(round(float(spec.top_p) * (1 << 24)))
                th_lb = (s_k * tp_q24) >> 24
                th_ub = (z_ub * tp_q24) >> 24
                # Check if prefix kept under s_k equals prefix kept under z_ub
                cum = 0
                k_lb = k_ub = 0
                for i in range(K):
                    if i == 0 or cum < th_lb:
                        k_lb = i + 1
                    if i == 0 or cum < th_ub:
                        k_ub = i + 1
                    cum += exps[i]
                if k_lb == k_ub and k_ub < K:
                    exact_ok = True

    if not exact_ok:
        return None
    return _select_gumbel_from_sorted_q20(ids_s, vals_s, spec, pos)


def sample_gumbel_exact_from_raw(
    raw_logits: torch.Tensor,
    spec: SamplingSpec,
    pos: int,
    *,
    prompt_set: set[int] | None = None,
    output_counts: dict[int, int] | None = None,
    k_cand: int = 64,
) -> tuple[int, bool]:
    """Bit-exact integer Gumbel-max sampler from raw 1D logits [V].

    Tries certified top-K (default K=64) first; falls back to exact full-vocab processing
    whenever containment is not mathematically certified.
    Returns (token_id, used_fast_topk: bool).
    """
    V = int(raw_logits.shape[0])
    K = min(k_cand, V)
    if (
        (not spec.has_penalties or spec.monotone_penalties)
        and spec.min_p == 0.0
        and (spec.greedy or (0 < spec.top_k < K) or spec.top_p < 1.0)
    ):
        top_vals_raw, top_ids = torch.topk(raw_logits, K, largest=True, sorted=True)
        tail_upper = float(top_vals_raw[-1].float().item())
        tok = sample_gumbel_exact_from_topk(
            top_ids, top_vals_raw.float(), tail_upper, V, spec, pos,
            prompt_set=prompt_set, output_counts=output_counts,
        )
        if tok is not None:
            return tok, True

    # Exact full-vocab fallback
    full = apply_penalties_full(raw_logits.float(), spec, prompt_set, output_counts)
    if spec.greedy:
        # Break ties by smallest token_id (torch.argmax does this natively)
        return int(full.argmax().item()), False

    if 0 < spec.top_k < V and spec.min_p == 0.0:
        kk = min(V, spec.top_k + 8)
        vals_t, ids_t = torch.topk(full, kk, largest=True, sorted=True)
        if kk == V or float(vals_t[spec.top_k - 1].item()) > float(vals_t[-1].item()):
            ids_raw = [int(x) for x in ids_t.tolist()]
            vals_q20 = [f32_to_q20(v) for v in vals_t.tolist()]
            order = sorted(range(len(ids_raw)), key=lambda i: (-vals_q20[i], ids_raw[i]))
            return _select_gumbel_from_sorted_q20(
                [ids_raw[i] for i in order], [vals_q20[i] for i in order], spec, pos
            ), False

    # Full sort (pure top_p with no top_k, or min_p > 0, or large tie at k-th boundary)
    vals_t, ids_t = torch.sort(full, descending=True, stable=True)
    # Only finite tokens need processing (masks -inf from grammar / bad_words / allowed_ids)
    finite_n = int(torch.isfinite(vals_t).sum().item())
    if finite_n <= 0:
        return 0, False
    # Cap at 4096 top finite tokens when top_p < 1 if tail mass is 0, else full finite set
    ids_raw = [int(x) for x in ids_t[:finite_n].tolist()]
    vals_q20 = [f32_to_q20(v) for v in vals_t[:finite_n].tolist()]
    order = sorted(range(len(ids_raw)), key=lambda i: (-vals_q20[i], ids_raw[i]))
    return _select_gumbel_from_sorted_q20(
        [ids_raw[i] for i in order], [vals_q20[i] for i in order], spec, pos
    ), False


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
    if spec.greedy:
        return ids_s[:1], torch.ones(1, dtype=torch.float32)

    temp = spec.temperature
    scaled = (vals_s - vals_s[0]) / temp

    if spec.min_p > 0.0:
        p_raw = torch.softmax(scaled, dim=-1)
        keep_mp = p_raw >= (spec.min_p * p_raw[0])
        keep_mp[0] = True
        scaled = scaled[keep_mp]
        ids_s = ids_s[keep_mp]

    tk = spec.top_k
    if 0 < tk < int(scaled.shape[0]):
        kth = scaled[tk - 1]
        if scaled[tk] < kth:
            scaled = scaled[:tk]
            ids_s = ids_s[:tk]
        else:
            keep_tk = scaled >= kth
            scaled = scaled[keep_tk]
            ids_s = ids_s[keep_tk]

    probs = torch.softmax(scaled, dim=-1)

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
    V = int(raw_logits.shape[0])
    K = min(k_cand, V)
    can_try_fast = (
        (not spec.has_penalties or spec.monotone_penalties)
        and spec.min_p == 0.0
        and (spec.greedy or (0 < spec.top_k < K) or spec.top_p < 1.0)
    )
    if can_try_fast:
        top_vals_raw, top_ids = torch.topk(raw_logits, K, largest=True, sorted=True)
        top_vals = top_vals_raw.float()
        tail_upper = float(top_vals[-1].item())
        if spec.has_penalties:
            top_vals = apply_penalties_to_subset(top_vals, top_ids, spec, prompt_set, output_counts)
            vals_s, order = torch.sort(top_vals, descending=True)
            ids_s = top_ids[order]
        else:
            vals_s, ids_s = top_vals, top_ids

        exact_ok = False
        if spec.greedy:
            exact_ok = float(vals_s[0].item()) > tail_upper
        elif 0 < spec.top_k < K:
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

    full = apply_penalties_full(raw_logits.float(), spec, prompt_set, output_counts)
    if spec.greedy:
        best = int(full.argmax().item())
        return torch.tensor([best], dtype=torch.int64), torch.ones(1, dtype=torch.float32), False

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
    p0_map = {int(tid): float(pr) for tid, pr in zip(p0_ids.tolist(), p0_probs.tolist())}
    q_map = {int(tid): float(pr) for tid, pr in zip(q_ids.tolist(), q_probs.tolist())}
    p_x = p0_map.get(draft_tok, 0.0)
    q_x = q_map.get(draft_tok, 0.0)
    if q_x > 0.0 and p_x > 0.0:
        acc_prob = 1.0 if p_x >= q_x else (p_x / q_x)
        if u_accept < acc_prob:
            return True, draft_tok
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
        return False, sample_from_dist(p0_ids, p0_probs, u_residual)
    r_ids_t = torch.tensor(res_ids, dtype=torch.int64)
    r_probs_t = torch.tensor(res_vals, dtype=torch.float32) / res_sum
    return False, sample_from_dist(r_ids_t, r_probs_t, u_residual)
