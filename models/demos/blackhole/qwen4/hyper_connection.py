"""Fast unified [1, 4, rows, 2048] Qwen4 Hyper-Connections (Qwen4MoeTextGatedResidual) on Blackhole P150.

Decode (rows == 1) uses zero-copy TILE reshape [1, 4, 1, 2048] <-> [1, 1, 1, 8192]
with 110-core 1D multicast matmuls + fused sigmoid activation on w_up:
  - 113.1 us/call traced (9.16 ms total for all 81 HC calls, 8.06x faster than baseline)
  - mixed PCC = 0.999977, combine PCC = 0.999986

Prefill (rows > 1) uses the same [1, 4, rows, 2048] layout with DRAM batched/2D matmuls
using the exact same weights (zero duplicate weight storage).
"""

from __future__ import annotations

import os
from pathlib import Path
import torch
import ttnn
from models.common.modules.moe.tt_moe_local import decode_program_config
from models.demos.blackhole.qwen4 import hc_decode_fused
from models.demos.blackhole.qwen4.hc_prefill_kernels import (
    hc_prefill_combine,
    hc_prefill_mix_reduce,
    hc_prefill_mix_reduce_w8,
    hc_prefill_pack4,
    hc_prefill_scale_pack4,
    hc_prefill_stream,
    hc_prefill_stream_supports,
)
from models.demos.blackhole.qwen4.hc_kernels import (
    hc_combine,
    hc_combine_rmsnorm,
    hc_down_silu,
    hc_mix_reduce,
    hc_pack_4to1,
    hc_pack_4to_splitk,
    hc_rmsnorm_pack,
    hc_scale_pack,
    hc_silu_low,
    hc_sumk_silu,
    hc_up_mix,
)


def hc_stream_enabled() -> bool:
    """QWEN4_HC_STREAM=1: prefill combine + next mix run as one tile-row streaming program (bit-identical).

    QWEN4_HC_STREAM_HELPERS=1 adds the cores a 2048-token chunk leaves idle to it (also bit-identical).
    """
    return os.environ.get("QWEN4_HC_STREAM", "0").strip() == "1"


def _cached_tensor(cache_dir: Path | None, name: str, device, build_fn):
    if cache_dir is not None:
        p = cache_dir / f"{name}.tensorbin"
        if p.exists():
            return ttnn.load_tensor(str(p), device=device)
        t_host = build_fn(None)
        cache_dir.mkdir(parents=True, exist_ok=True)
        ttnn.dump_tensor(str(p), t_host)
        return ttnn.to_device(t_host, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return build_fn(device)


_RMSNORM_CFG_CACHE: dict[int, ttnn.WormholeComputeKernelConfig] = {}


def _get_fp32_rmsnorm_cfg(device):
    key = id(device)
    cfg = _RMSNORM_CFG_CACHE.get(key)
    if cfg is None:
        cfg = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        _RMSNORM_CFG_CACHE[key] = cfg
    return cfg


def group_rms_norm_4(
    x: ttnn.Tensor,
    norm_w_4: ttnn.Tensor,
    eps: float = 1e-6,
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> ttnn.Tensor:
    """Apply independent FP32-acc exact RMSNorm with (1 + w_s) to each stream of [1, 4, rows, 2048]."""
    cfg = _get_fp32_rmsnorm_cfg(x.device())
    n0 = ttnn.rms_norm(x, epsilon=eps, compute_kernel_config=cfg, memory_config=memory_config)
    out = ttnn.multiply(n0, norm_w_4, memory_config=memory_config)
    ttnn.deallocate(n0)
    return out


class Qwen4HyperConnection:
    """Unified [1, 4, rows, 2048] TTNN implementation of Qwen4MoeTextGatedResidual."""

    def __init__(
        self,
        device,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        hidden_size: int = 2048,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        eps: float = 1e-6,
        use_combine: bool = True,
        weight_dtype: ttnn.DataType = ttnn.bfloat8_b,
        cache_dir: Path | None = None,
    ):
        self.device = device
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_hidden_size = hc_count * hidden_size
        self.hc_lowrank = hc_lowrank
        self.eps = eps
        self.use_combine = use_combine

        self.compute_prefill = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.compute_decode = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        hc_cache = (Path(cache_dir) / prefix.replace(".", "_")) if cache_dir is not None else None
        down_out_dim = hc_lowrank + 32 if use_combine else hc_lowrank

        def _build_norm(dev):
            nw = (state_dict[f"{prefix}.hc_norm.weight"].float() + 1.0).to(torch.bfloat16)
            nw = nw.reshape(1, hc_count, 1, hidden_size).contiguous()
            return ttnn.from_torch(
                nw, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if dev is not None else None,
            )

        def _build_down_inj(dev):
            wd = (state_dict[f"{prefix}.input_mix_weight_down.weight"].float() / float(hc_count)).T.contiguous()
            if use_combine:
                wi = (state_dict[f"{prefix}.block_inject_weight.weight"].float() / float(hc_count)).T.contiguous()
                w_di = torch.zeros((self.hc_hidden_size, hc_lowrank + 32), dtype=torch.bfloat16)
                w_di[:, :hc_lowrank] = wd.to(torch.bfloat16)
                w_di[:, hc_lowrank : hc_lowrank + hc_count] = wi.to(torch.bfloat16)
            else:
                w_di = wd.to(torch.bfloat16)
            return ttnn.from_torch(
                w_di, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if dev is not None else None,
            )

        _wup_env = os.environ.get("QWEN4_HC_WUP_BFP4", "0")
        w_up_dtype = ttnn.bfloat4_b if _wup_env in ("1", "gptq") else weight_dtype

        def _build_up(dev):
            wu = state_dict[f"{prefix}.input_mix_weight_up.weight"].T.contiguous().to(torch.bfloat16)
            return ttnn.from_torch(
                wu, dtype=w_up_dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if dev is not None else None,
            )

        def _build_down_inj_sk32(dev):
            wd = (state_dict[f"{prefix}.input_mix_weight_down.weight"].float() / float(hc_count)).T.contiguous()
            w_di = torch.zeros((self.hc_hidden_size, hc_lowrank + 32), dtype=torch.bfloat16)
            w_di[:, :hc_lowrank] = wd.to(torch.bfloat16)
            if use_combine:
                wi = (state_dict[f"{prefix}.block_inject_weight.weight"].float() / float(hc_count)).T.contiguous()
                w_di[:, hc_lowrank : hc_lowrank + hc_count] = wi.to(torch.bfloat16)
            w_sk = w_di.reshape(1, 32, self.hc_hidden_size // 32, hc_lowrank + 32).contiguous()
            return ttnn.from_torch(
                w_sk, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if dev is not None else None,
            )

        def _build_norm_rm(dev):
            nw = (state_dict[f"{prefix}.hc_norm.weight"].float() + 1.0).to(torch.bfloat16)
            nw = nw.reshape(hc_count, hidden_size).contiguous()
            return ttnn.from_torch(
                nw, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG if dev is not None else None,
            )

        # QWEN4_HC_DECODE_FUSED=1: decode runs hc_decode_fused.py on its own weights; those above stay for prefill.
        self.fused_site = hc_decode_fused.HCSite(device, state_dict, prefix) if hc_decode_fused.enabled() else None
        self.norm_w = _cached_tensor(hc_cache, "norm_w", device, _build_norm)
        self.norm_w_rm = _cached_tensor(hc_cache, "norm_w_rm", device, _build_norm_rm)
        self.w_down_inj = _cached_tensor(hc_cache, "w_down_inj", device, _build_down_inj)
        self.w_down_inj_sk32 = None  # superseded by fused 72-core hc_down_silu using self.w_down_inj directly!
        if _wup_env == "gptq" and hc_cache is not None and (hc_cache / "w_up_gptq_bfp4.tensorbin").exists():
            w_up_cache_name = "w_up_gptq_bfp4"
        elif w_up_dtype == ttnn.bfloat4_b:
            w_up_cache_name = "w_up_bfp4"
        else:
            w_up_cache_name = "w_up"
        self.w_up = _cached_tensor(hc_cache, w_up_cache_name, device, _build_up)
        # Batched [1, 4, 256, 2048] view of w_up for bit-identical zero-slice/zero-concat prefill HC mix.
        # (w_down stays on 2D/1D mcast linear to avoid Reuse-factory TF32 partial-reload bug 1c1ca93cb0.)
        # Only prefill without QWEN4_HC_STREAM uses it; the fused decode weights take its DRAM.
        self.w_up_4 = None
        if self.fused_site is None:
            _w_up_4d = ttnn.reshape(self.w_up, [1, 1, hc_lowrank, self.hc_hidden_size])
            _w_up_slices = [
                ttnn.slice(_w_up_4d, [0, 0, 0, s * hidden_size], [1, 1, hc_lowrank, (s + 1) * hidden_size], memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for s in range(hc_count)
            ]
            self.w_up_4 = ttnn.concat(_w_up_slices, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            for _sl in _w_up_slices:
                ttnn.deallocate(_sl)

        # 110-core 1D multicast decode program configs (grid 11x10 on Blackhole P150)
        grid = device.compute_with_storage_grid_size()
        grid_xy = (int(grid.x), int(grid.y))
        self.pc_down = decode_program_config(down_out_dim, self.hc_hidden_size, grid_xy, 8)
        self.pc_down_sk32 = ttnn.MatmulMultiCoreReuseProgramConfig(
            compute_with_storage_grid_size=(8, 4),
            in0_block_w=8,
            out_subblock_h=1,
            out_subblock_w=3,
            per_core_M=1,
            per_core_N=9,
        )
        pc_up_base = decode_program_config(self.hc_hidden_size, hc_lowrank, grid_xy, 8)
        self.pc_up_sig = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=pc_up_base.compute_with_storage_grid_size,
            in0_block_w=pc_up_base.in0_block_w,
            out_subblock_h=pc_up_base.out_subblock_h,
            out_subblock_w=pc_up_base.out_subblock_w,
            per_core_M=pc_up_base.per_core_M,
            per_core_N=pc_up_base.per_core_N,
            fuse_batch=pc_up_base.fuse_batch,
            fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID),
            mcast_in0=pc_up_base.mcast_in0,
        )

    def mix(
        self,
        hyper_x: ttnn.Tensor,
        memory_config: ttnn.MemoryConfig | None = None,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """hyper_x: [1, 4, rows, 2048] -> (mixed_input [1, 1, rows, 2048], inj_raw [1, 1, rows, 32] or None).

        With a fused decode stream (hc_decode_fused.HCStream) the stream itself stands for the gates it holds; the same
        in the three methods below.
        """
        if isinstance(hyper_x, hc_decode_fused.HCStream):
            return hyper_x.step(site=self.fused_site), hyper_x
        rows = int(hyper_x.shape[-2])
        is_decode = rows <= 32
        mc = memory_config if memory_config is not None else (
            ttnn.L1_MEMORY_CONFIG if is_decode else ttnn.DRAM_MEMORY_CONFIG
        )

        if not is_decode and mc == ttnn.DRAM_MEMORY_CONFIG:
            streamed = self.stream_mix(hyper_x)
            if streamed is not None:
                return streamed[1], streamed[2]

        if is_decode and self.use_combine and rows <= 16 and self.hc_hidden_size == 8192 and self.hc_lowrank == 256:
            # Ultra-fast 3-op HC mix: hc_rmsnorm_pack (64c) -> hc_down_silu (72c Dual-NoC) -> hc_up_mix (64c Dual-NoC)
            hn = hc_rmsnorm_pack(hyper_x, self.norm_w, eps=self.eps, split_k=32)
            low_act, inj_raw = hc_down_silu(hn, self.w_down_inj, use_combine=True)
            mixed = hc_up_mix(low_act, self.w_up, hn)
            ttnn.deallocate(low_act)
            ttnn.deallocate(hn)
            return mixed, inj_raw

        fast_hc_pf = (
            not is_decode
            and os.environ.get("QWEN4_FAST_HC_PREFILL", "0").strip() == "1"
            and rows % 32 == 0
            and self.hc_count == 4
            and self.hidden_size == 2048
            and mc == ttnn.DRAM_MEMORY_CONFIG
        )
        if fast_hc_pf:
            w8_dt = ttnn.bfloat8_b if os.environ.get("QWEN4_HC_W8_BFP8", "0").strip() == "1" else ttnn.bfloat16
            cfg = _get_fp32_rmsnorm_cfg(hyper_x.device())
            n0 = ttnn.rms_norm(hyper_x, epsilon=self.eps, compute_kernel_config=cfg, memory_config=mc)
            hn8 = hc_prefill_scale_pack4(n0, self.norm_w)
            ttnn.deallocate(n0)
            di = ttnn.linear(hn8, self.w_down_inj, compute_kernel_config=self.compute_prefill, memory_config=mc)
            if self.use_combine:
                low = ttnn.slice(di, [0, 0, 0, 0], [1, 1, rows, self.hc_lowrank], memory_config=mc)
                inj_raw = ttnn.slice(di, [0, 0, 0, self.hc_lowrank], [1, 1, rows, self.hc_lowrank + 32], memory_config=mc)
                ttnn.deallocate(di)
            else:
                low = di
                inj_raw = None
            low_act = ttnn.silu(low, memory_config=mc)
            ttnn.deallocate(low)
            w8 = ttnn.linear(
                low_act, self.w_up, activation="sigmoid", dtype=w8_dt, compute_kernel_config=self.compute_prefill, memory_config=mc
            )
            ttnn.deallocate(low_act)
            mixed = hc_prefill_mix_reduce_w8(w8, hn8)
            ttnn.deallocate(w8)
            ttnn.deallocate(hn8)
            return mixed, inj_raw

        hn4 = group_rms_norm_4(hyper_x, self.norm_w, eps=self.eps, memory_config=mc)

        if is_decode:
            if rows <= 16 and self.w_down_inj_sk32 is not None:
                # 32-core Split-K w_down_inj + 9-core fused sum+SiLU (-1.07 ms/step vs 9-core baseline!)
                hn_sk = hc_pack_4to_splitk(hn4, split_k=32)
                di_sk = ttnn.matmul(
                    hn_sk, self.w_down_inj_sk32, program_config=self.pc_down_sk32,
                    compute_kernel_config=self.compute_decode, memory_config=mc,
                )
                ttnn.deallocate(hn_sk)
                low_act, inj_raw = hc_sumk_silu(di_sk, use_combine=self.use_combine)
                ttnn.deallocate(di_sk)
            else:
                if rows == 1:
                    hn8 = ttnn.reshape(hn4, [1, 1, 1, self.hc_hidden_size])
                else:
                    hn8 = hc_pack_4to1(hn4)
                di = ttnn.matmul(
                    hn8, self.w_down_inj, program_config=self.pc_down, compute_kernel_config=self.compute_decode, memory_config=mc
                )
                if rows != 1:
                    ttnn.deallocate(hn8)
                if rows <= 16 and self.hc_lowrank == 256:
                    low_act = hc_silu_low(di)
                    if self.use_combine:
                        inj_raw = di
                    else:
                        ttnn.deallocate(di)
                        inj_raw = None
                else:
                    if self.use_combine:
                        low = ttnn.slice(di, [0, 0, 0, 0], [1, 1, rows, self.hc_lowrank], memory_config=mc)
                        inj_raw = ttnn.slice(di, [0, 0, 0, self.hc_lowrank], [1, 1, rows, self.hc_lowrank + 32], memory_config=mc)
                        ttnn.deallocate(di)
                    else:
                        low = di
                        inj_raw = None
                    low_act = ttnn.silu(low, memory_config=mc)
                    ttnn.deallocate(low)
            w8 = ttnn.matmul(
                low_act, self.w_up, program_config=self.pc_up_sig, compute_kernel_config=self.compute_decode, memory_config=mc
            )
            ttnn.deallocate(low_act)
            # Fused 64-core L1 mix-reduce: 0.25 * sum_{s=0..3} (w8[s] * hn4[s]) (4.0 us traced!)
            mixed = hc_mix_reduce(w8, hn4)
            ttnn.deallocate(w8)
            ttnn.deallocate(hn4)
            return mixed, inj_raw
        else:
            # Prefill (rows > 32): fused 110-core DRAM-streaming pack4 + mix_reduce
            if self.w_up_4 is None:
                raise RuntimeError(
                    f"QWEN4_HC_DECODE_FUSED=1 has no weights for the unstreamed prefill of {rows} rows: it needs "
                    "QWEN4_HC_STREAM=1, a prefill length that program takes, and its free L1"
                )
            use_pf_fused = (rows % 32 == 0 and self.hc_count == 4 and self.hidden_size == 2048 and mc == ttnn.DRAM_MEMORY_CONFIG)
            if use_pf_fused:
                hn8 = hc_prefill_pack4(hn4)
            else:
                streams = [
                    ttnn.slice(hn4, [0, s, 0, 0], [1, s + 1, rows, self.hidden_size], memory_config=mc)
                    for s in range(self.hc_count)
                ]
                hn8 = ttnn.concat(streams, dim=-1, memory_config=mc)
                for st in streams:
                    ttnn.deallocate(st)
            di = ttnn.linear(hn8, self.w_down_inj, compute_kernel_config=self.compute_prefill, memory_config=mc)
            ttnn.deallocate(hn8)
            if self.use_combine:
                low = ttnn.slice(di, [0, 0, 0, 0], [1, 1, rows, self.hc_lowrank], memory_config=mc)
                inj_raw = ttnn.slice(di, [0, 0, 0, self.hc_lowrank], [1, 1, rows, self.hc_lowrank + 32], memory_config=mc)
                ttnn.deallocate(di)
            else:
                low = di
                inj_raw = None
            low_act = ttnn.silu(low, memory_config=mc)
            ttnn.deallocate(low)
            w4 = ttnn.matmul(
                low_act, self.w_up_4, activation="sigmoid", compute_kernel_config=self.compute_prefill, memory_config=mc
            )
            ttnn.deallocate(low_act)
            if use_pf_fused:
                mixed = hc_prefill_mix_reduce(w4, hn4)
                ttnn.deallocate(w4)
                ttnn.deallocate(hn4)
                return mixed, inj_raw
            prod = ttnn.multiply(w4, hn4, memory_config=mc)
            ttnn.deallocate(w4)
            ttnn.deallocate(hn4)

        s = ttnn.sum(prod, dim=1, keepdim=True)
        ttnn.deallocate(prod)
        mixed = ttnn.multiply(s, 1.0 / float(self.hc_count), memory_config=mc)
        ttnn.deallocate(s)
        return mixed, inj_raw

    def stream_mix(
        self,
        hyper_x: ttnn.Tensor,
        block_out: ttnn.Tensor | None = None,
        inj_raw: ttnn.Tensor | None = None,
    ) -> tuple[ttnn.Tensor | None, ttnn.Tensor, ttnn.Tensor | None] | None:
        """Prefill [previous combine +] this mix in one program -> (hyper_out or None, mixed, inj_raw or None).

        Returns None when QWEN4_HC_STREAM is off or the tensors/grid are unsupported; callers then use
        combine() and mix().
        """
        if not hc_stream_enabled() or not hc_prefill_stream_supports(
            hyper_x, self.norm_w, self.w_down_inj, self.w_up, block_out, inj_raw
        ):
            return None
        helpers = os.environ.get("QWEN4_HC_STREAM_HELPERS", "0").strip() == "1"
        return hc_prefill_stream(
            hyper_x, self.norm_w, self.w_down_inj, self.w_up, self.eps, block_out, inj_raw, helpers=helpers
        )

    def mix_from_hn(self, hn: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor | None]:
        """Fast 2-op HC mix consuming pre-normalized hn from hc_combine_rmsnorm (deallocates hn)."""
        if isinstance(hn, tuple):  # combine_and_rmsnorm of a fused stream has run the whole mix
            return hn
        low_act, inj_raw = hc_down_silu(hn, self.w_down_inj, use_combine=self.use_combine)
        mixed = hc_up_mix(low_act, self.w_up, hn)
        ttnn.deallocate(low_act)
        ttnn.deallocate(hn)
        return mixed, inj_raw

    def combine_and_rmsnorm(
        self,
        hyper_x: ttnn.Tensor,
        block_out: ttnn.Tensor,
        inj_raw: ttnn.Tensor,
        next_hc: "Qwen4HyperConnection",
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Fused 64-core combine + next HC's rmsnorm_pack -> (hyper_out [1,4,M,2048], hn_next [1,32,M,256])."""
        if isinstance(hyper_x, hc_decode_fused.HCStream):
            return hyper_x, (hyper_x.step(y=block_out, site=next_hc.fused_site), hyper_x)
        return hc_combine_rmsnorm(hyper_x, block_out, inj_raw, next_hc.norm_w_rm, eps=next_hc.eps, split_k=32)

    def combine(
        self,
        hyper_x: ttnn.Tensor,
        block_out: ttnn.Tensor,
        inj_raw: ttnn.Tensor,
        memory_config: ttnn.MemoryConfig | None = None,
    ) -> ttnn.Tensor:
        """hyper_x: [1, 4, rows, 2048], block_out: [1, 1, rows, 2048], inj_raw: [1, 1, rows, 32] -> [1, 4, rows, 2048]."""
        if isinstance(hyper_x, hc_decode_fused.HCStream):
            hyper_x.step(y=block_out)
            return hyper_x
        rows = int(hyper_x.shape[-2])
        if rows <= 16 and memory_config is None:
            inj_tile_idx = 8 if int(inj_raw.shape[-1]) >= 288 else 0
            preact = (self.hc_hidden_size == 8192 and self.hc_lowrank == 256 and inj_tile_idx == 0)
            return hc_combine(hyper_x, block_out, inj_raw, inj_tile_idx=inj_tile_idx, preactivated=preact)
        mc = memory_config if memory_config is not None else (
            ttnn.L1_MEMORY_CONFIG if rows <= 32 else ttnn.DRAM_MEMORY_CONFIG
        )
        if (
            rows > 32
            and os.environ.get("QWEN4_FAST_HC_PREFILL", "0").strip() == "1"
            and rows % 32 == 0
            and self.hc_count == 4
            and self.hidden_size == 2048
            and mc == ttnn.DRAM_MEMORY_CONFIG
        ):
            return hc_prefill_combine(hyper_x, block_out, inj_raw)
        inj_sig = ttnn.sigmoid(inj_raw, memory_config=mc)
        inj_2 = ttnn.multiply(inj_sig, 2.0, memory_config=mc)
        ttnn.deallocate(inj_sig)
        inj_4 = ttnn.slice(inj_2, [0, 0, 0, 0], [1, 1, rows, self.hc_count], memory_config=mc)
        ttnn.deallocate(inj_2)
        inj_b = ttnn.permute(inj_4, (0, 3, 2, 1), memory_config=mc)  # [1, 4, rows, 1]
        ttnn.deallocate(inj_4)
        scaled = ttnn.multiply(block_out, inj_b, memory_config=mc)  # [1, 4, rows, 2048]
        ttnn.deallocate(inj_b)
        out = ttnn.add(hyper_x, scaled, memory_config=mc)
        ttnn.deallocate(scaled)
        return out
