# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""SwiGLU MLP: down(silu(gate(x)) * up(x)).

9B (single device): dense matmuls, full weights.
27B TP (1,4 mesh): w1/w3 column-parallel, w2 row-parallel; tt_all_reduce
reduce-scatters on meshes with a dim-1 shape (e.g. P150x4), fracturing hidden.
"""
import os
from dataclasses import dataclass

import ttnn
from models.demos.blackhole.qwen36.tt.fused_swiglu import fused_swiglu, fused_swiglu_rows
from models.demos.blackhole.qwen36.tt import weight_prefetch


@dataclass(frozen=True)
class MLPWeights:
    w1: ttnn.Tensor | None  # gate_proj [in, out], bfloat4_b
    w2: ttnn.Tensor  # down_proj [in, out], bfloat8_b
    w3: ttnn.Tensor | None  # up_proj [in, out], bfloat4_b
    w_gate_up: ttnn.Tensor = None  # TP prefill: tile-pair-interleaved packed [gate|up] for fused-swiglu AGMM
    w_gate_up_dense: ttnn.Tensor = None  # Single-device decode: contiguous [up|gate] for matmul + SwiGLU.
    w_gate_up_dense_packed: ttnn.Tensor = None  # Alias of the canonical packed gate/up, when enabled.
    w2_decode_packed: ttnn.Tensor = None  # Alias of canonical packed down, also consumed by prefill.


def _packed_prefill_program_config(tokens, k, n):
    """2D multicast matmul over a canonical bank-packed weight for prefill rows.

    Blocks are bounded so the program's circular buffers fit beside the 749,568 B/core
    L1-resident GDN state: in0/in1 double-buffered, out block 7x8 tiles (BF16 out +
    FP32 partials). Rows exceeding 2048 fall back to the auto-selected 2D config.
    """
    m_tiles, n_tiles = (tokens + 31) // 32, n // 32
    if n_tiles == 1088:
        grid_x, grid_y = 11, 10
        per_core_m = (m_tiles + grid_y - 1) // grid_y
        per_core_n = 100
        out_block_w = 4
    else:
        grid_x = 8 if n_tiles % 8 == 0 and n_tiles % 10 != 0 else 10
        grid_y = 10
        per_core_m = (m_tiles + grid_y - 1) // grid_y
        per_core_n = (n_tiles + grid_x - 1) // grid_x
        out_block_w = next(width for width in (8, 4, 2, 1) if per_core_n % width == 0)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid_x, grid_y),
        in0_block_w=8 if (k // 32) % 8 == 0 else 4,
        out_subblock_h=1,
        out_subblock_w=4 if out_block_w % 4 == 0 else out_block_w,
        out_block_h=per_core_m if per_core_m <= 7 else max(h for h in range(1, 8) if (((per_core_m + 6) // 7) * 7) % h == 0),
        out_block_w=out_block_w,
        per_core_M=per_core_m if per_core_m <= 7 else ((per_core_m + 6) // 7) * 7,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=None,
    )

def _build_gate_up(gate_w, up_w, mesh, tp, cache_path):
    """Packed [gate|up] weight for all_gather_swiglu_prefill: prepare_for_fused_swiglu tile-pair
    interleave, then column-parallel shard on the 2N dim so each device holds its interleaved slice."""
    import torch

    from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

    gk = gate_w.to(torch.bfloat16).T.contiguous()  # [K=dim, N=hidden]
    uk = up_w.to(torch.bfloat16).T.contiguous()
    packed = torch.cat([gk, uk], dim=-1)  # [dim, 2*hidden], gate first
    il = prepare_for_fused_swiglu(packed, ndev=tp, gate_is_first=True)  # [dim, 2*hidden]
    return ttnn.as_tensor(
        il,
        dtype=ttnn.bfloat4_b,
        device=mesh,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=-1),
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def _repack_gate_up_for_worker_banks(weight):
    """Canonical eight-bank gate/up tiles; 27B rotates K4 groups to balance ragged workers."""
    import torch

    k_tiles = weight.shape[0] // 32
    n_tiles = weight.shape[1] // 32
    if (k_tiles, n_tiles) not in ((128, 768), (160, 1088)):
        raise ValueError(f"unsupported packed gate/up tile geometry {k_tiles}x{n_tiles}")
    source_tiles = (
        weight.reshape(k_tiles, 32, n_tiles, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(k_tiles * n_tiles, 32, 32)
    )
    target_to_source = torch.empty(k_tiles * n_tiles, dtype=torch.int64)
    if k_tiles == 160:
        cols = 10
        for worker in range((n_tiles + cols - 1) // cols):
            valid = min(cols, n_tiles - worker * cols)
            for group in range(k_tiles // 4):
                bank = (worker + group) % 8
                for h in range(4):
                    page = worker * (k_tiles // 8) * cols + (group // 8) * 4 * valid + h * valid
                    targets = bank + 8 * torch.arange(page, page + valid)
                    source = (group * 4 + h) * n_tiles + worker * cols
                    target_to_source[targets] = torch.arange(source, source + valid)
    else:
        for worker in range(96):
            bank = worker % 8
            region = worker // 8
            for block in range(32):
                for h in range(4):
                    bank_page = region * 1024 + block * 32 + h * 8
                    target_pages = bank + 8 * torch.arange(bank_page, bank_page + 8)
                    source_page = (block * 4 + h) * n_tiles + worker * 8
                    target_to_source[target_pages] = torch.arange(source_page, source_page + 8)
    packed_tiles = source_tiles[target_to_source]
    return (
        packed_tiles.reshape(k_tiles, n_tiles, 32, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(weight.shape)
    )


def _build_dense_gate_up(gate_w, up_w, mesh, cache_path, packed_worker_banks=False):
    """Pack [up|gate] for one dense projection followed by ttnn.swiglu."""
    import torch

    packed = torch.cat(
        [up_w.to(torch.bfloat16).T.contiguous(), gate_w.to(torch.bfloat16).T.contiguous()],
        dim=-1,
    )
    if packed_worker_banks:
        packed = _repack_gate_up_for_worker_banks(packed)
    return ttnn.as_tensor(
        packed,
        dtype=ttnn.bfloat4_b,
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def _repack_down_for_worker_banks(weight):
    """Canonical down tiles: two N columns per worker, balanced over eight banks."""
    import torch

    k_tiles = weight.shape[0] // 32
    n_tiles = weight.shape[1] // 32
    if (k_tiles, n_tiles) not in ((384, 128), (544, 160)):
        raise ValueError(f"unsupported packed down tile geometry {k_tiles}x{n_tiles}")
    workers = n_tiles // 2
    banks = 8
    cols = 2
    block_h = 8
    blocks = k_tiles // block_h
    source_tiles = (
        weight.reshape(k_tiles, 32, n_tiles, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(k_tiles * n_tiles, 32, 32)
    )
    target_to_source = torch.empty(k_tiles * n_tiles, dtype=torch.int64)
    block_tiles = block_h * cols
    for worker in range(workers):
        bank = worker % banks
        region = worker // banks
        for block in range(blocks):
            bank_page = region * blocks * block_tiles + block * block_tiles
            targets = bank + banks * torch.arange(bank_page, bank_page + block_tiles)
            sources = torch.cat(
                [
                    torch.arange(
                        (block * block_h + h) * n_tiles + worker * cols,
                        (block * block_h + h) * n_tiles + (worker + 1) * cols,
                    )
                    for h in range(block_h)
                ]
            )
            target_to_source[targets] = sources
    packed_tiles = source_tiles[target_to_source]
    return (
        packed_tiles.reshape(k_tiles, n_tiles, 32, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape(weight.shape)
    )


def _build_packed_down(down_w, mesh, cache_path):
    import torch

    packed = _repack_down_for_worker_banks(
        down_w.to(torch.bfloat16).T.contiguous()
    )
    return ttnn.as_tensor(
        packed,
        dtype=ttnn.bfloat4_b,
        device=mesh,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        cache_file_name=cache_path,
    )


def load_mlp_weights(mesh_device, state_dict, tensor_cache_path=None, args=None) -> MLPWeights:
    """Per-layer MLP state: gate_proj, down_proj, up_proj weights."""
    tp = getattr(args, "num_devices", 1) if args is not None else 1
    down_bfp4 = os.environ.get("QWEN36_BFP4_MLP_DOWN") == "1"
    down_dtype = ttnn.bfloat4_b if down_bfp4 else ttnn.bfloat8_b
    down_cache_tag = ".bfp4" if down_bfp4 else ""

    if tp > 1:
        # TP: w1/w3 column-parallel (shard out dim), w2 row-parallel (shard in dim).
        # DRAM-sharded memcfgs from args.
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        # w1/w3 DRAM-WIDTH_SHARDED for decode (M=1 tile, ~+10% tok/s); w2 interleaved.
        # Cache uses `.dramshard` suffix — layout incompatible with interleaved cache
        # (as_tensor ignores requested memcfg on reload). Fallback if memcfgs absent.
        # 1D-decode (default) uses interleaved weights (its mcast decode matmul needs them).
        dram_sharded = (
            args is not None
            and getattr(args, "mlp_w1_weight_memcfg", None) is not None
            and not getattr(args, "mlp_1d_decode", False)
        )

        def cache(name, tag=""):
            return str(tensor_cache_path / f"mlp.{name}.weight{tag}.tp") if tensor_cache_path else None

        # Prefill-only packed [gate|up] AGMM weight (decode keeps w1/w3; extra DRAM ~w1+w3/layer).
        wgu = (
            _build_gate_up(
                state_dict["gate_proj.weight"],
                state_dict["up_proj.weight"],
                mesh_device,
                tp,
                cache("gate_up", ".swiglu"),
            )
            if tpc.mlp_gateup_agmm_enabled(tp)
            else None
        )

        if dram_sharded:
            return MLPWeights(
                w1=tpc.shard_w(
                    state_dict["gate_proj.weight"],
                    mesh_device,
                    dim=-1,
                    memory_config=args.mlp_w1_weight_memcfg,
                    cache_path=cache("gate_proj", ".dramshard"),
                    dtype=ttnn.bfloat4_b,
                ),
                w3=tpc.shard_w(
                    state_dict["up_proj.weight"],
                    mesh_device,
                    dim=-1,
                    memory_config=args.mlp_w3_weight_memcfg,
                    cache_path=cache("up_proj", ".dramshard"),
                    dtype=ttnn.bfloat4_b,
                ),
                w2=tpc.shard_w(
                    state_dict["down_proj.weight"],
                    mesh_device,
                    dim=0,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    cache_path=cache("down_proj", down_cache_tag),
                    dtype=down_dtype,
                ),
                w_gate_up=wgu,
            )

        # Default: INTERLEAVED DRAM shards; ttnn.linear works for decode and prefill.
        return MLPWeights(
            w1=tpc.shard_w(
                state_dict["gate_proj.weight"],
                mesh_device,
                dim=-1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("gate_proj"),
                dtype=ttnn.bfloat4_b,
            ),
            w3=tpc.shard_w(
                state_dict["up_proj.weight"],
                mesh_device,
                dim=-1,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("up_proj"),
                dtype=ttnn.bfloat4_b,
            ),
            w2=tpc.shard_w(
                state_dict["down_proj.weight"],
                mesh_device,
                dim=0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                cache_path=cache("down_proj", down_cache_tag),
                dtype=down_dtype,
            ),
            w_gate_up=wgu,
        )

    from models.demos.blackhole.qwen36.tt.model_config import evaluation_weight_dtype

    gate_up_dtype = evaluation_weight_dtype("mlp_gate_up", tensor_cache_path, ttnn.bfloat4_b)
    down_dtype = evaluation_weight_dtype("mlp_down", tensor_cache_path, down_dtype)
    # Select packed readers per family, never globally downgrade other layers.
    down_bfp4 = down_dtype == ttnn.bfloat4_b
    down_cache_tag = ".bfp4" if down_bfp4 else ""

    def load(name, dtype, cache_tag=""):
        t = state_dict[f"{name}.weight"].T.contiguous()  # [in, out] for ttnn.linear
        return ttnn.as_tensor(
            t,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            cache_file_name=(tensor_cache_path / f"mlp.{name}.weight{cache_tag}") if tensor_cache_path else None,
        )

    # Evaluation may raise gate/up precision; packed kernels remain BFP4-only.
    fused_gate_up = os.environ.get("QWEN36_FUSED_GATE_UP") == "1" and gate_up_dtype == ttnn.bfloat4_b
    dense_gate_up = (
        _build_dense_gate_up(
            state_dict["gate_proj.weight"],
            state_dict["up_proj.weight"],
            mesh_device,
            (tensor_cache_path / "mlp.gate_up.weight.dense") if tensor_cache_path else None,
        )
        if fused_gate_up and os.environ.get("QWEN36_FUSED_GATE_UP_PACKED") != "1"
        else None
    )
    dense_gate_up_packed = (
        _build_dense_gate_up(
            state_dict["gate_proj.weight"],
            state_dict["up_proj.weight"],
            mesh_device,
            (tensor_cache_path / f"mlp.gate_up.weight.dense.packed-worker-bank.k{state_dict['gate_proj.weight'].shape[1] // 32}")
            if tensor_cache_path
            else None,
            packed_worker_banks=True,
        )
        if fused_gate_up and os.environ.get("QWEN36_FUSED_GATE_UP_PACKED") == "1"
        else None
    )
    down_decode_packed = (
        _build_packed_down(
            state_dict["down_proj.weight"],
            mesh_device,
            (tensor_cache_path / "mlp.down_proj.weight.bfp4.packed-worker-bank")
            if tensor_cache_path
            else None,
        )
        if down_bfp4 and os.environ.get("QWEN36_MLP_DOWN_PACKED") == "1"
        else None
    )
    if dense_gate_up_packed is not None and weight_prefetch.enabled("gate_up", tp):
        import torch

        weight_prefetch.register(
            "gate_up",
            dense_gate_up_packed,
            torch.cat(
                [
                    state_dict["up_proj.weight"].to(torch.bfloat16).T.contiguous(),
                    state_dict["gate_proj.weight"].to(torch.bfloat16).T.contiguous(),
                ],
                dim=-1,
            ),
            mesh_device,
            (tensor_cache_path / "mlp.gate_up.weight.dense.prefetch") if tensor_cache_path else None,
            in0_block_w=2,
        )
    if down_decode_packed is not None and weight_prefetch.enabled("down", tp):
        import torch

        weight_prefetch.register(
            "down",
            down_decode_packed,
            state_dict["down_proj.weight"].to(torch.bfloat16).T.contiguous(),
            mesh_device,
            (tensor_cache_path / "mlp.down_proj.weight.bfp4.prefetch") if tensor_cache_path else None,
            in0_block_w=8,
        )
    return MLPWeights(
        w1=None if fused_gate_up else load("gate_proj", gate_up_dtype),
        w2=down_decode_packed if down_decode_packed is not None else load("down_proj", down_dtype, down_cache_tag),
        w3=None if fused_gate_up else load("up_proj", gate_up_dtype),
        w_gate_up_dense=dense_gate_up_packed if dense_gate_up_packed is not None else dense_gate_up,
        w_gate_up_dense_packed=dense_gate_up_packed,
        w2_decode_packed=down_decode_packed,
    )


class Qwen36MLP:
    """SwiGLU feed-forward network for Qwen3.5."""

    def __init__(self, mesh_device, state_dict, tensor_cache_path=None, args=None, tt_ccl=None):
        self.device = mesh_device
        self.args = args
        self.tt_ccl = tt_ccl
        self.num_devices = getattr(args, "num_devices", 1) if args is not None else 1
        # 1D-decode (default): small-grid 1D matmuls beat the ~80-core DRAM-sharded grid on the
        # bandwidth-bound skinny decode MLP matmuls (see test_mlp_matmul_sweep). Forces interleaved weights.
        self._mlp_1d_decode = args is not None and getattr(args, "mlp_1d_decode", False)
        # Match load_mlp_weights dram_sharded condition for layout consistency.
        self._dram_sharded = (
            self.num_devices > 1
            and args is not None
            and getattr(args, "mlp_w1_weight_memcfg", None) is not None
            and not self._mlp_1d_decode
        )
        # Prefill fused-swiglu AGMM (ff_norm skips its AG; layer.py sets _fuse_ff_agmm to match).
        from models.demos.blackhole.qwen36.tt import tp_common as tpc

        self._fuse_gateup_agmm = tpc.mlp_gateup_agmm_enabled(self.num_devices)
        self.weights = load_mlp_weights(mesh_device, state_dict, tensor_cache_path, args=args)
        self.compute_kernel_config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        # fuse_swiglu AGMM: fp32 acc (subblock_w=4) to match GDN/attn in-proj.
        self.compute_kernel_config_agmm = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        self.compute_kernel_config_decode = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        self._single_1d_decode = (
            self.num_devices == 1
            and os.environ.get("QWEN36_SINGLE_1D_DECODE") == "1"
        )
        self._single_fused_gate_up = self._single_1d_decode and self.weights.w_gate_up_dense is not None
        if self._single_1d_decode:
            grid_w = int(os.environ.get("QWEN36_DECODE_GRID_W", "11"))
            if not self._single_fused_gate_up:
                self._single_w1_pc = tpc.create_matmul_1d_decode_progcfg(
                    1,
                    self.weights.w1.shape[-2],
                    self.weights.w1.shape[-1],
                    num_cores=44,
                    fused_activation=ttnn.UnaryOpType.SILU,
                    grid_w=grid_w,
                )
                self._single_w3_pc = tpc.create_matmul_1d_decode_progcfg(
                    1,
                    self.weights.w3.shape[-2],
                    self.weights.w3.shape[-1],
                    num_cores=44,
                    grid_w=grid_w,
                )
            if self._single_fused_gate_up:
                if self.weights.w_gate_up_dense_packed is not None:
                    self._single_gate_up_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                        compute_with_storage_grid_size=(11, 10) if self.weights.w_gate_up_dense.shape[-2] == 5120 else (11, 9),
                        in0_block_w=2,
                        out_subblock_h=1,
                        out_subblock_w=2 if self.weights.w_gate_up_dense.shape[-2] == 5120 else 4,
                        per_core_M=1,
                        per_core_N=10 if self.weights.w_gate_up_dense.shape[-2] == 5120 else 8,
                        fuse_batch=True,
                        fused_activation=None,
                        mcast_in0=True,
                    )
                else:
                    self._single_gate_up_pc = tpc.create_matmul_1d_decode_progcfg(
                        1,
                        self.weights.w_gate_up_dense.shape[-2],
                        self.weights.w_gate_up_dense.shape[-1],
                        num_cores=int(os.environ.get("QWEN36_FUSED_GATE_UP_CORES", "88")),
                        grid_w=grid_w,
                    )
            if self.weights.w2_decode_packed is not None:
                self._single_w2_pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                    compute_with_storage_grid_size=(11, 8) if self.weights.w2.shape[-1] == 5120 else (11, 6),
                    in0_block_w=8,
                    out_subblock_h=1,
                    out_subblock_w=2,
                    per_core_M=1,
                    per_core_N=2,
                    fuse_batch=True,
                    fused_activation=None,
                    mcast_in0=True,
                )
            else:
                self._single_w2_pc = tpc.create_matmul_1d_decode_progcfg(
                    1,
                    self.weights.w2.shape[-2],
                    self.weights.w2.shape[-1],
                    num_cores=33,
                    grid_w=grid_w,
                )

    def forward(self, x):
        if self.num_devices > 1:
            return self._forward_tp(x)
        w = self.weights
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config
        # Leave room for matmul circular buffers beside persistent GDN state.
        l1_limit = 1 if os.environ.get("QWEN36_GENERIC_BASELINE") == "1" else 256
        mc = ttnn.L1_MEMORY_CONFIG if T <= l1_limit else ttnn.DRAM_MEMORY_CONFIG
        if self._single_1d_decode and T <= 1:
            # Normalize once to packed rows and preserve the caller's output rank.
            # In particular, verification enters as [1, 1, M, D], not [M, 1, D].
            input_shape = list(x.shape)
            batch = int(x.shape[0]) * (int(x.shape[2]) if len(x.shape) == 4 else 1)
            x_il = ttnn.reshape(x, [1, 1, batch, x.shape[-1]])

            def decode_linear(inp, weight, program_config):
                return weight_prefetch.linear(
                    inp,
                    weight,
                    compute_kernel_config=ckc,
                    program_config=program_config,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                )

            if self._single_fused_gate_up:
                decode_gate_up_weight = (
                    w.w_gate_up_dense_packed
                    if w.w_gate_up_dense_packed is not None
                    else w.w_gate_up_dense
                )
                gate_up = decode_linear(x_il, decode_gate_up_weight, self._single_gate_up_pc)
                if w.w_gate_up_dense_packed is not None and 1 <= batch <= 32:
                    hidden = fused_swiglu(gate_up)
                    ttnn.deallocate(gate_up)
                else:
                    half = gate_up.shape[-1] // 2
                    up = ttnn.slice(
                        gate_up,
                        (0, 0, 0, 0),
                        (1, 1, batch, half),
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    gate = ttnn.slice(
                        gate_up,
                        (0, 0, 0, half),
                        (1, 1, batch, gate_up.shape[-1]),
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    ttnn.deallocate(gate_up)
                    gate_act = ttnn.silu(gate, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(gate)
                    hidden = ttnn.mul(gate_act, up, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(gate_act)
                    ttnn.deallocate(up)
                down_weight = w.w2_decode_packed if w.w2_decode_packed is not None else w.w2
                output = decode_linear(hidden, down_weight, self._single_w2_pc)
                ttnn.deallocate(hidden)
                return ttnn.reshape(output, input_shape[:-1] + [output.shape[-1]])

            w1_out = decode_linear(x_il, w.w1, self._single_w1_pc)
            w3_out = decode_linear(x_il, w.w3, self._single_w3_pc)
            hidden = ttnn.mul(
                w1_out, w3_out, memory_config=ttnn.L1_MEMORY_CONFIG
            )
            ttnn.deallocate(w1_out)
            ttnn.deallocate(w3_out)
            down_weight = w.w2_decode_packed if w.w2_decode_packed is not None else w.w2
            output = decode_linear(hidden, down_weight, self._single_w2_pc)
            ttnn.deallocate(hidden)
            return ttnn.reshape(output, input_shape[:-1] + [output.shape[-1]])

        def prefill_linear(inp, weight, activation=None, tune=False):
            from models.demos.blackhole.qwen36.tt import tp_common as tpc

            pc = None
            if weight is w.w_gate_up_dense_packed or weight is w.w2_decode_packed:
                # Canonical packed weights through the 2D multicast matmul: the in1 sender
                # translates logical tiles to packed pages, and each N slab is read once and
                # multicast to every M row-block, so weights are reused across rows exactly as
                # for unpacked weights (the streamed-N 1D reader re-read them per row-block).
                # Measured at 2048 rows beside the 749,568 B/core resident GDN state:
                # down 29.9 -> 1.8 ms, gate/up 17.2 -> 4.7 ms; larger blocks clash with L1.
                # Up to 4 row tiles the 2D grid streams the weight through only its ~10 top-row
                # readers; the packed decode geometry (activations multicast, every core reading
                # its own N slab) reads it at full bandwidth with the same K order: bitwise equal.
                decode_pc = self._single_gate_up_pc if weight is w.w_gate_up_dense_packed else self._single_w2_pc
                m_tiles = (T + 31) // 32
                if m_tiles <= 4 and isinstance(decode_pc, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig):
                    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                        compute_with_storage_grid_size=decode_pc.compute_with_storage_grid_size,
                        in0_block_w=decode_pc.in0_block_w,
                        out_subblock_h=1,
                        out_subblock_w=decode_pc.out_subblock_w,
                        per_core_M=m_tiles,
                        per_core_N=decode_pc.per_core_N,
                        fuse_batch=True,
                        fused_activation=None,
                        mcast_in0=True,
                    )
                else:
                    pc = _packed_prefill_program_config(T, int(weight.shape[-2]), int(weight.shape[-1]))
            elif T > 1 and tune and os.environ.get("QWEN36_GENERIC_BASELINE") != "1":
                pc = tpc.create_prefill_mlp_matmul_program_config(
                    T, weight.shape[-2], weight.shape[-1],
                    max_cols=self.device.compute_with_storage_grid_size().x,
                    fused_activation=ttnn.UnaryOpType.SILU if activation == "silu" else None,
                )
                # Bound FP32 partial-output storage independently of the core's
                # total output region; full per-core blocks exceed P150 L1.
                pc.out_block_h = 1
                pc.out_block_w = max(
                    width
                    for width in range(pc.out_subblock_w, min(16, pc.per_core_N) + 1, pc.out_subblock_w)
                    if pc.per_core_N % width == 0
                )
            return ttnn.linear(
                inp, weight, compute_kernel_config=ckc, memory_config=mc,
                program_config=pc, activation=activation if pc is None else None,
            )

        if w.w_gate_up_dense is not None:
            gate_up = prefill_linear(x, w.w_gate_up_dense)
            if (
                w.w_gate_up_dense_packed is not None
                and len(gate_up.shape) == 3 and int(gate_up.shape[-1]) == 34816 and T % 32 == 0 and T >= 128
                and tuple(gate_up.padded_shape) == tuple(gate_up.shape)
            ):
                # One exact kernel for slice(up) + slice(gate) + silu + mul (see fused_swiglu).
                hidden = fused_swiglu_rows(gate_up, mc)
                ttnn.deallocate(gate_up)
                output = prefill_linear(hidden, w.w2, tune=True)
                ttnn.deallocate(hidden)
                return output
            half = gate_up.shape[-1] // 2
            up = ttnn.slice(
                gate_up,
                (0, 0, 0),
                (gate_up.shape[0], gate_up.shape[1], half),
                memory_config=mc,
            )
            gate = ttnn.slice(
                gate_up,
                (0, 0, half),
                (gate_up.shape[0], gate_up.shape[1], gate_up.shape[-1]),
                memory_config=mc,
            )
            ttnn.deallocate(gate_up)
            gate_act = ttnn.silu(gate, memory_config=mc)
            ttnn.deallocate(gate)
            hidden = ttnn.mul(gate_act, up, memory_config=mc)
            ttnn.deallocate(gate_act)
            ttnn.deallocate(up)
            output = prefill_linear(hidden, w.w2, tune=True)
            ttnn.deallocate(hidden)
            return output
        w1_out = prefill_linear(x, w.w1, activation="silu", tune=T >= 2048)
        w3_out = prefill_linear(x, w.w3, tune=T >= 2048)
        hidden = ttnn.mul(w1_out, w3_out, memory_config=mc)
        ttnn.deallocate(w1_out)
        ttnn.deallocate(w3_out)
        output = prefill_linear(hidden, w.w2, tune=True)
        ttnn.deallocate(hidden)
        return output

    def _forward_tp(self, x):
        """TP forward: replicated input; reduce-scatter output fractured on hidden dim."""
        from models.demos.blackhole.qwen36.tt import tp_common as tpc
        from models.tt_transformers.tt.ccl import tt_all_reduce

        w = self.weights
        args = self.args
        T = x.shape[1] if len(x.shape) >= 3 else 1
        ckc = self.compute_kernel_config_decode if T <= 1 else self.compute_kernel_config

        mc = ttnn.DRAM_MEMORY_CONFIG
        _silu_fused = False
        # Prefill: x is K-sharded (ff_norm skipped AG); fused AG + [gate|up] + SwiGLU
        _fused_gu = self._fuse_gateup_agmm and x.shape[-2] > ttnn.TILE_SIZE and w.w_gate_up is not None
        if _fused_gu:
            hidden = tpc.all_gather_swiglu_prefill(
                x, w.w_gate_up, self.tt_ccl, self.compute_kernel_config_agmm, args.ccl_topology()
            )
            _silu_fused = True
        elif getattr(self, "_dram_sharded", False) and x.shape[-2] <= ttnn.TILE_SIZE:
            # DRAM-WIDTH_SHARDED w1/w3 decode (M=1 tile). Prefill uses fused AGMM above.
            x_sh = ttnn.to_memory_config(x, args.act_shard_hidden)
            w1_out = ttnn.linear(
                x_sh,
                w.w1,
                compute_kernel_config=ckc,
                program_config=args.mlp_w1_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            w3_out = ttnn.linear(
                x_sh,
                w.w3,
                compute_kernel_config=ckc,
                program_config=args.mlp_w3_progcfg,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            )
            ttnn.deallocate(x_sh)
            # Keep gate/up in L1 for mul → w2 (avoid L1→DRAM→L1).
            w1_out = ttnn.to_memory_config(w1_out, ttnn.L1_MEMORY_CONFIG)
            w3_out = ttnn.to_memory_config(w3_out, ttnn.L1_MEMORY_CONFIG)
        elif self._mlp_1d_decode and x.shape[-2] <= ttnn.TILE_SIZE:
            # 1D mcast decode matmuls on a small explicit grid, silu fused in the w1 progcfg.
            # mcast_in0 needs interleaved in0, but ff-norm hands us a width-shard -> interleave first.
            x_il = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
            w1_out = ttnn.linear(
                x_il,
                w.w1,
                compute_kernel_config=ckc,
                program_config=args.mlp_w1_decode_1d_progcfg,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            w3_out = ttnn.linear(
                x_il,
                w.w3,
                compute_kernel_config=ckc,
                program_config=args.mlp_w3_decode_1d_progcfg,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )
            ttnn.deallocate(x_il)
            _silu_fused = True
        elif x.shape[-2] > ttnn.TILE_SIZE:
            # Prefill (M>1 tile, compute-bound): FPU-tuned 2D config (grid width -> 1x4 subblock,
            # in0_block_w=4) beats ttnn-auto's 1x1 stall ~2.7x (test_mlp_matmul_sweep_prefill). SILU fused.
            seq = x.shape[-2]
            # max_cols = device worker-grid width (11 on BH): wide grid (gate/up -> 9x10) vs old 8-wide.
            _gw = getattr(args, "decode_grid_w", 8)
            # TP-selected prefill tuning; absent (single-device 9B) => frozen TP=4 behavior.
            _pt = getattr(args, "prefill_tuning", None)
            pc_gate = tpc.create_prefill_mlp_matmul_program_config(
                seq, args.dim, w.w1.shape[-1], fused_activation=ttnn.UnaryOpType.SILU, max_cols=_gw, tuning=_pt
            )
            pc_up = tpc.create_prefill_mlp_matmul_program_config(
                seq, args.dim, w.w3.shape[-1], max_cols=_gw, tuning=_pt
            )
            # L1 output (gate/up outputs; down output via mc_out below): +FPU, avoids the DRAM round-trip
            # (test_mlp_matmul_sweep_prefill *_outL1). The [seq,N] tensors fit L1 at the prefill chunk.
            w1_out = ttnn.linear(
                x, w.w1, compute_kernel_config=ckc, program_config=pc_gate, memory_config=ttnn.L1_MEMORY_CONFIG
            )
            w3_out = ttnn.linear(
                x, w.w3, compute_kernel_config=ckc, program_config=pc_up, memory_config=ttnn.L1_MEMORY_CONFIG
            )
            _silu_fused = True
        else:
            # Interleaved weights: auto matmul program for decode and prefill.
            w1_out = ttnn.linear(x, w.w1, activation="silu", compute_kernel_config=ckc, memory_config=mc)
            w3_out = ttnn.linear(x, w.w3, compute_kernel_config=ckc, memory_config=mc)
            _silu_fused = True

        # gated activation (down-proj INPUT): L1 in decode, DRAM in prefill. The L1 win is OUTPUT-only;
        # keeping both down input (hidden) and output (partial) in L1 at seq 2048 overflows L1.
        _prefill_tuned = x.shape[-2] > ttnn.TILE_SIZE and _silu_fused
        # gate * up (skipped when _fused_gu already produced `hidden` with SwiGLU in-kernel).
        if not _fused_gu:
            mc_out = ttnn.L1_MEMORY_CONFIG if x.shape[-2] <= ttnn.TILE_SIZE else mc
            # Standalone silu only on DRAM-sharded decode path (SILU not fused there).
            if _silu_fused:
                hidden = ttnn.mul(w1_out, w3_out, memory_config=mc_out)
                ttnn.deallocate(w1_out)
            else:
                w1_act = ttnn.silu(w1_out, memory_config=mc_out)
                ttnn.deallocate(w1_out)
                hidden = ttnn.mul(w1_act, w3_out, memory_config=mc_out)
                ttnn.deallocate(w1_act)
            ttnn.deallocate(w3_out)
        # Prefill w2: 2D progcfg on (8,10); decode (M<=32) keeps ttnn-auto.
        w2_pc = None
        if self._mlp_1d_decode and hidden.shape[-2] <= ttnn.TILE_SIZE:
            # 1D mcast decode down-proj on a small explicit grid (~16 cores).
            w2_pc = args.mlp_w2_decode_1d_progcfg
        elif hidden.shape[-2] > ttnn.TILE_SIZE:
            # Prefill down-proj: subblock-tuned 2D config with the wide grid (max_cols=device width),
            # off the generic 8-wide prefill_progcfg. Output L1 via mc_w2_out below.
            w2_pc = tpc.create_prefill_mlp_matmul_program_config(
                hidden.shape[-2],
                hidden.shape[-1],
                w.w2.shape[-1],
                max_cols=getattr(args, "decode_grid_w", 8),
                tuning=getattr(args, "prefill_tuning", None),
            )
        # down-proj OUTPUT in L1 for the tuned prefill path (DRAM input `hidden` + L1 output = the
        # validated sweep outL1 config; tt_all_reduce already consumes an L1 partial).
        mc_w2_out = ttnn.L1_MEMORY_CONFIG if (x.shape[-2] <= ttnn.TILE_SIZE or _prefill_tuned) else mc
        partial = ttnn.linear(hidden, w.w2, compute_kernel_config=ckc, memory_config=mc_w2_out, program_config=w2_pc)
        ttnn.deallocate(hidden)

        # tt_all_reduce on (1,4) mesh reduce-scatters to hidden dim (dim=3).
        out = tt_all_reduce(
            partial,
            self.device,
            self.tt_ccl,
            cluster_axis=0,
            dim=3,
            topology=args.ccl_topology(),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return out
