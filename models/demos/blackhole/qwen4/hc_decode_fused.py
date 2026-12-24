# SPDX-FileCopyrightText: © 2026 Olof Johansson <olof@lixom.net>
# SPDX-License-Identifier: Apache-2.0
#
# From olofj/tt-metal dcc2c0c43584, models/demos/blackhole/qwen4_a3b/tt/fused/hc.py and kernels/hc_*. Changed for this
# model: 8 DRAM banks only, one stream buffer for all row counts, 8-row tiles for 2 to 4 rows, x as a new bf16 tensor per
# read, conversions to and from [1, 4, rows, 2048] tiles, and the interface of Qwen4HyperConnection.
"""Fused hyper-connections for decode (QWEN4_HC_DECODE_FUSED=1, default 0). NOT EXACT: other roundings than the separate
programs of hc_kernels.py, so all decode row counts switch together. Prefill keeps its own programs.

One program per site: X_s += gate_s * y (the previous sublayer), then rms norm, 8192 -> 256 -> 8192, the mix to the next
sublayer's input and its 4 gates. The streams X are exact fp32 in L1, one page per column worker; the same program without
gate weights is the final mixer. Decode row t sees the operations of a one-row call on its own values, so its result does
not depend on the number of rows (1 to 4).

* 64 workers, one per column tile of 32 values: write, sums of squares, normalize, their slice of the down matmul (partial
  sums go to the collectors), their output tile of the up matmul for the 4 streams, the mix. A worker's weights lie together
  in one DRAM bank.
* 1 norm core: 1 / rms of the 4 streams, later the 4 gates.
* 4 collectors (8 for 2 to 4 rows): add the partial sums, silu; one multicasts the 256 values.
"""
import os
from pathlib import Path
import struct

import torch

import ttnn

HC, HIDDEN, RANK = 4, 2048, 256
NT = HIDDEN // 32  # column tiles per stream = workers
ND = RANK // 32
N_DN, N_IJ, N_UP = HC * ND, HC, HC * ND  # weight tiles per worker
BANKS = 8
MAX_ROWS = 4
X_PAGE = HC * 32 * 4 * 8  # bytes of a stream page: 4 tiles of 8x32 fp32; one row uses the first 512
MAGIC = 0x600DF1A6  # "data landed" flag in the last word of a multicast
_KERNELS = Path(__file__).resolve().parent / "hc_olof"

CB_INV, CB_M, CB_PART = 0, 1, 2  # on every core, at the same L1 address
CB_X, CB_Y, CB_G, CB_NW, CB_WD, CB_WI, CB_WU, CB_ONES, CB_STAGE = range(3, 12)
CB_ROW1, CB_ZERO = 12, 13
CB_XO, CB_SQ, CB_SS, CB_XN, CB_PO, CB_O, CB_XND, CB_TMP = range(16, 24)
CB_MO = 16
CB_INVO, CB_IO = 16, 17
SEM_Q, SEM_P = 0, 1


def enabled() -> bool:
    return os.environ.get("QWEN4_HC_DECODE_FUSED", "0").strip() == "1"


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))


def _cb(cores, n, index, dtype, page, tile=None):
    fmt = dict(buffer_index=index, data_format=dtype, page_size=page)
    if tile is not None:
        fmt["tile"] = tile
    return ttnn.CBDescriptor(total_size=n * page, core_ranges=cores, format_descriptors=[ttnn.CBFormatDescriptor(**fmt)])


def _row_placement(device, per_bank, reserved):
    """per_bank logical cores for each DRAM bank: on the row of the bank's optimal NOC0 worker, its own row segment first,
    then the rest of the row, then the rows above and below."""
    opt = [(int(c.x), int(c.y)) for c in device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)]
    grid = device.compute_with_storage_grid_size()
    used, out, cand = set(reserved), {}, {}
    for b, (wx, wy) in enumerate(opt):
        mates = sorted(x for x, y in opt if y == wy)
        k = mates.index(wx)
        lo, hi = (wx if k else 0), (mates[k + 1] if k + 1 < len(mates) else grid.x)
        rows = [(wy, range(lo, hi)), (wy, range(grid.x))]
        rows += [(wy + d, range(grid.x)) for dd in range(1, grid.y) for d in (-dd, dd)]
        cand[b], out[b] = rows, []
    for phase in range(max(len(c) for c in cand.values())):
        for b, (wx, _) in enumerate(opt):
            if phase >= len(cand[b]):
                continue
            y, xs = cand[b][phase]
            if not 0 <= y < grid.y:
                continue
            for x in sorted(xs, key=lambda x: (abs(x - wx), x)):
                if len(out[b]) < per_bank and (x, y) not in used:
                    used.add((x, y))
                    out[b].append((x, y))
    assert all(len(cores) == per_bank for cores in out.values()), out
    return out


class _Placement:
    """Cores for a number of collectors, and what the kernels are told about them (hc_olof/hc_place.hpp)."""

    def __init__(self, device, collectors):
        grid = device.compute_with_storage_grid_size()
        self.nc = collectors
        row_end = [(grid.x - 1 - i, grid.y - 1) for i in range(1 + collectors)]
        norm, colls = (0, 1 + collectors), [(0, 1 + i) for i in range(collectors)]
        place = _row_placement(device, NT // BANKS, {*row_end, norm, *colls})
        rects = [_rect(1, 0, grid.x - 1, grid.y - 1), _rect(0, 0, 0, 0)]
        if collectors + 2 < grid.y:
            rects.append(_rect(0, collectors + 2, 0, grid.y - 1))
        self.workers = ttnn.CoreRangeSet(rects)
        self.everywhere = ttnn.CoreRangeSet([_rect(0, 0, grid.x - 1, grid.y - 1)])
        self.norm = ttnn.CoreRangeSet([_rect(*norm, *norm)])
        self.collectors = ttnn.CoreRangeSet([_rect(0, 1, 0, collectors)])
        self.both = ttnn.CoreRangeSet([_rect(0, 1, 0, 1 + collectors)])
        # A kernel finds its role from its own coordinates: one byte per logical core, the column tile of a worker.
        table = [0xFF] * (4 * 28)
        for v in range(NT):
            x, y = place[v % BANKS][v // BANKS]
            table[y * grid.x + x] = v
        self.table = [int.from_bytes(bytes(table[4 * i : 4 * i + 4]), "little") for i in range(28)]

        def noc(c):
            p = device.worker_core_from_logical_core(ttnn.CoreCoord(*c))
            return int(p.x), int(p.y)

        (x0, y0), (x1, y1), (nx, ny) = noc((0, 0)), noc((grid.x - 1, grid.y - 1)), noc(norm)
        self.named = dict(gx=grid.x, nx=nx, ny=ny, rx0=x0, ry0=y0, rx1=x1, ry1=y1, dests=grid.x * grid.y - 1, cv=1, c0=1)
        for i in range(8):
            cx, cy = noc(colls[i]) if i < collectors else (0, 0)
            self.named.update({f"cx{i}": cx, f"cy{i}": cy})


class HCSite:
    """Weights of one hyper-connection, packed per worker: worker v = column tile v, bank v % 8, slot v // 8. In its bank its
    32 down tiles (stream, output) then its 32 up tiles (stream, input), 4 gate tiles and one page of norm weights."""

    def __init__(self, device, state_dict, prefix):
        get = lambda name: state_dict[f"{prefix}.{name}.weight"].float()  # noqa: E731
        norm = (get("hc_norm") + 1.0).reshape(HC, NT, 32)
        down = get("input_mix_weight_down").T.reshape(HC, NT, 32, ND, 32).permute(1, 0, 3, 2, 4)  # [v, s, n]
        up = get("input_mix_weight_up").T.reshape(ND, 32, HC, NT, 32).permute(3, 2, 0, 1, 4)  # [v, s, k]
        packed = torch.cat([down.reshape(NT, N_DN, 32, 32), up.reshape(NT, N_UP, 32, 32)], dim=1)
        self.weights = self._put(device, packed, ttnn.bfloat8_b)
        self.gates = None
        if f"{prefix}.block_inject_weight.weight" in state_dict:
            gate = torch.zeros(HC * HIDDEN, 32)
            gate[:, :HC] = get("block_inject_weight").T
            self.gates = self._put(device, gate.reshape(HC, NT, 32, 32).permute(1, 0, 2, 3), ttnn.bfloat16)
        self.norm = ttnn.from_torch(
            norm.permute(1, 0, 2).reshape(1, 1, NT, HC * 32).contiguous(), dtype=ttnn.float32,
            layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    @staticmethod
    def _put(device, tiles, dtype):
        """tiles [worker, n, 32, 32] -> one tile per page, tile t of worker v on page ((v // 8) * n + t) * 8 + v % 8."""
        n = tiles.shape[1]
        pages = tiles.reshape(NT // BANKS, BANKS, n, 32, 32).permute(0, 2, 1, 3, 4)
        return ttnn.from_torch(
            pages.reshape(1, 1, -1, 32).contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )


class HCDecode:
    """Shared by all sites of a model and its draft layer: the stream buffer, the gates of the last read and the placements.
    Made once, before any trace capture. Only one row count is live at a time."""

    def __init__(self, device):
        grid = device.compute_with_storage_grid_size()
        if (
            device.get_num_devices() != 1 or not ttnn.device.is_blackhole(device) or (grid.x, grid.y) != (11, 10)
            or device.dram_grid_size().x != BANKS
        ):
            raise ValueError("QWEN4_HC_DECODE_FUSED=1 needs one Blackhole device with an 11x10 grid and 8 DRAM banks")
        self.device = device
        rm = dict(dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
        self.x = ttnn.from_torch(torch.zeros(1, 1, NT, X_PAGE // 4), **rm)
        self.gates = ttnn.from_torch(torch.zeros(1, 1, 1, HC * MAX_ROWS), **rm)
        self._placements = {nc: _Placement(device, nc) for nc in (4, 8)}

    def placement(self, rows):
        return self._placements[4 if rows == 1 else 8]

    def load(self, tiles):
        """bf16 [1, 1 or 4, rows, 2048] tiles -> an HCStream; one stream is copied to all four (the embeddings)."""
        streams, rows = int(tiles.shape[1]), int(tiles.shape[2])
        if (
            streams not in (1, HC) or not 1 <= rows <= MAX_ROWS or int(tiles.shape[3]) != HIDDEN
            or tiles.dtype != ttnn.bfloat16 or tiles.layout != ttnn.TILE_LAYOUT or tiles.is_sharded()
        ):
            raise ValueError(f"fused hyper-connections: unsupported stream {tuple(tiles.shape)} {tiles.dtype}")
        dram = tiles.memory_config().buffer_type == ttnn.BufferType.DRAM
        block = HC * 2 * 64 * (1 if rows == 1 else 8)
        self._convert("hc_load.cpp", rows, dict(streams=streams, dram=int(dram)), streams * 1024 + block, tiles, self.x)
        return HCStream(self, rows)

    def _convert(self, kernel, rows, named, scratch, src, dst):
        cores = ttnn.CoreRangeSet([_rect(0, 0, 7, 7)])
        k = ttnn.KernelDescriptor(
            kernel_source=str(_KERNELS / kernel), core_ranges=cores,
            named_compile_time_args=[("rows", rows), ("x_page", X_PAGE), *named.items()],
            common_runtime_args=[int(src.buffer_address()), int(dst.buffer_address())],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        cb = _cb(cores, 1, 0, ttnn.float32, scratch)
        ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[k], cbs=[cb], semaphores=[]))


class HCStream:
    """The 4 streams of `rows` decode rows during one step. Takes the place of the [1, 4, rows, 2048] tensor."""

    def __init__(self, shared, rows):
        self.shared, self.rows = shared, rows

    @property
    def shape(self):
        return (1, HC, self.rows, HIDDEN)

    def step(self, y=None, site=None):
        """One program: add y with the gates of the last read (y given), then read `site` (given) -> x [1, 1, rows, 2048]."""
        x = None
        if site is not None:
            x = ttnn.empty([1, 1, self.rows, HIDDEN], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=self.shared.device, memory_config=ttnn.L1_MEMORY_CONFIG)
        _run(self.shared, self.rows, y, site, x)
        return x

    def tiles(self):
        """-> a new bf16 tensor [1, 4, rows, 2048] in L1, rounded to nearest even."""
        out = ttnn.empty([1, HC, self.rows, HIDDEN], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         device=self.shared.device, memory_config=ttnn.L1_MEMORY_CONFIG)
        block = HC * 2 * 64 * (1 if self.rows == 1 else 8)
        self.shared._convert("hc_store.cpp", self.rows, {}, block + HC * 2048, self.shared.x, out)
        return out


def free(t):
    """ttnn.deallocate for a tensor; a stream has nothing of its own to free."""
    if not isinstance(t, HCStream):
        ttnn.deallocate(t)


def _run(shared, rows, y, site, x):
    p = shared.placement(rows)
    write, read = y is not None, site is not None
    gates = read and site.gates is not None
    tr = 1 if rows == 1 else 8  # rows of an activation tile
    f32, bf = ttnn.float32, ttnn.bfloat16
    address = lambda t: 0 if t is None else int(t.buffer_address())  # noqa: E731
    y_l1 = 0
    if write:
        if (
            tuple(y.shape)[-2:] != (rows, HIDDEN) or y.dtype != bf or y.layout != ttnn.TILE_LAYOUT or y.is_sharded()
        ):
            raise ValueError(f"fused hyper-connections: unsupported sublayer output {tuple(y.shape)} {y.dtype}")
        y_l1 = int(y.memory_config().buffer_type == ttnn.BufferType.L1)
    kpc = ND // p.nc  # tiles of the 256 values per collector
    row1, tiny, t32 = (ttnn.TileDescriptor(ttnn.Tile(s)) for s in ((1, 32), (tr, 32), (32, 32)))
    wtile = 1088 if read else 0
    named = dict(
        has_write=int(write), has_norm=int(read), has_inj=int(gates), y_es=2, y_l1=y_l1, out_es=2, out_l1=1, n_banks=BANKS,
        n_dn=N_DN, n_ij=N_IJ, n_up=N_UP, wq_tile=wtile, nc=p.nc, kpc=kpc, n_workers=NT, sem_q=SEM_Q, sem_p=SEM_P,
        magic=MAGIC, rows=rows, y_split=0, out_split=0, inv_c=_bits(1.0 / HIDDEN), eps=_bits(1e-6), **p.named,
    )
    reader_args = [address(shared.x), address(shared.gates), address(y), address(site.norm if read else None),
                   address(site.weights if read else None), address(site.gates if gates else None), 0, *p.table]
    writer_args = [address(shared.x), address(x), 0, *p.table]

    def config(modes=None):
        c = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True)
        if modes is not None:
            c.unpack_to_dest_mode = modes
        return c

    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (CB_X, CB_NW, CB_XO, CB_XND):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    dm = ttnn.DataMovementConfigDescriptor
    reader = dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
    writer = dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)

    def kernel(name, cores, common, cfg):
        return ttnn.KernelDescriptor(kernel_source=str(_KERNELS / name), core_ranges=cores, common_runtime_args=common,
                                     named_compile_time_args=list(named.items()), defines=[("UP_LAST", "4")], config=cfg)

    kernels = [
        kernel("hc_work_reader.cpp", p.workers, reader_args, reader),
        kernel("hc_work_compute.cpp", p.workers, p.table, config(modes)),
        kernel("hc_work_writer.cpp", p.workers, writer_args, writer),
    ]
    fp = 128 * tr  # bytes of an fp32 activation tile
    cbs = [
        _cb(p.everywhere, 1, CB_INV, f32, 128 if rows == 4 else 64),
        _cb(p.everywhere, p.nc * (kpc + 1), CB_M, bf, 64 * tr, tiny),
        _cb(p.everywhere, max(rows * 2 * kpc, 4), CB_PART, f32, 4096, t32),
        _cb(p.workers, HC, CB_X, f32, fp, tiny),
        _cb(p.workers, 1, CB_Y, bf, 64 * tr, tiny),
        _cb(p.workers, 1, CB_G, f32, 64),
        _cb(p.workers, 1, CB_STAGE, bf, 128 if rows == 1 else HC * 32 * 4),
        _cb(p.workers, HC, CB_XO, f32, fp, tiny),
        _cb(p.workers, 1, CB_TMP, f32, 64),
    ]
    if read:
        kernels += [
            kernel("hc_norm_compute.cpp", p.norm, [], config()),
            kernel("hc_norm_writer.cpp", p.norm, [address(shared.gates)], writer),
            kernel("hc_coll_compute.cpp", p.collectors, [], config()),
            kernel("hc_coll_writer.cpp", p.collectors, [], writer),
        ]
        cbs += [
            _cb(p.workers, 1, CB_ZERO, bf, 2048),
            _cb(p.workers, HC, CB_NW, f32, fp, tiny),
            _cb(p.workers, N_DN, CB_WD, ttnn.bfloat8_b, wtile, t32),
            _cb(p.workers, N_IJ, CB_WI, bf, 2048, t32),
            _cb(p.workers, N_UP, CB_WU, ttnn.bfloat8_b, wtile, t32),
            _cb(p.workers, 1, CB_ONES, bf, 2048, t32),
            *(_cb(p.workers, HC, i, f32, fp, tiny) for i in (CB_SQ, CB_SS, CB_XN, CB_XND)),
            _cb(p.workers, ND + 1, CB_PO, f32, fp, tiny),
            _cb(p.workers, 1, CB_O, bf, 64 * tr, tiny),
            _cb(p.collectors, kpc + 1, CB_MO, bf, 64 * tr, tiny),
            _cb(p.norm, 1, CB_INVO, f32, 128, row1),
            _cb(p.norm, 1, CB_IO, f32, 128, row1),
        ]
        if rows == 1:
            cbs.append(_cb(p.both, 1, CB_ROW1, bf, 64, row1))
        else:
            cbs += [_cb(p.norm, 1, CB_ROW1, bf, 64, row1), _cb(p.collectors, rows, CB_ROW1, bf, 64 * tr, tiny)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=p.everywhere, initial_value=0) for i in (SEM_Q, SEM_P)]
    io = [t for t in (y, shared.gates, *((site.norm, site.weights, site.gates) if read else ()), shared.x, x) if t is not None]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
