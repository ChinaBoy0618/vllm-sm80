#!/usr/bin/env python3
"""Phase 1 microbenchmark for DeepSeek-V4.1-Flash Host-RAM Sparse KV Offload.

Measures real SM80 PCIe performance of:
  1. Scattered 288-byte NVFP4 row H2D gather via compiled
     `torch.ops._C_cache_ops.hisparse_gather_compact` (eager & CUDA Graph).
  2. In 4-GPU mode: Naive 4x UVA vs Symmetric 1/4 UVA + P2P AllGather
     (bit-exact, no in-band Lamport sentinel).
  3. Block-aligned (18,432 B cr=2 / 36,864 B cr=1) and 2-row-aligned (576 B)
     D2H write-back (Rank-0-only vs Symmetric 1/4 D2H) into a single shared
     /dev/shm pinned mmap host pool.

Safe to run in single-GPU mode (`--world 1`) on an idle GPU (e.g. GPU 6 on
node2) with <= 256 MiB pinned Host RAM and zero disruption to production GPUs.
"""

from __future__ import annotations

import argparse
import mmap
import os
import tempfile
import time
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import vllm._custom_ops  # noqa: F401  registers _C_cache_ops
from vllm.utils.host_memory import pin_tensor, unpin_tensor

ROW_BYTES = 288  # NVFP4 compressed KV record size in DeepSeek-V4.1-Flash
CR2_BLOCK_ROWS = 64  # 18,432 B (512 B aligned)
CR1_BLOCK_ROWS = 128  # 36,864 B (512 B aligned)
PAIR_BYTES = 576  # 2 * 288 B = 9 * 64 B (exact cache-line aligned)


@dataclass(frozen=True)
class GatherCase:
    name: str
    num_reqs: int
    miss_per_req: int

    @property
    def total_rows(self) -> int:
        return self.num_reqs * self.miss_per_req

    @property
    def total_bytes(self) -> int:
        return self.total_rows * ROW_BYTES


GATHER_CASES = [
    GatherCase("c1_k0_10pct", 1, 51),
    GatherCase("c1_k5_15pct", 1, 150),
    GatherCase("c1_k5_cold", 1, 1024),
    GatherCase("c32_k0_10pct", 32, 51),
    GatherCase("c32_k5_15pct", 32, 150),
    GatherCase("c32_k5_30pct", 32, 300),
    GatherCase("c32_k5_cold", 32, 1024),
]


def _open_shared_host_tensor(
    shm_path: str, host_rows: int, is_creator: bool
) -> tuple[torch.Tensor, mmap.mmap, int]:
    total_bytes = host_rows * ROW_BYTES
    # Page-align size
    total_bytes_aligned = ((total_bytes + 4095) // 4096) * 4096
    flags = os.O_RDWR | (os.O_CREAT if is_creator else 0)
    fd = os.open(shm_path, flags, 0o600)
    if is_creator:
        os.ftruncate(fd, total_bytes_aligned)
    mm = mmap.mmap(fd, total_bytes_aligned, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    buf = memoryview(mm)
    raw_tensor = torch.frombuffer(buf, dtype=torch.uint8)
    tensor = raw_tensor[:total_bytes].view(host_rows, ROW_BYTES)
    if is_creator:
        # Deterministic binary pattern including 0x80000000 words to catch any
        # sentinel corruption if a transport isn't bit-exact.
        gen = torch.Generator().manual_seed(20261204)
        # Fill in 16 MiB chunks to keep peak RSS tiny
        chunk_rows = 65536
        for start in range(0, host_rows, chunk_rows):
            end = min(start + chunk_rows, host_rows)
            tensor[start:end].random_(0, 256, generator=gen)
        # Inject explicit 0x80000000 sentinel words in row 0..1023
        tensor[: min(1024, host_rows), 0:4] = torch.tensor(
            [0x00, 0x00, 0x00, 0x80], dtype=torch.uint8
        )
    else:
        # Touch page table entries in this process before cudaHostRegister
        _ = raw_tensor[::4096].sum()
    return raw_tensor, tensor, mm, fd


def _time_cuda_op(fn, warmup: int = 20, iters: int = 100) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    p50 = times_us[iters // 2]
    p99 = times_us[int(iters * 0.99)]
    return p50, p99


def _run_gather_bench(
    host_cache: torch.Tensor,
    rank: int,
    world: int,
    device: torch.device,
    iters: int,
) -> None:
    host_rows = host_cache.shape[0]
    # Allocate GPU hot cache large enough for largest case (32 * 1024 = 32768 rows)
    hot_block_size = 64
    hot_blocks = 512  # 32,768 rows = 9.0 MiB
    hot_cache = torch.empty(
        (hot_blocks, hot_block_size, ROW_BYTES), dtype=torch.uint8, device=device
    )

    if rank == 0:
        print("\n=== 1. Scattered 288 B NVFP4 H2D Gather (hisparse_gather_compact) ===")
        if world == 1:
            print(
                f"{'Case':<14} {'Rows':>6} {'KiB':>8} | "
                f"{'Full UVA p50':>12} {'(GB/s)':>7} {'CG p50':>10} | "
                f"{'1/4 UVA p50':>12} {'Est 8x/step':>12}"
            )
            print("-" * 96)
        else:
            print(
                f"{'Case':<14} {'Rows':>6} {'KiB':>8} | "
                f"{'4x UVA p50':>11} {'(GB/s)':>7} | "
                f"{'1/4+AG p50':>11} {'Speedup':>8} {'CG p50':>10} | {'8x/step':>9}"
            )
            print("-" * 102)

    gen = torch.Generator(device="cpu").manual_seed(42)
    for case in GATHER_CASES:
        # Random scattered indices across the whole host pool (simulating sparse top-k)
        # Ensure all ranks get the exact same scattered indices!
        miss_global_cpu = torch.randint(
            0, host_rows, (case.num_reqs, case.miss_per_req), dtype=torch.int32, generator=gen
        )
        miss_hot_cpu = (
            torch.arange(case.total_rows, dtype=torch.int32)
            .view(case.num_reqs, case.miss_per_req)
        )
        miss_counts_cpu = torch.full(
            (case.num_reqs,), case.miss_per_req, dtype=torch.int32
        )

        miss_global = miss_global_cpu.to(device)
        miss_hot = miss_hot_cpu.to(device)
        miss_counts = miss_counts_cpu.to(device)

        hot_cache.zero_()

        def _full_uva():
            torch.ops._C_cache_ops.hisparse_gather_compact(
                host_cache, hot_cache, miss_global, miss_hot, miss_counts
            )

        # Bit-exact verification
        _full_uva()
        torch.cuda.synchronize()
        got = hot_cache.view(-1, ROW_BYTES)[: case.total_rows].cpu()
        ref = host_cache[miss_global_cpu.view(-1).long()]
        assert torch.equal(got, ref), f"Bit-exact mismatch on full UVA {case.name}!"

        if world > 1:
            dist.barrier()
        full_p50, _ = _time_cuda_op(_full_uva, warmup=15, iters=iters)
        full_bw = (case.total_bytes / 1e9) / (full_p50 / 1e6)

        # CUDA Graph capture of full UVA (world == 1)
        if world == 1:
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                _full_uva()
            cg_p50, _ = _time_cuda_op(g.replay, warmup=15, iters=iters)

            # 1/4-shard UVA (what one rank pulls in symmetric 1/4 H2D)
            shard_rows = (case.total_rows + 3) // 4
            shard_global = miss_global.view(-1)[:shard_rows].view(1, shard_rows).contiguous()
            shard_hot = torch.arange(shard_rows, dtype=torch.int32, device=device).view(1, shard_rows)
            shard_counts = torch.tensor([shard_rows], dtype=torch.int32, device=device)
            shard_buf = torch.empty((1, shard_rows, ROW_BYTES), dtype=torch.uint8, device=device)

            def _quarter_uva():
                torch.ops._C_cache_ops.hisparse_gather_compact(
                    host_cache, shard_buf, shard_global, shard_hot, shard_counts
                )

            q_p50, _ = _time_cuda_op(_quarter_uva, warmup=15, iters=iters)
            # Estimated 8 indexer calls/step (direct UVA)
            step8_ms = 8.0 * cg_p50 / 1000.0
            print(
                f"{case.name:<14} {case.total_rows:>6} {case.total_bytes / 1024:>8.1f} | "
                f"{full_p50:>9.1f}us {full_bw:>7.2f} {cg_p50:>8.1f}us | "
                f"{q_p50:>9.1f}us {step8_ms:>9.2f} ms"
            )
        else:
            # 4-GPU Symmetric 1/4 UVA + P2P AllGather (bit-exact)
            shard_rows = (case.total_rows + world - 1) // world
            padded_rows = shard_rows * world
            flat_global = torch.zeros(padded_rows, dtype=torch.int32, device=device)
            flat_global[: case.total_rows] = miss_global.view(-1)

            my_global = flat_global[rank * shard_rows : (rank + 1) * shard_rows].view(1, shard_rows).contiguous()
            my_hot = torch.arange(shard_rows, dtype=torch.int32, device=device).view(1, shard_rows)
            my_counts = torch.tensor([shard_rows], dtype=torch.int32, device=device)

            shard_buf = torch.empty((1, shard_rows, ROW_BYTES), dtype=torch.uint8, device=device)
            ag_out = torch.empty((world, shard_rows, ROW_BYTES), dtype=torch.uint8, device=device)

            def _sym_gather_ag():
                torch.ops._C_cache_ops.hisparse_gather_compact(
                    host_cache, shard_buf, my_global, my_hot, my_counts
                )
                dist.all_gather_into_tensor(ag_out, shard_buf.view(shard_rows, ROW_BYTES))

            _sym_gather_ag()
            torch.cuda.synchronize()
            got_sym = ag_out.view(-1, ROW_BYTES)[: case.total_rows].cpu()
            assert torch.equal(got_sym, ref), f"Bit-exact mismatch on 1/4+AG {case.name} rank={rank}!"

            dist.barrier()
            sym_p50, _ = _time_cuda_op(_sym_gather_ag, warmup=15, iters=iters)

            # CUDA Graph capture of 1/4 UVA + NCCL P2P AllGather
            dist.barrier()
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                _sym_gather_ag()
            dist.barrier()
            cg_p50, _ = _time_cuda_op(g.replay, warmup=15, iters=iters)

            if rank == 0:
                speedup = full_p50 / sym_p50 if sym_p50 > 0 else 0.0
                step8_ms = 8.0 * cg_p50 / 1000.0
                print(
                    f"{case.name:<14} {case.total_rows:>6} {case.total_bytes / 1024:>8.1f} | "
                    f"{full_p50:>9.1f}us {full_bw:>7.2f} | "
                    f"{sym_p50:>9.1f}us {speedup:>7.2f}x {cg_p50:>8.1f}us | {step8_ms:>6.2f} ms"
                )


def _run_d2h_bench(
    host_cache: torch.Tensor,
    rank: int,
    world: int,
    device: torch.device,
    iters: int,
) -> None:
    if rank == 0:
        print("\n=== 2. Aligned D2H Write-Back (Block 512B-aligned & 2-row 576B-aligned) ===")
        if world == 1:
            print(f"{'Case':<26} {'Total KiB':>10} | {'D2H p50':>10} {'p99':>10} {'BW (GB/s)':>10}")
            print("-" * 74)
        else:
            print(
                f"{'Case':<26} {'Total KiB':>10} | "
                f"{'Rank0 p50':>10} {'1/4 D2H p50':>12} {'Speedup':>8} {'BitExact':>9}"
            )
            print("-" * 82)

    # Test cases: (name, num_chunks, chunk_bytes)
    d2h_cases = [
        ("decode_c32_k5_pair_576B", 240, PAIR_BYTES),       # ~138 KB (c=32, K=5, 4 layers)
        ("seal_cr2_16blks_18KB", 16, CR2_BLOCK_ROWS * ROW_BYTES),  # 288 KB
        ("seal_cr1_16blks_36KB", 16, CR1_BLOCK_ROWS * ROW_BYTES),  # 576 KB
        ("prefill_M3072_60blks_36KB", 60, CR1_BLOCK_ROWS * ROW_BYTES),  # 2.16 MB
    ]

    for name, num_chunks, chunk_bytes in d2h_cases:
        total_bytes = num_chunks * chunk_bytes
        src_gpu = torch.randint(
            0, 256, (num_chunks, chunk_bytes), dtype=torch.uint8, device=device
        )
        # Ensure all ranks have identical source data
        if world > 1:
            dist.broadcast(src_gpu, src=0)
        # Use a dedicated destination slice at the top of host_cache (disjoint from H2D check)
        dst_flat = host_cache.view(-1)[:total_bytes].view(num_chunks, chunk_bytes)

        # Build swap_blocks_batch mapping: src_gpu[i] -> dst_flat[i]
        all_map = torch.stack(
            [
                torch.arange(num_chunks, dtype=torch.int64),
                torch.arange(num_chunks, dtype=torch.int64),
            ],
            dim=1,
        )
        my_ids = torch.arange(rank, num_chunks, world, dtype=torch.int64)
        my_map = torch.stack([my_ids, my_ids], dim=1)

        def _d2h_all():
            torch.ops._C_cache_ops.swap_blocks(src_gpu, dst_flat, chunk_bytes, all_map)

        def _d2h_shard():
            if my_map.numel() > 0:
                torch.ops._C_cache_ops.swap_blocks(src_gpu, dst_flat, chunk_bytes, my_map)

        if world == 1:
            dst_flat.zero_()
            _d2h_all()
            torch.cuda.synchronize()
            assert torch.equal(dst_flat, src_gpu.cpu()), f"D2H mismatch on {name}"
            p50, p99 = _time_cuda_op(_d2h_all, warmup=10, iters=iters)
            bw = (total_bytes / 1e9) / (p50 / 1e6)
            print(f"{name:<26} {total_bytes / 1024:>10.1f} | {p50:>8.1f}us {p99:>8.1f}us {bw:>10.2f}")
        else:
            # 1) Rank-0 only
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(10):
                if rank == 0:
                    _d2h_all()
                torch.cuda.synchronize()
                dist.barrier()
            r0_times = []
            for _ in range(iters):
                dist.barrier()
                s = time.perf_counter()
                if rank == 0:
                    _d2h_all()
                torch.cuda.synchronize()
                dist.barrier()
                r0_times.append((time.perf_counter() - s) * 1e6)
            r0_p50 = sorted(r0_times)[iters // 2]

            # 2) Symmetric 1/4 D2H (block_id % 4 == rank or pair_id % 4 == rank)
            if rank == 0:
                dst_flat.zero_()
            dist.barrier()
            _d2h_shard()
            torch.cuda.synchronize()
            dist.barrier()
            bit_exact = torch.equal(dst_flat, src_gpu.cpu()) if rank == 0 else True
            assert bit_exact, f"1/4 D2H bit-exact mismatch on {name}!"

            q_times = []
            for _ in range(iters):
                dist.barrier()
                s = time.perf_counter()
                _d2h_shard()
                torch.cuda.synchronize()
                dist.barrier()
                q_times.append((time.perf_counter() - s) * 1e6)
            q_p50 = sorted(q_times)[iters // 2]

            if rank == 0:
                speedup = r0_p50 / q_p50 if q_p50 > 0 else 0.0
                print(
                    f"{name:<26} {total_bytes / 1024:>10.1f} | "
                    f"{r0_p50:>8.1f}us {q_p50:>10.1f}us {speedup:>7.2f}x {'PASS':>9}"
                )


def _worker(
    rank: int,
    world: int,
    shm_path: str,
    host_rows: int,
    iters: int,
    master_port: int,
) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    if world > 1:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        dist.init_process_group("nccl", rank=rank, world_size=world)

    if rank == 0:
        raw_host, host_cache, mm, fd = _open_shared_host_tensor(shm_path, host_rows, is_creator=True)
    if world > 1:
        dist.barrier()
    if rank != 0:
        raw_host, host_cache, mm, fd = _open_shared_host_tensor(shm_path, host_rows, is_creator=False)

    # Pin sequentially across ranks to avoid concurrent driver lock contention
    for r in range(world):
        if rank == r:
            pin_tensor(raw_host)
        if world > 1:
            dist.barrier()
    try:
        if rank == 0:
            print(
                f"Device: {torch.cuda.get_device_name(device)} | world={world} | "
                f"host_pool={host_rows * ROW_BYTES / (1024 * 1024):.1f} MiB "
                f"({host_rows:,} rows x {ROW_BYTES} B, 1x shared /dev/shm pinned)"
            )
        _run_gather_bench(host_cache, rank, world, device, iters)
        _run_d2h_bench(host_cache, rank, world, device, iters)
    finally:
        unpin_tensor(raw_host)
        del host_cache, raw_host
        mm.close()
        os.close(fd)
        if world > 1:
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", type=int, default=1, choices=[1, 4])
    parser.add_argument(
        "--host-mib",
        type=int,
        default=256,
        help="Shared pinned Host RAM pool size in MiB (default: 256 MiB)",
    )
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--port", type=int, default=29671)
    args = parser.parse_args()

    host_rows = (args.host_mib * 1024 * 1024) // ROW_BYTES
    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
    shm_path = os.path.join(shm_dir, f"dsv41_host_kv_bench_{os.getpid()}.bin")
    try:
        if args.world == 1:
            _worker(0, 1, shm_path, host_rows, args.iters, args.port)
        else:
            mp.spawn(
                _worker,
                args=(args.world, shm_path, host_rows, args.iters, args.port),
                nprocs=args.world,
                join=True,
            )
    finally:
        if os.path.exists(shm_path):
            os.unlink(shm_path)


if __name__ == "__main__":
    main()
