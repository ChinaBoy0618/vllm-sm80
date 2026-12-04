# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mode B Scheduler/Worker KV Connector for DeepSeek-V4.1-Flash Host KV Offload.

When `VLLM_DSV41_HOST_KV_OFFLOAD=1` and `VLLM_DSV41_HOST_KV_MODE=b`:
  - GPU HMA pool holds active GPU-indexed tokens (Indexer K, 170 B/tok @ bs=512).
  - Shared 1x `/dev/shm` Host pool holds 20M-30M+ tokens of BOTH:
      * 4 compressed KV source layers (720 B/tok, 80.9%)
      * 4 Indexer K backup layers    (170 B/tok, 19.1%)
  - When an idle session's GPU Indexer K blocks are evicted by vLLM's GPU LRU,
    their block hashes remain live in this connector's Host prefix table.
  - When the session resumes:
      1. `get_num_new_matched_tokens` matches the Host-resident prefix blocks
         (leaving >= 1024 tail tokens for 43-layer SWA window reconstruction).
      2. Worker restores ONLY the 19% Indexer K (170 B/tok) from Host RAM to
         GPU via `hisparse_gather_compact` + symmetric 1/4 H2D + NCCL AllGather
         (128K req = 22.3 MB -> ~1.4 ms).
      3. The 81% compressed KV stays in Host RAM untouched; static-address
         `host_cmp_block_table_override` points directly at the existing
         `host_block_id`s.
  - Zero-overhead steady-state decode:
      * Delta-only `host_bt_updates` (empty on 99% of decode steps).
      * Zero GPU kernel launches or H2D copies in `prepare_step` when active
        request tuple & pages are unchanged (99% of decode steps).
      * Completed-block-only async 1/4 D2H Indexer K backup on `mgr.dma_stream`
        (zero stall on compute stream).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger

from .host_kv_offload import (
    get_host_kv_offload_manager,
    host_kv_offload_enabled,
    host_kv_offload_mode,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

# DeepSeek-V4.1 sliding-window attention spans 1024 tokens across 43 SWA layers.
# Mode B stores only the 4 compressed KV + 4 Indexer K layers in Host RAM, so
# a Host-only prefix hit must leave at least 1024 tail tokens to rebuild SWA.
_DSV41_SWA_REBUILD_TAIL_TOKENS = 1024


@dataclass
class _IdxKTransfer:
    """Single block transfer between GPU Indexer K pool and Host Indexer K pool."""

    gpu_block_id: int
    host_block_id: int


@dataclass
class DSV41HostKVConnectorMetadata(KVConnectorMetadata):
    # Host -> GPU Indexer K restores needed BEFORE this forward pass
    idx_restores: list[_IdxKTransfer] = field(default_factory=list)
    # GPU -> Host Indexer K backups of newly completed blocks AFTER this forward
    idx_backups: list[_IdxKTransfer] = field(default_factory=list)
    # Delta-only per-request host compressed block table updates:
    # req_id -> list of (page_idx, host_block_id). Empty on ~99% of decode steps.
    host_bt_updates: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    # Requests reset (e.g. preempted & rescheduled) whose worker table must clear
    reset_req_ids: list[str] = field(default_factory=list)
    # Requests finished (free worker CPU table, keep published blocks in Host LRU)
    finished_req_ids: list[str] = field(default_factory=list)


class _HostPrefixPool:
    """Scheduler-side LRU block pool for 20M-30M+ Host-resident prefixes."""

    def __init__(self, num_host_blocks: int) -> None:
        self.num_host_blocks = max(2, num_host_blocks)
        # Block 0 is reserved as null block; allocate from [1 .. num_host_blocks-1]
        self._free: list[int] = list(range(self.num_host_blocks - 1, 0, -1))
        # OrderedDict preserves LRU order (oldest at front, touched moves to end)
        self._hash_to_block: OrderedDict[Any, int] = OrderedDict()
        self._block_to_hash: dict[int, Any] = {}
        self._ref_count: dict[int, int] = {}

    def lookup(self, block_hash: Any) -> int | None:
        bid = self._hash_to_block.get(block_hash)
        if bid is not None:
            self._hash_to_block.move_to_end(block_hash)
        return bid

    def pin(self, host_block_id: int) -> None:
        self._ref_count[host_block_id] = self._ref_count.get(host_block_id, 0) + 1

    def unpin(self, host_block_id: int) -> None:
        cnt = self._ref_count.get(host_block_id, 0)
        if cnt <= 1:
            self._ref_count.pop(host_block_id, None)
            # Reclaim unpublished partial tail blocks immediately (zero leak).
            if host_block_id not in self._block_to_hash and host_block_id > 0:
                self._free.append(host_block_id)
        else:
            self._ref_count[host_block_id] = cnt - 1

    def alloc_block(self) -> int:
        if self._free:
            return self._free.pop()
        # Evict oldest unpinned block from Host LRU
        for h, bid in list(self._hash_to_block.items()):
            if self._ref_count.get(bid, 0) == 0:
                del self._hash_to_block[h]
                self._block_to_hash.pop(bid, None)
                return bid
        raise RuntimeError(
            "DSV41 Mode B Host KV pool exhausted (all host blocks pinned by active requests)."
        )

    def publish(self, host_block_id: int, block_hash: Any) -> bool:
        """Publish `host_block_id` under `block_hash`. Returns True if newly
        published (not already backed up under this hash)."""
        if block_hash in self._hash_to_block:
            self._hash_to_block.move_to_end(block_hash)
            return False
        old_hash = self._block_to_hash.get(host_block_id)
        if old_hash is not None and old_hash != block_hash:
            self._hash_to_block.pop(old_hash, None)
        self._hash_to_block[block_hash] = host_block_id
        self._block_to_hash[host_block_id] = block_hash
        return True


class DSV41HostKVConnector(KVConnectorBase_V1, SupportsHMA):
    """HMA-compatible Mode B connector for DeepSeek-V4.1-Flash Host KV Offload."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: Any = None,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._enabled = host_kv_offload_enabled() and host_kv_offload_mode() == "b"
        self._indexer_group_idx = 0
        self._block_size = vllm_config.cache_config.block_size
        if kv_cache_config is not None:
            for g_idx, grp in enumerate(
                getattr(kv_cache_config, "kv_cache_groups", ()) or ()
            ):
                if any(".indexer.k_cache" in n for n in grp.layer_names):
                    self._indexer_group_idx = g_idx
                    self._block_size = int(
                        getattr(grp.kv_cache_spec, "block_size", self._block_size)
                    )
                    break
        self._swa_tail_tokens = max(_DSV41_SWA_REBUILD_TAIL_TOKENS, self._block_size)
        self._max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self._max_pages = (
            vllm_config.model_config.max_model_len + self._block_size - 1
        ) // self._block_size + 2

        # Scheduler state
        self._host_pool: _HostPrefixPool | None = None
        self._req_ref: dict[str, Request] = {}
        self._req_gpu_blocks: dict[str, list[int]] = {}
        self._req_host_blocks: dict[str, list[int]] = {}
        self._req_sent_pages: dict[str, int] = {}
        self._req_backed_up_pages: dict[str, int] = {}
        self._req_local_hit_blks: dict[str, int] = {}
        self._req_ext_range: dict[str, tuple[int, int]] = {}
        self._req_pending_restores: dict[str, list[_IdxKTransfer]] = {}
        self._reset_reqs: list[str] = []
        self._finished_reqs: list[str] = []
        self._host_hits_blocks = 0

        # Worker state (accessed by DSV41HostKVOffloadManager._sync_mode_b_host_bt)
        self._indexer_gpu_caches: dict[int, torch.Tensor] = {}
        self._worker_req_host_bt_cpu: dict[str, list[int]] = {}
        self.host_bt_dirty: bool = False
        self.dirty_req_ids: set[str] = set()
        self._backup_events: list[torch.cuda.Event] = []
        self._has_inflight_dma_backup: bool = False

        if role == KVConnectorRole.SCHEDULER and self._enabled:
            import os

            host_gb = float(os.environ.get("VLLM_DSV41_HOST_KV_GB", "24.0"))
            # 3*cr2 + 1*cr1 = 2.5*block_size states -> 288B cmp + 68B idx = 356B/state
            # => 890 B/tok (720 B/tok cmp + 170 B/tok idx)
            bytes_per_block = int((self._block_size * 5 // 2) * (288 + 68))
            host_blocks = max(1024, int((host_gb * (1024**3)) // bytes_per_block))
            self._host_pool = _HostPrefixPool(host_blocks)
            logger.info(
                "Initialized DSV41HostKVConnector (Mode B): %d host blocks "
                "(block_size=%d, group=%d, swa_tail=%d, %.2fM tokens, %.1f GiB shared Host RAM)",
                host_blocks,
                self._block_size,
                self._indexer_group_idx,
                self._swa_tail_tokens,
                host_blocks * self._block_size / 1e6,
                host_gb,
            )

    # ------------------------------------------------------------------
    # Scheduler-side API
    # ------------------------------------------------------------------

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        if not self._enabled or self._host_pool is None:
            return 0, False
        start_blk = num_computed_tokens // self._block_size
        # Record local GPU prefix hit blocks BEFORE any early return, because
        # `request.num_computed_tokens` is still 0 when `update_state_after_alloc`
        # is called and we MUST map local-GPU-hit blocks to their existing Host
        # compressed KV blocks instead of allocating empty new Host blocks.
        self._req_local_hit_blks[request.request_id] = start_blk

        hashes = getattr(request, "block_hashes", None)
        if not hashes:
            return 0, False

        matched_blocks = 0
        for blk_idx in range(start_blk, len(hashes)):
            if self._host_pool.lookup(hashes[blk_idx]) is None:
                break
            matched_blocks += 1

        if matched_blocks == 0:
            return 0, False

        # Leave >= 1024 tail tokens so vLLM prefills and reconstructs all 43
        # SWA layers' 1024-token sliding window cleanly after Host-only restore.
        max_total_cached = max(0, request.num_prompt_tokens - self._swa_tail_tokens)
        max_new_tokens = max(0, max_total_cached - num_computed_tokens)
        new_matched_blks = min(matched_blocks, max_new_tokens // self._block_size)
        if new_matched_blks <= 0:
            return 0, False

        self._req_ext_range[request.request_id] = (
            start_blk,
            start_blk + new_matched_blks,
        )
        return new_matched_blks * self._block_size, False

    def _release_request_scheduler_state(self, req_id: str) -> None:
        if self._host_pool is not None:
            old_hblks = self._req_host_blocks.pop(req_id, [])
            for hbid in old_hblks:
                self._host_pool.unpin(hbid)
        self._req_ref.pop(req_id, None)
        self._req_gpu_blocks.pop(req_id, None)
        self._req_sent_pages.pop(req_id, None)
        self._req_backed_up_pages.pop(req_id, None)
        self._req_local_hit_blks.pop(req_id, None)
        self._req_ext_range.pop(req_id, None)
        self._req_pending_restores.pop(req_id, None)

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        if not self._enabled or self._host_pool is None:
            return
        req_id = request.request_id
        # Preserve local_hit_blks & ext_range recorded in get_num_new_matched_tokens
        local_hit_blks = self._req_local_hit_blks.pop(req_id, 0)
        ext_lo, ext_hi = self._req_ext_range.pop(req_id, (0, 0))

        # Handle preemption + reschedule cleanly
        if req_id in self._req_host_blocks:
            self._release_request_scheduler_state(req_id)
            self._reset_reqs.append(req_id)

        gpu_block_ids = list(blocks.get_block_ids()[self._indexer_group_idx])
        hashes = getattr(request, "block_hashes", None) or []

        num_ext_blks = num_external_tokens // self._block_size
        if num_ext_blks <= 0:
            ext_lo = ext_hi = 0
        else:
            ext_hi = min(ext_hi, ext_lo + num_ext_blks)

        # Total blocks already computed (local GPU hit + external Host hit)
        local_hit_blks = max(
            local_hit_blks,
            max(0, (request.num_computed_tokens - num_external_tokens) // self._block_size),
        )
        total_hit_blks = local_hit_blks + num_ext_blks

        host_blocks: list[int] = []
        restores: list[_IdxKTransfer] = []
        backed_up = 0
        for page_idx, gbid in enumerate(gpu_block_ids):
            hbid = None
            if page_idx < len(hashes) and page_idx < total_hit_blks:
                hbid = self._host_pool.lookup(hashes[page_idx])
            if hbid is not None:
                self._host_pool.pin(hbid)
                host_blocks.append(hbid)
                if page_idx == backed_up:
                    backed_up = page_idx + 1
                if ext_lo <= page_idx < ext_hi:
                    # Host-only hit: restore ONLY 19% Indexer K to GPU!
                    restores.append(_IdxKTransfer(gpu_block_id=gbid, host_block_id=hbid))
                    self._host_hits_blocks += 1
            else:
                hbid = self._host_pool.alloc_block()
                self._host_pool.pin(hbid)
                host_blocks.append(hbid)

        self._req_ref[req_id] = request
        self._req_gpu_blocks[req_id] = gpu_block_ids
        self._req_host_blocks[req_id] = host_blocks
        self._req_sent_pages[req_id] = 0
        self._req_backed_up_pages[req_id] = backed_up
        if restores:
            self._req_pending_restores[req_id] = restores

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        meta = DSV41HostKVConnectorMetadata()
        if not self._enabled or self._host_pool is None:
            return meta

        if self._reset_reqs:
            meta.reset_req_ids = list(self._reset_reqs)
            self._reset_reqs.clear()

        num_sched_map = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
        active_step_computed: list[tuple[str, int]] = []

        # 1) Newly scheduled requests (already processed by update_state_after_alloc)
        for req in getattr(scheduler_output, "scheduled_new_reqs", ()):
            rid = req.req_id
            active_step_computed.append((rid, int(req.num_computed_tokens)))

        # 2) Cached / running requests (chunked prefill + decode dynamic block alloc)
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            req_ids = getattr(cached, "req_ids", ()) or ()
            new_blk_lists = getattr(cached, "new_block_ids", ()) or ()
            computed_list = getattr(cached, "num_computed_tokens", ()) or ()
            for idx, rid in enumerate(req_ids):
                new_group_blks = new_blk_lists[idx] if idx < len(new_blk_lists) else None
                if new_group_blks is not None and self._indexer_group_idx < len(new_group_blks):
                    added_gpu = new_group_blks[self._indexer_group_idx]
                    if added_gpu:
                        gblks = self._req_gpu_blocks.setdefault(rid, [])
                        hblks = self._req_host_blocks.setdefault(rid, [])
                        for gbid in added_gpu:
                            gblks.append(gbid)
                            hbid = self._host_pool.alloc_block()
                            self._host_pool.pin(hbid)
                            hblks.append(hbid)
                comp_before = int(computed_list[idx]) if idx < len(computed_list) else 0
                active_step_computed.append((rid, comp_before))

        # 3) Emit delta-only host_bt updates, pending restores, and newly-completed backups
        for rid, comp_before in active_step_computed:
            restores = self._req_pending_restores.pop(rid, None)
            if restores:
                meta.idx_restores.extend(restores)

            hblks = self._req_host_blocks.get(rid)
            gblks = self._req_gpu_blocks.get(rid)
            if not hblks or not gblks:
                continue

            # Delta-only host block table update (EMPTY on ~99% of decode steps)
            sent = self._req_sent_pages.get(rid, 0)
            if len(hblks) > sent:
                meta.host_bt_updates[rid] = [
                    (p, hblks[p]) for p in range(sent, len(hblks))
                ]
                self._req_sent_pages[rid] = len(hblks)

            # Back up Indexer K ONLY for newly completed full 512-tok blocks
            sched_toks = int(num_sched_map.get(rid, 0))
            after_tokens = comp_before + sched_toks
            completed_pages = min(after_tokens // self._block_size, len(hblks), len(gblks))
            backed = self._req_backed_up_pages.get(rid, 0)
            if completed_pages > backed:
                req_obj = self._req_ref.get(rid)
                hashes = getattr(req_obj, "block_hashes", None) if req_obj is not None else None
                for p in range(backed, completed_pages):
                    hbid = hblks[p]
                    gbid = gblks[p]
                    should_backup = True
                    if hashes is not None and p < len(hashes):
                        should_backup = self._host_pool.publish(hbid, hashes[p])
                    if should_backup and gbid > 0 and hbid > 0:
                        meta.idx_backups.append(
                            _IdxKTransfer(gpu_block_id=gbid, host_block_id=hbid)
                        )
                self._req_backed_up_pages[rid] = completed_pages

        if self._finished_reqs:
            meta.finished_req_ids = list(self._finished_reqs)
            self._finished_reqs.clear()
        return meta

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        idx_blks = (
            block_ids[self._indexer_group_idx]
            if self._indexer_group_idx < len(block_ids)
            else []
        )
        return self.request_finished(request, idx_blks)

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self._enabled and self._host_pool is not None:
            req_id = request.request_id
            self._release_request_scheduler_state(req_id)
            self._finished_reqs.append(req_id)
        return False, None

    # ------------------------------------------------------------------
    # Worker-side API
    # ------------------------------------------------------------------

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if not self._enabled:
            return
        from vllm.model_executor.models.utils import extract_layer_index

        for name, tensor in kv_caches.items():
            if name.endswith(".indexer.k_cache"):
                lid = extract_layer_index(name)
                self._indexer_gpu_caches[lid] = tensor
        mgr = get_host_kv_offload_manager()
        if mgr is not None:
            mgr._mode_b_connector = self

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        """Runs in `pre_forward()` BEFORE every forward step (even when
        `has_sync_kv_loads == False`). Applies delta host_bt_updates to the
        worker's CPU mirror so `DSV41HostKVOffloadManager.prepare_step()` stays
        100% in sync with zero work on steady decode steps."""
        super().bind_connector_metadata(connector_metadata)
        if not self._enabled or not isinstance(
            connector_metadata, DSV41HostKVConnectorMetadata
        ):
            return
        mgr = get_host_kv_offload_manager()
        if mgr is not None and mgr._mode_b_connector is None:
            mgr._mode_b_connector = self

        if connector_metadata.reset_req_ids:
            for rid in connector_metadata.reset_req_ids:
                self._worker_req_host_bt_cpu.pop(rid, None)
                self.dirty_req_ids.add(rid)
            self.host_bt_dirty = True

        if connector_metadata.finished_req_ids:
            for rid in connector_metadata.finished_req_ids:
                self._worker_req_host_bt_cpu.pop(rid, None)
                self.dirty_req_ids.discard(rid)

        if connector_metadata.host_bt_updates:
            for rid, updates in connector_metadata.host_bt_updates.items():
                pages = self._worker_req_host_bt_cpu.get(rid)
                if pages is None:
                    pages = []
                    self._worker_req_host_bt_cpu[rid] = pages
                for p_idx, hbid in updates:
                    if p_idx >= len(pages):
                        pages.extend([0] * (p_idx + 1 - len(pages)))
                    pages[p_idx] = hbid
                self.dirty_req_ids.add(rid)
            self.host_bt_dirty = True

        # Sync GPU `host_cmp_block_table_override` in exact worker batch order
        # (`[decodes..., prefills...]`) RIGHT BEFORE CUDA Graph / eager forward.
        # On 99% of steady decode steps (same req tuple & not dirty): 0 GPU work!
        if mgr is not None and mgr.host_cmp_block_table_override is not None:
            mgr._sync_mode_b_host_bt(mgr._last_batch_req_ids)

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        if not self._enabled:
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, DSV41HostKVConnectorMetadata):
            return
        if not meta.idx_restores:
            return
        mgr = get_host_kv_offload_manager()
        if mgr is None or not mgr.host_pool.idx_caches:
            return

        # Ensure all prior async 1/4 D2H Indexer K backups on every rank have
        # landed in Host RAM before restoring any Host-only blocks.
        if self._has_inflight_dma_backup:
            mgr.dma_stream.synchronize()
            self._has_inflight_dma_backup = False
        if mgr.tp_size > 1 and mgr.tp_group is not None:
            dist.barrier(group=mgr.tp_cpu_group or mgr.tp_group)

        # Restore ONLY 19% Indexer K (170 B/tok) for resumed Host-only prefixes
        pairs = [(t.host_block_id, t.gpu_block_id) for t in meta.idx_restores]
        self._transfer_indexer_blocks(mgr, pairs, h2d=True)

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        return

    def wait_for_save(self) -> None:
        if not self._enabled:
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, DSV41HostKVConnectorMetadata):
            return
        if not meta.idx_backups:
            return
        mgr = get_host_kv_offload_manager()
        if mgr is None or not mgr.host_pool.idx_caches:
            return

        # Mirror newly completed GPU Indexer K blocks to Host pool via
        # asynchronous 1/4 D2H on `mgr.dma_stream` (zero stall on compute stream).
        pairs = [
            (t.gpu_block_id, t.host_block_id)
            for t in meta.idx_backups
            if (t.host_block_id % mgr.tp_size) == mgr.tp_rank
        ]
        if pairs:
            compute_stream = torch.cuda.current_stream(mgr.device)
            ev = torch.cuda.Event()
            ev.record(compute_stream)
            with torch.cuda.stream(mgr.dma_stream):
                mgr.dma_stream.wait_event(ev)
                self._transfer_indexer_blocks(mgr, pairs, h2d=False)
            self._has_inflight_dma_backup = True

    def _transfer_indexer_blocks(
        self,
        mgr: Any,
        pairs: list[tuple[int, int]],
        *,
        h2d: bool,
    ) -> None:
        """Transfer whole Indexer K blocks (17,408 B cr=2 / 34,816 B cr=1 @ bs=512)
        between GPU Indexer K cache and shared Host Indexer K pool."""
        if not pairs:
            return
        for lid, host_idx_cache in mgr.host_pool.idx_caches.items():
            gpu_cache = self._indexer_gpu_caches.get(lid)
            if gpu_cache is None:
                continue
            sp = mgr.layers[lid].spec
            blk_bytes = sp.idx_block_bytes
            # gpu_cache is a BLHNC strided view ([num_blocks, 1, states, 68],
            # stride(0) = 87,040 B across all 4 interleaved Indexer K layers).
            # Build a non-contiguous [num_blocks, blk_bytes] byte view preserving
            # stride(0) so swap_blocks and index_copy_ operate safely in-place.
            gpu_flat = gpu_cache.as_strided(
                (gpu_cache.shape[0], blk_bytes), (gpu_cache.stride(0), 1)
            )
            host_flat = host_idx_cache  # [host_num_blocks, blk_bytes]

            if h2d:
                # Use compiled hisparse_gather_compact (GPU UVA __ldcg at ~16-20 GB/s)
                # + symmetric 1/4 H2D + NCCL AllGather (~1.4 ms for 128K!).
                n = len(pairs)
                if mgr.tp_size > 1 and mgr.tp_group is not None and n >= 4:
                    shard = (n + mgr.tp_size - 1) // mgr.tp_size
                    padded = shard * mgr.tp_size
                    lo = mgr.tp_rank * shard
                    hi = min(n, lo + shard)
                    shard_gpu = torch.empty(
                        (1, shard, blk_bytes), dtype=torch.uint8, device=mgr.device
                    )
                    if hi > lo:
                        cnt = hi - lo
                        h_ids = torch.tensor(
                            [pairs[i][0] for i in range(lo, hi)],
                            dtype=torch.int32,
                            device=mgr.device,
                        ).view(1, cnt)
                        d_ids = torch.arange(
                            cnt, dtype=torch.int32, device=mgr.device
                        ).view(1, cnt)
                        c_t = torch.tensor([cnt], dtype=torch.int32, device=mgr.device)
                        torch.ops._C_cache_ops.hisparse_gather_compact(
                            host_flat, shard_gpu, h_ids, d_ids, c_t
                        )
                    gathered = torch.empty(
                        (padded, blk_bytes), dtype=torch.uint8, device=mgr.device
                    )
                    dist.all_gather_into_tensor(
                        gathered,
                        shard_gpu.view(shard, blk_bytes),
                        group=mgr.tp_group,
                    )
                    dst_ids = torch.tensor(
                        [p[1] for p in pairs], dtype=torch.long, device=mgr.device
                    )
                    gpu_flat.index_copy_(0, dst_ids, gathered[:n])
                else:
                    # Gather contiguously into staging then scatter into strided BLHNC
                    stg = torch.empty(
                        (1, n, blk_bytes), dtype=torch.uint8, device=mgr.device
                    )
                    h_ids = torch.tensor(
                        [p[0] for p in pairs], dtype=torch.int32, device=mgr.device
                    ).view(1, n)
                    d_ids = torch.arange(
                        n, dtype=torch.int32, device=mgr.device
                    ).view(1, n)
                    c_t = torch.tensor([n], dtype=torch.int32, device=mgr.device)
                    torch.ops._C_cache_ops.hisparse_gather_compact(
                        host_flat, stg, h_ids, d_ids, c_t
                    )
                    dst_ids = torch.tensor(
                        [p[1] for p in pairs], dtype=torch.long, device=mgr.device
                    )
                    gpu_flat.index_copy_(0, dst_ids, stg.view(n, blk_bytes))
            else:
                # gpu_flat is non-contiguous BLHNC (stride(0) = 87,040 B across
                # 4 layers), while swap_blocks assumes contiguous block stride.
                # Pack selected GPU blocks contiguously on HBM (~1.5 TB/s, ~2 us)
                # then DMA via swap_blocks into contiguous Host RAM.
                src_ids = torch.tensor(
                    [p[0] for p in pairs], dtype=torch.long, device=mgr.device
                )
                packed = gpu_flat.index_select(0, src_ids).contiguous()
                mapping = torch.tensor(
                    [(i, p[1]) for i, p in enumerate(pairs)], dtype=torch.int64
                )
                torch.ops._C_cache_ops.swap_blocks(
                    packed, host_flat, blk_bytes, mapping
                )
