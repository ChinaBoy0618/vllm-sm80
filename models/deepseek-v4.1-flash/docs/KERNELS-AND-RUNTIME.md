# SM80 Kernels, Collectives & Runtime Architecture (Researcher Reference)

This document describes the CUDA/C++ kernels, PCIe/NVLink collectives,
Host KV Offload architecture, CUDA Graph optimizations, and hardware/BIOS
tuning developed for DeepSeek-V4.1-Flash (`552B` MoE, `8B` prefill / `16B`
decode active, `nvfp4_ds_mla` `890 B/tok` KV, YOCO 20+20 architecture) on
NVIDIA SM80 GPUs (A100 / CMP 170HX 80G).

- User quickstart & deployment overview: [`../README.md`](../README.md)
- Full benchmark & per-`K` records: [`BENCHMARKS.md`](BENCHMARKS.md)
- Sparse Host KV Offload (5× KV expansion): [`HOST-KV-OFFLOAD.md`](HOST-KV-OFFLOAD.md)
- Adaptive speculative verification algorithm: [`ADAPTIVE-SPECULATIVE-DECODING.md`](ADAPTIVE-SPECULATIVE-DECODING.md)

---

## 1. Native SM80 CUDA/C++ Extensions (`models/deepseek-v4.1-flash/native/`)

NVIDIA SM80 lacks native FP4 (`e2m1`) and FP8 (`e4m3`) Tensor Core
instructions. Naive upcast-to-BF16 dequantization doubles HBM weight traffic
and cuts decode throughput in half. All 7 self-contained extensions below are
compiled from source during `scripts/build-deepseek-v41-image.sh` (several
originated during the early PP6 CMP 170HX effort and remain core hot-path
kernels across Pure TP4, PD, and DP3×EP6):

| Extension | Compiled Artifact | Hot Path & Key Kernel Design | Measured / Structural Impact |
|---|---|---|---|
| `native/dsv4_moe` | `vllm/_dsv4_moe_C.abi3.so` | SM80 weight-streaming MXFP4 MoE (`mxfp4_decode.cu`, `mxfp4_decode_v2.cu`): in-register FP4+UE8M0 dequant directly into MMA for `w13` (fused SwiGLU) and `w2`, GPU-side dynamic `nblk` Split-K (`dynks`) for `NI=576`, single-CTA deterministic align, and `mxfp4_dec2_bm16` (80 reg/thread, zero register spill). | Sustains **`1,700–1,900 GB/s`** effective HBM read bandwidth under `180 W` cap (vs `2,212 GB/s` theoretical peak). Avoids Marlin `BS=8` CTA saturation that starves concurrent aux-stream shared experts/collectives at `M <= 160` (`-6%` to `-20%` avoided). On 6-GPU `DP3×EP6` large batches (`M >= 192`), splits cold experts to `dec2 BM=16` and hot experts to Marlin. |
| `native/dsv41_dense_mxfp8` | `vllm/_dsv41_dense_mxfp8.so` | 1×-HBM dense MXFP8 decode GEMV / Split-K GEMMs (`M <= 192`), fused split `wq_b + indexer.wq_b` epilogue, `splitk_m8` for small batches. *(Originated in PP6 era; refined for TP4/PD.)* | Eliminates intermediate BF16 weight materialization across all dense projections (`q/kv/o`, shared experts, `lm_head` / DSpark). |
| `native/dsv41_r2` | `vllm/_dsv41_r2_C.abi3.so` | Single-kernel `fused_gate_topk_align` + `dsv4_topk_v2` (with `is_padding` & `bias_vl`, supporting `local_e <= 384`), `w2_splitk_ep` (256-col + fused shared `__hadd2`), C++ Tensor-Core `woa_mxfp8_splitk`, `tp_greedy_*` TP-local speculative verification, and zero-HBM `dequant_marlin_mxfp8` for cuBLAS prefill. | Collapses MoE router → top-k → expert alignment into one launch; `tp_greedy_*` performs local argmax across the 129K vocabulary shards without full logits AllGather; `dequant_marlin_mxfp8` removes persistent BF16 weight copies during prefill. |
| `native/dsv41_indexer` | `vllm/_dsv41_indexer_C.abi3.so` | Fast CUDA sparse-indexer logits + top-512 / top-2048 writer (`idx_prefill.cu`). *(Originated in PP6 era.)* | Caps 1M-context prefill indexer workspace to 131K chunks (saving `>1 GiB` VRAM). On 4D decode with `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` and `M <= 64` (16 rows/rank on TP4), runs 64K Indexer in a **single chunk (`~1.15 ms`)**. |
| `native/dsv41_swa` | `vllm/_dsv41_swa_C.abi3.so` | In-place ragged sliding-window metadata builder + fused Q-norm / RoPE / KV insert (`fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`). *(Originated in PP6 era.)* | Single-kernel Q-norm + RoPE + KV write for both sliding-window (`W=128`) and global YOCO attention layers. |
| `native/dsv41_pcie_dma` | `vllm/_dsv41_pcie_dma_C.so` | `O(1)` `K=3` triple-buffered Copy-Engine Ring DMA (`ce_reduce_scatter`, `ce_all_gather`, `ce_all_reduce_inplace`) using `cuMemcpyDtoDAsync` + 64-bit bidirectional PTX/hardware memory-op ACKs. | Moves large prefill tensors at **`24.5 GB/s`** P2P ring bandwidth without consuming SM cycles or hitting the `180 W` power wall during GEMMs. |
| `native/dsv41_engram_cpu` | `.../common/_dsv41_engram_cpu.so` | OpenMP + AVX2/FMA packed `264 B` FP8+UE8M0 host Engram gather + Local Partial-Dot (`M >= 160`, 5× bandwidth reduction). *(Originated in PP6 era; extended with shared `/mnt/engram-shm` UVA table + async DMA prefetch.)* | Keeps the `188.8 GiB` (`2 × 94.4 GiB`) Engram tables in a single shared `mlock`ed tmpfs across all containers (`2P` + `4D` / `6D`), preventing host RAM duplication. |

---

## 2. Topology-Aware SM80 Collectives (PCIe `PIX` / `NODE` / `SYS` & NVLink)

DeepSeek-V4.1-Flash decode triggers ~86 small-payload collectives per step;
standard PyNCCL over PCIe adds `5–6 ms/step` of synchronization overhead.
At worker startup, `ampere_peer_topology()` queries
`cudaDevP2PAttrPerformanceRank` / NVML and selects the matching collective path
with zero manual code edits:

- **Single-Switch PCIe Gen4 P2P (`"pcie"`, `PIX`)**:
  - **3-Regime CuTe Push-Lamport AllReduce (`all_reduce.py`)**: `OneShot`
    (`M=1..2`), `TwoShot` (`M=3..15`), and `Ring` (`M=16..192` with Hop-0 PCIe
    overlap and deferred sentinel reset), fused with `mHC` and `DeferringMarlinExperts`
    to minimize launches.
  - **DSpark Symmetric-Memory Exchange (`markov_symm.py`)**: single-kernel
    Lamport exchange across the 5 speculative Markov draft steps.
  - **Row-Sharded Prefill**: uses `dsv41_pcie_dma` Copy-Engine Ring DMA.
- **Cross-RC Switchless PCIe (`"pcie_node"`, `NODE` / `PHB`)**:
  - Uses contention-free 2-hop `RecDouble` (`M <= 2`) + strict 1-to-1 6-hop
    `Ring` (`M >= 3`) Lamport AllReduce (`VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1`),
    preventing AMD EPYC Rome (Family 23) NBIO posted-write credit deadlock
    (which otherwise collapses 4-GPU All-to-All P2P to `0.75 GB/s`).
  - `VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES`: caps per-row CuTe
    `AmpereAllGather` (`columns.py` / `indexer.py`), falling back to NCCL Ring
    above the cap. Defaults to `64` on `pcie_node` + AMD Family 23 (Rome) and
    `0` (uncapped CuTe, `+7%` faster on Milan `lm_head`) on Family 25+ / Intel.
- **Dual-Socket `SYS` (`6× 80G DP3×EP6`)**:
  - Unidirectional Ring DMA + Block-32 INT8 activation compression +
    micro-batch overlap (`2×` faster than bidirectional/4+2 concurrent writes
    when Socket 0 shares an uplink, because only one cross-socket edge
    transmits at a time).
- **NVLink (`"nvlink"`)**:
  - Automatically unlocks full two-shot CuTe Lamport AllReduce
    (`ring_min_rows = 0`) and uncapped column AllGather across all decode batch
    sizes.

---

## 3. Memory, YOCO Prefill & Sparse Host KV Offload

### 3.1 YOCO Encoder-Only `2P` Prefill (`compose.pd.yml`, `compose.pd-2p6d.yml`)
DeepSeek-V4.1-Flash uses a 20-layer Encoder + 20-layer Decoder YOCO structure
with only 4 KV source layers (`[2, 8, 14, 20]`). Under
`VLLM_DSV41_YOCO_PREFILL_ONLY=1`:
- `2P` prefill loads only layers `0..20` (skipping the 20 decoder MoE layers
  and `lm_head`), fitting comfortably on `2× 80G` GPUs (`3.00 GB/GPU` KV,
  `2.62M–3.27M` tokens, `~2.2 GiB` free VRAM headroom).
- `VLLM_DSV41_PREFILL_ROW_SHARD_ATTN=1` shards replicated attention across
  `TP=2` rows alongside `moe_prefill` split-list (`NI=1152`) and whole-MoE
  (`2mb_moe=0`).

### 3.2 Sparse Host KV Offload (`5×` KV Expansion)
Offloads the 4 NVFP4 compressed KV source layers (`720 B/tok`, 80.9% of
context-scaling KV) to a single shared pinned `/dev/shm` pool (`SharedHostKVPool`)
while keeping Indexer K (`176 B/tok`, `1024`-tok blocks), SWA-128, and a
unified zero-edit GPU slab (`Resident Active Tail` + default 2-Tier Hot-Buffer
`4096/1024` sharing `144 MiB`) on GPU — expanding 4D KV capacity from `3.07M`
to **`12.26M – 15.92M`** active tokens (and unified 4×80G TP4 from `2.01M` to
`~10M`), with zero-PCIe Host-SHM PD transfer (`patches/lmcache/0013`) and zero
edits to `SparseMlaPartial`/`SparseMlaMerge`.

See the dedicated deep dive in [`HOST-KV-OFFLOAD.md`](HOST-KV-OFFLOAD.md).

### 3.3 Vision Tower Offload & Shared Engram SHM
- **Vision Tower + `embed_tokens`**: `VLLM_DSV41_OPT_PROFILE=auto` sets
  `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` (`0 B` permanent GPU HBM for vision,
  in-graph text embedding via `VLLM_DSV41_IN_GRAPH_TEXT_EMBED=1`) whenever
  weight-sharding GPUs `< 6` (4× TP4 / 4D), and keeps Vision resident in HBM
  when `>= 6` GPUs (`DP3×EP6` / `6D`).
- **Shared Engram (`/mnt/engram-shm`)**: `models/deepseek-v4.1-flash/scripts/prepare-engram-shm.py`
  pre-packs the `188.83 GiB` Engram tables once onto a NUMA-interleaved `tmpfs`
  mounted read-only into all `P` and `D` containers.

---

## 4. CUDA Graph Architecture & Share-Padded Metadata Graphs

### 4.1 Pure `FULL_DECODE_ONLY (M <= 64)` on `4D` (`compose.pd.yml`)
- `--max-num-seqs=64`, `cudagraph_mode="FULL_DECODE_ONLY"`,
  `max_cudagraph_capture_size=64`, `max_decode_cudagraph_capture_tokens=64`
  (zero PIECEWISE graphs; shared activation pool shrinks `9×` from `576 → 64`).
- Dense speculative bucket table (`43/43` FULL graphs = **`0.82–0.83 GiB`**,
  23 s capture, **`6.2%`** mean padding waste across `c=1..32`):
  - `VLLM_DSV41_DECODE_REQ_SIZES=1,2,4,6,8,10` (`w=6, K=5`)
  - `VLLM_DSV41_SUBWIDTH_GRAPHS=1,2:3-5;4,6,8,10,12:2-5;16:2-4;20:2-3;24,28:2;32:1-2;48,64:1`
  - `VLLM_DSV41_DSPARK_REQ_SIZES=1,2,4,6,8,10,12,16,20,24,28,32` (`c=33..64` runs `K=0` with zero DSpark)
- **`k`-Aware DSpark Tail Slicing**: splits DSpark into a shared prefix
  (`layers[0..1] + layers[2].attn`) plus per-`(num_reqs, k=1..5)` tail CUDA
  graphs (`layers[2].ffn + compute_draft_logits_shard + _fused_markov`),
  cutting `c=8 K=1` by `-1.30 ms` (`12.60 → 11.30 ms`) and `c=32 K=1` by
  `-1.09 ms` (`28.22 → 27.13 ms`).

### 4.2 Zero-VRAM Share-Padded Attention Metadata Graphs (`VLLM_DSV41_METADATA_SHARE_PADDED=1`)
Previously, intermediate request counts (e.g. `c=17, 18, 25`) missed the
exact `(n, padded*w)` key in `metadata_graphs.py` and fell back to eager
metadata preparation on every step.
- `_token_request_mapping_kernel` (`vllm/v1/attention/ops/metadata.py`) was
  extended so `num_mapped < 0` reads the real token count directly from GPU
  `query_start_loc[num_reqs]`.
- `CommonAttentionMetadata.token_to_req_indices` passes `-1` when
  `num_tokens >= num_mapped_tokens`.
- `metadata_graphs.py` shares a single `(padded, padded*w)` Metadata CUDA Graph
  across all `n <= padded` when `PCP=1` + adaptive verification is active:
  **`0 B` extra VRAM, bitwise-identical output, and `0` eager metadata warnings
  across `c=1..64`**.

---

## 5. Optimisation Profiles (`vllm/dsv41_opt_profile.py`)

`VLLM_DSV41_OPT_PROFILE` applies defaults via `os.environ.setdefault` in
`vllm.env_override` before any other vLLM import; explicit environment
variables always take precedence.

| Profile | Target Topology | Summary of Overrides |
|---|---|---|
| `auto` (default) | Any SM80 / any model | Inspects `config.json` + `-tp`/`-pp`/`-dp`/`--enable-expert-parallel`. Non-DeepSeek models remain untouched upstream vLLM. Auto-selects `tp4_fused`, `tep4_fused`, `tp2_prefill`, `default`/`verification` (`PP>1`), or `tp_auto`. Sets `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` iff sharding GPUs `< 6`. |
| `tp4_fused` | 4× 80G Pure TP4 (`compose.yml`) | `EP=1, NI=576`: 3-regime push-Lamport finalize, `dynks` W13, Engram Local Partial-Dot (`M>=160`), `fused_gate_topk_align` (`local_e<=384`), `moe_prefill` split-list (`NI=576`), `OnlineCostModel` (`COST_MS_TP4`) + `CapturedGraphIndex` + `K=0`. |
| `tp4_decode` | 4× 80G PD Decode (`compose.pd.yml`) | Inherits `tp4_fused` decode/DSpark fusions; disables prefill-only DMA/overlap/MXFP8-cuBLAS slabs; sets `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`. Pairs with Sparse Host KV Offload, `FULL_DECODE_ONLY M<=64`, and share-padded Metadata Graphs. |
| `tp2_prefill` | 2× 80G PD YOCO Prefill (`compose.pd.yml`, `compose.pd-2p6d.yml`) | `VLLM_DSV41_YOCO_PREFILL_ONLY=1` (layers `0..20`), `VLLM_DSV41_PREFILL_ROW_SHARD_ATTN=1`, `2mb_moe=0`, `moe_prefill` (`NI=1152`), `mnbt=8192`. |
| `tp2_dp3_ep6` | 6× 80G `TP2×DP3×EP6` (`compose.dp3-ep6.yml`, `compose.pd-2p6d.yml`) | `NI=2304`, `64` experts/GPU, local PIX `TP=2 EP=1` DSpark, HBM-resident Vision + `embed_tokens`, `COST_MS_DP3_EP6` + `K=0`, unidirectional Ring DMA + INT8 EP compression. |
| `default` / `verification` | 6× CMP 170HX PP6 | Base 1×-HBM MXFP8/MXFP4 kernels; `verification` enables sub-width FULL CUDA graphs, metadata replay, and `VLLM_PP_DECODE_COHORT_BALANCE`. |
| `tep4_fused` / `tep4_verification` | 4× 80G legacy TEP4 | Legacy `TP=4 + EP=4` profiles (`w2_splitk_ep` + fused shared add). |
| `off` / `0` | Any | Disables all automatic profile overrides. |

---

## 6. Host BIOS & PCIe P2P Tuning (`NODE` / Dual-Socket `SYS`)

PCIe P2P latency across CPU Root Complexes (`NODE`/`PHB`) or dual-socket
xGMI/UPI (`SYS`) is dominated by motherboard power-saving defaults. On a
dual-socket EPYC 7413 Milan host running 6-GPU `DP3×EP6`, disabling BIOS DF/xGMI
power saving alone raised `prose c=1` from **`83 → 184 tok/s`** with zero code
changes (restoring cross-socket P2P to `~4–5 µs`, `20 GB/s` uni / `40 GB/s` bi):

- **AMD EPYC Data Fabric / xGMI (Critical on `NODE` & `SYS`)**:
  - `DF Cstates` = **Disabled**
  - `APBDIS` = **1**, `Fixed SOC Pstate` = **P0** (prevents DF/SDP clock drops causing `2×–3×` P2P latency cliffs)
  - Dual-socket `SYS`: `xGMI Link Width Control` = **Full Width**, `Force xGMI Link Max Speed` = **Max (e.g. 18 Gbps)**
  - `Global C-state Control` = **Disabled** + `cpupower frequency-set -g performance` (eliminates `2–3 ms` `c=1` CPU wake-up jitter)
- **PCIe P2P / ACS / IOMMU**:
  - `Above 4G Decoding` = **Enabled**, `Re-Size BAR Support` = **Enabled**
  - `ACS` = **Disabled** in BIOS (or kernel `pci=disable_acs_redir=...`)
  - `IOMMU` = **Disabled** or `iommu=pt`
  - `PCIe Ten Bit Tag Support` = **Enabled** (when exposed by BIOS/AGESA)
- **PCIe Relaxed Ordering (`NVreg_EnablePCIERelaxedOrderingMode`)**:
  - Keep default **`0`** on single-switch `PIX` hosts (setting `1` gains only `+1.8–2.7%` cold prefill while adding `+0.07–0.89 ms/step` sync tail latency across ~86 decode barriers). Worth benchmarking locally on `PHB`/`NODE`/`SYS`.
- **Notable Upstream / Platform Fixes Included**:
  - Avoids `pin_memory=True` on CPU `EngineCore` grammar bitmask allocation (prevents a `~500 MiB` hidden `cuda:0` Primary Context that OOMed `2P` prefill on `json_schema` requests; later also merged upstream in `vllm-project/vllm#68764`).
