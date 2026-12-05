# DeepSeek-V4.1-Flash Detailed Benchmarks (Researcher Reference)

Complete measured throughput, step latency, per-`K` hardware step curves,
long-context, and PD isolation records across SM80 deployment topologies.
All measurements use unmodified official `DeepSeek-V4.1-Flash-1017` weights and
[`scripts/benchmark-vllm.mjs`](../../../scripts/benchmark-vllm.mjs)
(`exact_token_ids=true`, unique `cache_salt`, `cached_tokens=0` on cold runs).

For user-oriented deployment quickstarts see [`../README.md`](../README.md);
for 5× KV capacity expansion see [`HOST-KV-OFFLOAD.md`](HOST-KV-OFFLOAD.md);
for kernel/runtime details see [`KERNELS-AND-RUNTIME.md`](KERNELS-AND-RUNTIME.md);
for adaptive speculative verification see
[`ADAPTIVE-SPECULATIVE-DECODING.md`](ADAPTIVE-SPECULATIVE-DECODING.md).

---

## Measurement Notes & MoE Phase-Locking Caveat

When benchmarking 384-expert MoE models (`topk=6`) at `temperature=0` with
identical prompts across concurrent streams:

- **Phase-locked identical streams (`--mode decode` at low `c`)** can stay
  token-identical across all concurrent requests, activating only ~12 unique
  experts per step instead of ~48–250, which artificially reduces step latency
  by `3–5 ms` (e.g. `decode c=8` locked at `74.1 st/s` / `1,159 tok/s` vs
  decoupled `prose c=8` at `60.0 st/s` / `928 tok/s` on the exact same server).
- **`--mode prose`** naturally diverges across concurrent streams within ~6
  steps due to 1-ULP floating-point differences in acceptance length, producing
  realistic production-like diverse expert routing. When comparing runs, always
  compare decoupled `prose` (and diverse `temperature=0.7` long-context runs)
  rather than phase-locked identical streams.
- **180 W power-capped kernel microbenchmarks** must pre-warm for ≥2 s and
  interleave A/B runs; cold-clocked runs (`1695 MHz`) vs steady-state
  power-capped clocks (`~1150 MHz`) create ~30–40% false speedups.

---

## 1. 6× 80G PD Disaggregation + Host KV Offload (`compose.pd.yml`, 180 W)

Production stack (`vllm@1cf88f5b`, `lmcache` `0001..0013` with zero-PCIe
Host-SHM KV transfer + MXFP4 Indexer K `128↔1024` repack):

- **4D Decode (`GPUs 0–3`, NUMA 0 `PIX` x16)**: `TP=4`, `tp4_decode`, `mnbt=1024`,
  `max_num_seqs=64`, `FULL_DECODE_ONLY (max=64)` (`43/43` FULL graphs =
  `0.82–0.83 GiB`, `0` piecewise, share-padded Metadata Graphs = `0` eager
  warnings), `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`, Sparse Host KV Offload +
  default 2-Tier Hot-Buffer (`4096` slots/req for `c<=32`, `1024` for
  `c=33..64`), `3.10 GB` KV (`0.29 GiB` offload static + `2.60 GiB` GPU Indexer
  K + SWA → **`12.26M – 15.92M`** dynamic KV tokens; `457–525 MiB` free VRAM
  after 54K multi-concurrency stress).
- **2P Prefill (`GPUs 4–5` / `6–7`, NUMA 1)**: `TP=2` YOCO Encoder-Only
  (`layers 0..20`), `tp2_prefill`, `mnbt=8192`, `max_num_seqs=16`, `3.00 GB` KV
  (`2.62M–3.27M` tokens, `~2.2 GiB` free VRAM headroom), SJF priority scheduling.

### 1.1 Decode Throughput via Router `:8000` (`max_tokens=500`, 180 W)

| Concurrency `c` | Max In-Graph `K` | `prose` (`full_tok_s` / `step_s` / `step_ms` / `per_req`) | `code` (`full_tok_s` / `step_s` / `acc`) |
|---:|---:|---|---|
| **1** | `5` | **258.9** (`116.7 st/s`, `8.57 ms`, `258.9/req`) | **577.9** (`100.6 st/s`, `acc 5.65`) |
| **6** | `5` | **777.0** (`65.9 st/s`, `15.17 ms`, `127.8/req`) | — |
| **8** | `5` | **922.3** (`58.4 st/s`, `17.13 ms`, `115.0/req`) | **1,934.9** (`43.7 st/s`, `acc 5.39`) |
| **10** | `5` | **1,004.1** (`55.7 st/s`, `17.95 ms`, `101.3/req`) | **2,145.7** (`39.8 st/s`, `acc 5.39`) |
| **12** | `4` | **1,108.2** (`48.6 st/s`, `20.59 ms`, `92.5/req`) | **2,122.8** (`38.7 st/s`, `acc 4.74`) |
| **16** | `3` | **1,291.6** (`48.8 st/s`, `20.49 ms`, `81.0/req`) | **2,280.0** (`37.2 st/s`, `acc 3.81`) |
| **18** | `2` | **1,324.6** (`45.3 st/s`, `22.09 ms`, `73.7/req`) | **2,075.0** (`39.3 st/s`, `acc 3.15`) |
| **24** | `1` | **1,581.4** (`41.0 st/s`, `24.38 ms`, `66.0/req`) | — |
| **32** | `1` | **1,805.9** (`35.0 st/s`, `28.58 ms`, `56.6/req`) | **2,407.9** (`38.1 st/s`, `acc 1.98`) |
| **48** | `0` | **2,176.6** (`45.4 st/s`, `22.05 ms`, `44.8/req`) | — |
| **64** | `0` | **2,425.3** (`37.9 st/s`, `26.39 ms`, `37.1/req`) | — |

### 1.2 Long-Context (`54K`) Multi-Concurrency & Live Production Load (180 W)

- **Controlled `54K` prompt benchmark** (`temperature=0.7`, `acc=1.54–1.80`,
  via Router `:8000` including 4D tail prefill):

| Concurrency `c` | Per-Request (`tok/s`) | Step Latency (`ms/step`) |
|---:|---:|---:|
| **1** | **192.3** | `9.36 ms` |
| **8** | **82.0** | `20.8 ms` |
| **12** | **66.4** | `24.8 ms` |
| **16** | **54.9** | `28.0 ms` |
| **18** | **49.9** | `30.8 ms` |

- **Live multi-agent production traffic**: `Running = 16–18` at `~55K` average
  context (`acc = 2.2–2.5`) sustains **`982 – 1,043 tok/s`** (`58–62 tok/s/req`,
  `437–505 MiB` free VRAM, `0` eager metadata warnings, `0` policy failures, `0`
  OOM).

### 1.3 `2P` YOCO Cold Prefill, Anti-Jitter Isolation & SJF Stress (180 W)

| Target Length | Isolated `2P` (x8+x16) | Isolated `2P` (dual x16) | End-to-End via Router `:8000` (Cold Needle) |
|---:|---:|---:|---:|
| **8K** (`11,383` E2E) | `7,230 tok/s` | — | `7,554.6 tok/s` (`TTFT 1.507 s`, PASS) |
| **32K** (`45,107` E2E) | **`9,267 tok/s`** | **`9,424 tok/s`** | **`8,799.2 tok/s`** (`TTFT 5.126 s`, PASS) |
| **64K** (`90,778` E2E) | **`9,197 tok/s`** | **`9,313 tok/s`** | **`8,147.4 tok/s`** (`TTFT 11.142 s`, PASS) |
| **128K** (`178,657` E2E) | **`8,810 tok/s`** | **`8,810 tok/s`** | **`7,758.2 tok/s`** (`TTFT 23.028 s`, PASS) |

- **Zero-Jitter Isolation (`c=16` streaming Decode + simultaneous `90,155`-token cold Prefill)**:
  - Concurrent `90,155`-token Prefill: `TTFT = 10.610 s` (**`8,497.3 tok/s`**), `cached=0`, Needle PASS.
  - Decode `c=16` during 90K Prefill: `ITL P50 = 29.4 ms` / `P95 = 32.8 ms` (zero degradation vs Decode-only baseline).
- **6-Way Staggered Mixed-Length SJF Prefill (`179K + 88.5K` at `t=0`, `22.8K / 5.8K / 2.8K / 748` at `t=+0.40..0.55 s`)**:
  - Strict shortest-job-first completion order: `748` (`+4.09 s`) → `2,831` (`+4.29 s`) → `5,775` (`+5.91 s`) → `22,754` (`+10.94 s`) → `88,482` (`+31.14 s`) → `179,025` (`+35.54 s`).
  - Total **`299,615` cold tokens** in `35.54 s` (**`8,430 tok/s`** aggregate), `6/6` Needles PASS, `0` OOM.

---

## 2. 4× 80G Pure TP4 (`compose.yml`, Pure GPU KV + LMCache)

`TP=4, EP=1, NI=576`, `nvfp4_ds_mla` (`2.20 GB/rank` → `2,014,502` GPU KV
tokens = `1.92× 1M`), `mnbt=3072`, `tp4_fused`, `0` OOM across 1M prefill and
`c=32` stress.

### 2.1 Cold Prefill (`tok/s`, `c=1`, `cached_tokens=0`)

| Target Length | 180 W Power Cap | 250 W Power Limit | 250 W vs 180 W |
|---:|---:|---:|---:|
| **64K** | **11,287.6** | **12,911.9** | +14.4% |
| **128K** | **11,913.0** | **12,803.8** | +7.5% |
| **256K** | **11,454.2** | **12,417.1** | +8.4% |
| **512K** | **10,324.8** | **11,555.2** | +11.9% |
| **1M** | **8,898.4** | **9,842.6** | +10.6% |

*(Note: On 4× 80G with Sparse Host KV Offload enabled on unified TP4 at 180 W,
cold prefill measured `9,350 tok/s` at 64K `c=1`, `9,603 tok/s` at 64K `c=16`,
`9,261 tok/s` at 128K `c=1`, and `7,020 tok/s` at 1M `c=1` with Needle PASS.)*

### 2.2 Decode Throughput & Step Latency (`full_batch_tok_s` / `step_ms`, `max_tokens=500`)

#### 180 W Power Cap

| Concurrency `c` | `prose` | `code` | `counting` |
|---:|---:|---:|---:|
| **1** | **250.2** (`7.85 ms`, acc 1.96) | **577.5** (`9.56 ms`, acc 5.46) | **670.7** (`8.86 ms`, acc 5.88) |
| **2** | **400.5** (`9.43 ms`, acc 1.89) | **849.2** (`13.12 ms`, acc 5.47) | **1,067.0** (`11.19 ms`, acc 5.88) |
| **4** | **665.3** (`11.33 ms`, acc 1.89) | **1,339.0** (`16.63 ms`, acc 5.42) | **1,754.8** (`13.64 ms`, acc 5.88) |
| **8** | **1,037.4** (`13.49 ms`, acc 1.75) | **1,884.8** (`23.54 ms`, acc 5.40) | **2,540.5** (`18.87 ms`, acc 5.88) |
| **16** | **1,319.3** (`21.33 ms`, acc 1.77) | **2,604.4** (`33.99 ms`, acc 5.38) | **3,202.8** (`29.95 ms`, acc 5.88) |
| **32** | **1,740.8** (`32.50 ms`, acc 1.76) | **3,317.9** (`52.89 ms`, acc 5.46) | **3,918.5** (`48.98 ms`, acc 5.88) |

#### 250 W Power Limit

| Concurrency `c` | `prose` | `code` | `counting` |
|---:|---:|---:|---:|
| **1** | **278.3** (`7.73 ms`, acc 2.15) | **621.9** (`8.88 ms`, acc 5.46) | **718.5** (`8.27 ms`, acc 5.88) |
| **2** | **432.4** (`8.76 ms`, acc 1.89) | **936.8** (`11.89 ms`, acc 5.47) | **1,152.5** (`10.36 ms`, acc 5.88) |
| **4** | **719.9** (`10.80 ms`, acc 1.95) | **1,403.9** (`15.66 ms`, acc 5.48) | **1,818.8** (`13.16 ms`, acc 5.88) |
| **8** | **1,098.7** (`13.77 ms`, acc 1.88) | **2,141.1** (`20.62 ms`, acc 5.46) | **2,767.0** (`17.32 ms`, acc 5.88) |
| **16** | **1,460.6** (`21.26 ms`, acc 1.94) | **2,858.0** (`30.44 ms`, acc 5.40) | **3,572.1** (`26.86 ms`, acc 5.88) |
| **32** | **1,979.7** (`26.59 ms`, acc 1.65) | **3,624.4** (`47.96 ms`, acc 5.44) | **4,310.0** (`44.53 ms`, acc 5.88) |

### 2.3 Long-Context Decode (`64K` Prompt Context, Pure GPU, 180 W)

| Concurrency `c` | `prose` | `counting` |
|---:|---:|---:|
| **1** | **240.1** (`8.65 ms`) | — |
| **8** | **866.9** (`15.00 ms`) | — |
| **32** | **1,217.9** | **2,314.7** |

### 2.4 Unified 4× 80G TP4 + Sparse Host KV Offload (`~10M` Active KV, 180 W)

Measured on unified 4× 80G TP4 with `VLLM_DSV41_HOST_KV_OFFLOAD=1` (`180 W`,
decoupled diverse routing, `0` OOM, `0` policy failures):

- **Cold Prefill (`180 W`)**: `64K c=1` **`9,350.5 tok/s`** (`TTFT 5.74 s`) · `64K c=4` **`9,438 tok/s`** · `64K c=16` **`9,602.6 tok/s`** (`860K` concurrent) · `128K c=1` **`9,261 tok/s`** · `1M c=1` (`927K` + NIH) **`7,020 tok/s`** (PASS).
- **Decode Throughput (`full_batch_tok_s` / `step_s`, `max_tokens=500`, `180 W`)**:

| Concurrency `c` | `prose` | `code` | `counting` |
|---:|---:|---:|---:|
| **1** | **253.8** (`118.5 st/s`) | **554.6** (`99.5 st/s`) | **635.7** (`107.0 st/s`) |
| **8** | **943.6** (`60.6 st/s`) | **1,993.1** (`45.4 st/s`) | **2,485.4** (`51.9 st/s`) |
| **16** | **1,355.3** (`50.3 st/s`) | **2,833.2** (`32.3 st/s`) | **3,117.5** (`33.1 st/s`) |
| **32** | **1,823.1** (`34.6 st/s`) | **3,524.3** (`20.2 st/s`) | **4,108.8** (`21.8 st/s`) |
| **48** | **2,142.3** (`42.9 st/s`, `K=0`) | **3,706.5** (`14.3 st/s`) | **4,391.6** (`15.6 st/s`) |
| **64** | **2,438.7** (`36.6 st/s`, `K=0`) | **4,011.2** (`11.9 st/s`) | **4,627.8** (`12.1 st/s`) |
| **96** | **2,736.1** (`27.7 st/s`, `K=0`) | **4,255.7** (`8.3 st/s`) | **5,047.4** (`9.0 st/s`) |

### 2.5 Per-`K` (`k=0..5`) Hardware Step Latency Curves (`4× 80G TP4`, 180 W)

Calibrated steady-state step times (`ms/step`) from `COST0_MS_TP4` and
`COST_MS_TP4` in `vllm/v1/core/sched/dsv41_measured_policy.py` (used as the
scale-free prior by `OnlineCostModel` before live online rescaling):

| Concurrency `c` | `K=0` (no DSpark) | `K=1` (`w=2`) | `K=2` (`w=3`) | `K=3` (`w=4`) | `K=4` (`w=5`) | `K=5` (`w=6`) |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | `6.90` | `7.55` | `7.95` | `8.20` | `8.75` | `9.30` |
| **2** | `7.40` | `8.50` | `9.20` | `9.90` | `10.60` | `11.30` |
| **4** | `8.20` | `9.70` | `10.90` | `11.80` | `12.90` | `13.80` |
| **8** | `9.50` | `14.10` | `16.20` | `18.00` | `19.60` | `21.30` |
| **16** | `13.50` | `16.50` | `20.40` | `24.00` | `27.80` | `29.80` |
| **32** | `20.50` | `29.00` | `36.20` | `44.00` | `47.00` | `49.00` |
| **48** | `20.50` | `38.00` | `48.00` | `56.00` | `62.00` | `66.00` |
| **64** | `25.00` | `50.00` | `58.00` | `66.00` | `74.00` | `82.00` |
| **96** | `30.00` | `66.00` | `78.00` | `90.00` | `102.00` | `114.00` |
| **128** | `40.80` | `82.00` | `104.00` | `124.00` | `144.00` | `160.00` |

**Measured fixed-`K` `prose` sweep on Pure TP4 (`180 W`, with `k`-aware DSpark tail slicing):**

| Concurrency `c` | `K=1` | `K=2` | `K=3` | Optimal `K` for `prose` |
|---:|---|---|---|---|
| **1** | `7.22 ms` | `7.66 ms` | `8.17 ms` (`270.1 tok/s`) | `K=2..3` |
| **8** | `11.30 ms` (`1,120.5 tok/s`) | — | — | `K=1..2` |
| **16** | `18.75 ms` (`1,370.2 tok/s`) | — | — | `K=1` |
| **32** | **`27.13 ms`** (`1,884.9 tok/s`) | `35.37 ms` (`1,732 tok/s`) | `42.53 ms` (`1,545 tok/s`) | **`K=1`** (`+22%` over `K=3`) |

*(And at `c >= 48` on 4D Host KV Offload `prose`, `K=0` beats `K=1`: e.g. `c=48 K=0` achieves `22.05 ms/step` = `2,176.6 tok/s`, and `c=64 K=0` achieves `26.39 ms/step` = `2,425.3 tok/s`.)*

---

## 3. 6× 80G `TP=2 × DP=3 × EP=6` (`compose.dp3-ep6.yml`, 180 W)

Backbone `TP=2 × DP=3 × EP=6` (`64` experts/GPU, `NI=2304, SP=True, round_robin`)
+ local PIX `TP=2 EP=1` DSpark (`NI=1152`), `192` max requests (`64/DP`),
`VLLM_DSV41_OPT_PROFILE=tp2_dp3_ep6`, strict `180 W` stock clocks.

### 3.1 Decode Throughput (`full_batch_tok_s`, 180 W)

| Total Concurrency `c` (`per-DP`) | `prose` | `code` | `counting` |
|---:|---:|---:|---:|
| **1** (`1`) | **206.0** (`91.4 st/s`) | **433.6** | **495.9** |
| **16** (`5–6`) | **1,562.0** | **3,305.5** | **3,889.7** |
| **32** (`10–11`) | **2,236.6** | **4,423.5** | **5,308.4** |
| **48** (`16`) | **2,906.2** | — | — |
| **64** (`21–22`) | **3,217.9** | **6,212.3** | **7,010.0** |
| **96** (`32`) | **4,083.5** | **7,145.8** | **8,297.7** |
| **192** (`64`) | **5,328.0** *(run 2: `5,025`)* | **7,406.9** | **7,999.1** |

- **Cold Prefill (180 W)**: `64K c=1` **`9,595.8 tok/s`** · `64K c=3` **`22,216.5 tok/s`** (`7.245 s`) · `128K c=1` **`9,398.8 tok/s`**.

### 3.2 Per-`K` Hardware Step Latency Curve (`DP3×EP6`, per-DP `c_dp`, 180 W)

Calibrated from `COST0_MS_DP3_EP6` and `COST_MS_DP3_EP6` (`ms/step`):

| Per-DP `c_dp` (`Total c`) | `K=0` | `K=1` | `K=2` | `K=3` | `K=4` | `K=5` |
|---:|---:|---:|---:|---:|---:|---:|
| **1** (`3`) | `10.2` | `10.00` | `10.65` | `11.05` | `11.55` | `12.05` |
| **2** (`6`) | `11.0` | `12.00` | `12.80` | `13.60` | `14.40` | `15.10` |
| **4** (`12`) | `13.5` | `14.50` | `16.50` | `18.40` | `20.10` | `21.80` |
| **6** (`18`) | `16.5` | `17.50` | `20.60` | `23.50` | `26.20` | `28.80` |
| **8** (`24`) | `18.5` | `20.50` | `24.50` | `28.00` | `31.20` | `34.00` |
| **16** (`48`) | `22.5` | `27.00` | `34.00` | `40.00` | `45.00` | `49.50` |
| **32** (`96`) | `29.5` | `42.00` | `54.00` | `64.00` | `72.50` | `80.00` |
| **64** (`192`) | `36.0` | `62.00` | `80.00` | `96.00` | `110.00` | `121.00` |

---

## 4. Legacy Baseline Comparison (`4× 80G TEP4` Base vs Fused Stack, `ms/step`)

Comparison of `COST_MS_BASE` (baseline SM80 TEP4 before Lamport/R2 fusion) vs
`COST_MS_FUSED` (full SM80 fusion stack: 1/2-hop Lamport collectives, C++ thin
`wo_a`, TP-local greedy verification, `fused_gate_topk_align`, `w2_splitk_ep`,
Stream-K dense MXFP8) vs current `COST_MS_TP4` (Pure TP4 `EP=1, NI=576`):

| Concurrency `c` | `TEP4 Base` (`K=1 / K=5`) | `TEP4 Fused` (`K=1 / K=5`) | `Pure TP4` (`K=1 / K=5`) | Speedup (`Pure TP4` vs `TEP4 Base`) |
|---:|---:|---:|---:|---:|
| **1** | `12.84 / 15.72 ms` | `8.90 / 10.98 ms` | **`7.55 / 9.30 ms`** | **1.70× / 1.69×** |
| **2** | `14.72 / 18.25 ms` | `9.90 / 12.70 ms` | **`8.50 / 11.30 ms`** | **1.73× / 1.62×** |
| **4** | `16.80 / 22.05 ms` | `11.10 / 15.02 ms` | **`9.70 / 13.80 ms`** | **1.73× / 1.60×** |
| **8** | `22.34 / 30.20 ms` | `14.00 / 20.54 ms` | **`14.10 / 21.30 ms`** | **1.58× / 1.42×** |
| **16** | `28.55 / 38.80 ms` | `20.20 / 29.64 ms` | **`16.50 / 29.80 ms`** | **1.73× / 1.30×** |
| **32** | `40.50 / 56.70 ms` | `33.10 / 48.57 ms` | **`29.00 / 49.00 ms`** | **1.40× / 1.16×** |
