# Adaptive Speculative Verification Algorithm (Researcher Reference)

This document describes the adaptive speculative decoding algorithm implemented
for DeepSeek-V4.1-Flash DSpark (`K ∈ {0, 1, 2, 3, 4, 5}`) on the `vllm` branch
in:
- `vllm/v1/core/sched/dsv41_measured_policy.py` (`Policy`, `OnlineCostModel`,
  `CapturedGraphIndex`)
- `vllm/v1/core/sched/dsv41_fixed_policy.py` (`FixedHistoryPolicy`)

Enabled publicly via `enable_adaptive_verification: true` in `--speculative-config`.
Non-DeepSeek models keep standard vLLM behavior; explicit per-request
`"vllm_xargs": {"spec_k": 0..5}` always overrides the adaptive policy.

- User quickstart & deployment overview: [`../README.md`](../README.md)
- Detailed benchmarks & per-`K` step curves: [`BENCHMARKS.md`](BENCHMARKS.md)
- Sparse Host KV Offload (5× KV expansion): [`HOST-KV-OFFLOAD.md`](HOST-KV-OFFLOAD.md)
- SM80 kernels, collectives & CUDA Graph capture: [`KERNELS-AND-RUNTIME.md`](KERNELS-AND-RUNTIME.md)

---

## 1. Motivation & Problem Formulation

DeepSeek-V4.1-Flash ships a 3-layer DSpark drafter (`K = 5` draft tokens per
step). Fixed `K = 5` verification is strongly suboptimal across real serving
regimes:

1. **Content acceptance variance**: structured `code` / `counting` averages
   `acc ≈ 5.4–5.9` tokens/step (benefiting from `K = 5`), whereas natural-language
   `prose` averages `acc ≈ 1.6–2.1` tokens/step (draft positions 3–5 are mostly
   rejected while still paying full MoE, dense GEMM, and AllReduce cost).
2. **Concurrency & MoE saturation**: as batch size $c$ grows, verifying
   $M = c(K+1)$ tokens activates exponentially more unique experts out of
   $E = 384$ and crosses CUDA Graph capture ceilings. For example, on 4× 80G
   Pure TP4 at `c = 32`, `prose` achieves `1,885 tok/s` at `K = 1` (`27.13 ms`)
   vs `1,545 tok/s` at `K = 3` (`42.53 ms`); at `c = 48..64`, dynamically
   bypassing DSpark (`K = 0`, `22–26 ms/step`) beats all `K >= 1`.
3. **Zero-label, pure-CPU design**: the scheduler has no task labels (`prose`
   vs `code`), must run in ~8 µs/step on CPU with zero GPU synchronization or
   external I/O, and must adapt live to arbitrary GPU power caps (`180 W` vs
   `250 W`), context lengths, and CUDA Graph capture topologies.

The objective is to choose per-request draft width $k \in \mathcal{A}(c) \subseteq \{0, 1, 2, 3, 4, 5\}$
maximizing expected steady-state throughput:

$$S(c, k) = \frac{E[k]}{C(c, k)}$$

where $E[k]$ is the request-local expected committed tokens per step (with
$E[0] = 1$) and $C(c, k)$ is the live, graph-aware predicted step latency at
concurrency $c$.

---

## 2. Per-Request Survival Model (`Policy`)

Each active request owns a lightweight `Policy` instance tracking exponentially
discounted per-position acceptance evidence (`decay = 0.95`):

- After a step run at width $k \in \{1..5\}$ that accepted $a \in \{0..k\}$
  draft tokens:
  - Positions $j < k$ discount by `decay` ($\gamma = 0.95$) and update
    $\text{risk}_j \mathrel{+}= 1$, $\text{success}_j \mathrel{+}= \mathbb{1}[a > j]$.
  - Unobserved tail positions $j \ge k$ discount faster ($\gamma^3$) so stale
    tail history does not lock out recovery when content changes.
- **Geometric-Conjugate Markov Survival Curve**:
  Let $w_p = \max(0.55,\; 0.70 \cdot \text{prior})$ where $\text{prior}$ decays
  by $\gamma$ each step. The first-position acceptance rate is:

  $$p_0 = \operatorname{clip}_{[0, 1]}\!\left(\frac{\text{success}_0 + 0.65\,w_p}{\text{risk}_0 + w_p}\right)$$

  Higher draft positions $j \in \{1..4\}$ use an unconditional geometric survival
  prior $p_0^{j+1}$ (avoiding $4\times$ shrinkage compounding on unobserved
  tails) with strict monotonicity clamping:

  $$p_j = \min\!\left(p_{j-1},\; \operatorname{clip}_{[0, 1]}\!\left(\frac{\text{success}_j + w_p \cdot p_0^{j+1}}{\text{risk}_j + w_p}\right)\right)$$

  $$E[k] = 1 + \sum_{j=0}^{k-1} p_j \qquad (k = 1..5), \qquad E[0] = 1$$

When a request is running in `K = 0` bypass mode, acceptance counts are **not**
decayed on idle steps (which would drift back toward the neutral `0.65` prior
and trigger false exits); instead `decay_k0_idle()` fires only when a periodic
cohort probe runs.

---

## 3. Two-Level Online Step-Latency Model (`OnlineCostModel`)

Static offline lookup tables break whenever the user changes power limit
(`180 W` vs `250 W`), GPU SKU, interconnect (`PIX` / `NODE` / `NVLink`), or
average context length. `OnlineCostModel` (~8 µs/step pure CPU) combines a
4-parameter physical MoE surface with empirical-Bayes cell shrinkage:

### Level 1: 4-Parameter Physical MoE Surface (Active-Set NNLS)

$$T_{\text{phys}}(B, M) = \theta_0 + \theta_B \frac{B}{32} + \theta_{\text{moe}}\!\left(1 - \left(1 - \frac{K_{\text{moe}}}{E}\right)^{M_{\text{eff}}}\right) + \theta_M \frac{M_{\text{eff}}}{192}$$

- **Coupon-collector MoE term** $1 - (1 - K_{\text{moe}}/E)^{M_{\text{eff}}}$:
  models unique-expert weight-loading saturation cleanly and linearly as
  $M \to 0$ (avoiding $\sqrt{M}$ derivative singularities at $c=1$).
- **CUDA-graph effective tokens**: blends active tokens $M$ (padding-masked MoE)
  with padded CUDA-graph tokens $M_{\text{cg}}$ (dense GEMMs + AllReduce):
  $M_{\text{eff}} = 0.75\,M + 0.25\,M_{\text{cg}}$.
- **Unified live hardware scale (`_live_scale`)**: every valid step updates
  its `(regime, B, M)` EMA cell (`local_gamma = 0.92`) with Huber relative-error
  clipping (`huber_delta = 0.25`, bypassed during the first 16 cold-start steps
  for fast host adaptation) and age decay (`age_gamma = 0.996`). Every 4
  observations, `_refit_global()` computes one shared `_live_scale` across FULL,
  PIECEWISE, and `K = 0` and solves exact 4-variable active-set NNLS
  (`_solve_nnls_4`, $\theta_0 > 0.5$, $\theta_{1..3} \ge 0$) with a weak Ridge
  prior derived from the topology table (`COST_MS_TP4`, `COST_MS_DP3_EP6`,
  `COST_MS_FUSED`, or `COST_MS_BASE`).

### Level 2: Per-Concurrency Anchoring & Monotone Bounds

In `costs(c)`:
1. Blends the rescaled static prior with the live physical model:
   $g_k = 0.85 \cdot (\text{prior}(c, k) \cdot \text{scale}) + 0.15 \cdot T_{\text{phys}}(c, c(k+1))$.
2. Computes a bounded per-regime local anchor (`full` vs `pw`, clamped to
   `[0.88, 1.15]`) from fresh direct cell observations at concurrency $c$, so
   high-$c$ traffic or PIECEWISE cells never distort `c=1` or `c=8` FULL curves.
3. Projects adjacent same-regime step ratios onto provable monotone bounds
   `_MIN_STEP_RATIO = (1.025, 1.020, 1.020, 1.015)` and
   `_MAX_STEP_RATIO = (1.380, 1.240, 1.160, 1.110)` — guaranteeing trim
   eligibility under 0% acceptance and `[5, 1, 5]` recovery convergence under
   any online trajectory.

---

## 4. Graph-Aware In-Graph Clamping (`CapturedGraphIndex`)

Falling out of captured CUDA graphs hits an ~95–101 ms Python eager dispatch
floor across 43 layers. `CapturedGraphIndex.from_vllm_config()` mirrors the
exact set of captured FULL (`decode_cudagraph_capture_request_sizes` +
`VLLM_DSV41_SUBWIDTH_GRAPHS`), mixed-spec, and PIECEWISE graphs (using
`min(max_cudagraph_capture_size, max_decode_cudagraph_capture_tokens)` so
scheduler and runner limits never disagree):

- **Hard candidate restriction (`allowed_ks(c, allow_k0)`)**: restricts `Policy`
  and `FixedHistoryPolicy` strictly to widths captured in graph for concurrency
  $c$. For example, on `4D` (`compose.pd.yml`, `max=64`):
  - `c=1..10`: `K ∈ {0..5}`
  - `c=11..12`: `K ∈ {0..4}`
  - `c=13..16`: `K ∈ {0..3}`
  - `c=17..20`: `K ∈ {0..2}`
  - `c=21..32`: `K ∈ {0..1}`
  - `c=33..64`: `K = 0` only
- **Full-path clamping**: `FixedHistoryPolicy` enforces `_clamp_in_graph()`
  across `choose()`, `retained_limits()` (used on mixed prefill+decode steps
  and non-decision steps), and `fail()` (fail-closed exception fallback), plus
  triggers immediate re-selection if a sudden concurrency surge pushes a
  request's retained `k` out of graph.

---

## 5. Decision Dynamics, Hysteresis, `K=0` Bypass & Batch Cap

1. **Minimum-Regret Initial Width (`choose_initial_k`)**:
   - If the widest allowed $k$ is inside a FULL graph, starts there so all draft
     positions are observed in 1 cheap FULL step (zero ramp-up loss on
     `code`/`counting`).
   - Otherwise picks the neutral-prior (`p0 = 0.65`) throughput-optimal FULL
     width (avoiding an expensive PIECEWISE `K=5` first step for `prose`).
   - If the majority of running requests in a cohort (`>= 4`) are already at
     `K = 0`, newly admitted requests join at `K = 0` immediately to avoid
     breaking an all-`K=0` step.
2. **Asymmetric Hysteresis & Recovery**:
   - First trim from untrimmed state requires beating current score by `> 2%`
     and picks the widest candidate within `0.5%` of peak.
   - Once trimmed, downward switches require `> 2% + gate`, upward switches
     require `> 3% + gate` (paired-prefix uncertainty gate) and advance
     gradually (`next_up`) unless jumping over a non-convex FULL→PIECEWISE
     valley.
3. **`K = 0` Dynamic Bypass (`VLLM_DSV41_ALLOW_K0=1`)**:
   - Evaluates `score0 = 1.0 / cost0(c)` using `COST0_MS_TP4` /
     `COST0_MS_DP3_EP6` rescaled by `_live_scale` and blended with direct
     `(c, c)` cell observations.
   - Enters `K = 0` when `score0` beats every `K >= 1` score by `> 2%` (after
     minimum evidence `risk[0] >= 1.0` at `c >= 32`, `2.0` at `c < 32`).
   - **All-`K=0` fast path**: skips per-request Python policy evaluation on
     steady-state all-`K=0` steps (saving `~0.8 ms/step` at high concurrency).
   - **Periodic probe (`VLLM_DSV41_K0_PROBE_INTERVAL=512`)**: after 512
     consecutive all-`K=0` steps at the same concurrency, decays stale history
     and probes `K = 1` (if captured in FULL) so content transitions from
     `prose` → `code` recover automatically.
4. **Batch-Level Cap (`VLLM_DSV41_BATCH_CAP=1`) & Optional Uniform Cohort (`VLLM_DSV41_COHORT_UNIFORM_K`)**:
   - Because all requests in a step synchronize on the batch's shared wall time
     `predict_batch_ms(B, ks)`, `BATCH_CAP` checks whether capping the batch's
     maximum $k$ increases total batch throughput $\sum_i E_i[k_i] / T_{\text{batch}}(B, \mathbf{k})$.
   - `VLLM_DSV41_COHORT_UNIFORM_K=1` (optional) aligns all requests in a step
     to the cohort's median width.

---

## 6. Feedback Filtering, Verification Correctness & PP6 Cohort Scheduling

- **Clean Feedback Filtering (`FixedHistoryPolicy.observe`)**: per-request
  state is generation-pinned. Transition steps, prefill/mixed steps, load-epoch
  changes, invalid timing, and terminal steps do not train measured timing
  (CPU-visible recurrence includes scheduler/pipeline cadence, not raw GPU
  kernel time).
- **Exact Greedy Equivalence**: TP-local speculative verification
  (`tp_greedy_*` in `native/dsv41_r2`) verifies drafted tokens against the
  target model's exact argmax across TP vocabulary shards without altering the
  greedy token distribution.
- **PP6 Cohort Balancing (`VLLM_PP_DECODE_COHORT_BALANCE`)**: retained on the
  `vllm` branch for 6× CMP 170HX `PP=6` deployments (`compose.pp6.yml`),
  balancing active decode micro-batches evenly across pipeline stages to avoid
  cohort bubbles.

---

## 7. Key Environment Variables

| Variable | Default / `compose.pd.yml` 4D | Purpose |
|---|---|---|
| `VLLM_DSV41_ONLINE_COST_MODEL` | `1` | Enables `OnlineCostModel` live step-latency adaptation |
| `VLLM_DSV41_COST_MS_FUSED` | `tp4` (`dp3_ep6` on 6D) | Selects static prior curve (`0`=base, `1`=tep4_fused, `tp4`, `dp3_ep6`) |
| `VLLM_DSV41_ALLOW_K0` | `1` (on `tp4`/`dp3_ep6`) | Enables dynamic `K=0` DSpark bypass |
| `VLLM_DSV41_K0_PROBE_INTERVAL` | `512` | Consecutive all-`K=0` steps before probing `K=1` |
| `VLLM_DSV41_BATCH_CAP` | `1` | Enables batch-level max-$k$ throughput cap |
| `VLLM_DSV41_COHORT_UNIFORM_K` | `0` | Forces median uniform $k$ across a decode cohort when `1` |
| `VLLM_DSV41_MIN_K` | unset | Optional hard floor on adaptive $k \in [0, 5]$ |
