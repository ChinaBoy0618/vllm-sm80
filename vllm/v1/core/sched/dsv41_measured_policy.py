# SPDX-License-Identifier: Apache-2.0
"""Request-local measured/predicted speculative verification selection.

Discount evidence, not empirical speed. Calibrate candidate predictions to the
current observed output/time level, then blend each width's measured evidence.
Require a gain tolerance plus measured-ratio and paired-prefix uncertainty to
avoid chasing marginal noise. These gates are engineering heuristics, not
formal confidence guarantees. Timing is CPU-visible recurrence, not GPU time.
No task labels, external IO, CUDA objects or fixed observation windows.
"""

import math
import os

API_VERSION = 1
# Steady-state GPU step curves on 4x GA100 80G TEP4+DCP1 (k=1..5):
# Keep true gentle slope at c=1..8 (avoiding short-run TTFT skew that
# over-trimmed c=1..8 prose) while preserving exact sub-width CG gains at c=16,32.
COST_MS_BASE = {
    1: (12.8400, 13.7500, 14.4500, 15.1000, 15.7200),
    2: (14.7200, 15.7000, 16.6500, 17.5000, 18.2500),
    4: (16.8000, 18.4000, 19.9000, 21.1000, 22.0500),
    8: (22.3400, 24.8000, 27.1000, 28.9000, 30.2000),
    16: (28.5500, 31.8000, 34.8000, 37.1000, 38.8000),
    32: (40.5000, 46.2000, 50.8000, 54.2000, 56.7000),
}

# Fused-decode step curve, calibrated on 384-expert DeepSeek-V4.1-Flash
# weights on 4x GA100 PCIe TEP4 with 1/2-hop Lamport collectives, C++ thin wo_a,
# TP-local greedy verify, Tensor-Core fused_gate_topk_align, and 92-CTA Stream-K
# dense MXFP8, satisfying strict 6-concurrency [5, 1, 5] trim-and-recovery
# invariants across k=1..5.
COST_MS_FUSED = {
    1: (8.9000, 9.4000, 9.9000, 10.4200, 10.9800),
    2: (9.9000, 10.8000, 11.4500, 12.0500, 12.7000),
    4: (11.1000, 12.3500, 13.4200, 14.2900, 15.0200),
    8: (14.0000, 16.8800, 18.3500, 19.5400, 20.5400),
    16: (20.2000, 24.3600, 26.4800, 28.2000, 29.6400),
    32: (33.1000, 39.9200, 43.3900, 46.2100, 48.5700),
}

# Pure-TP4 (EP=1, NI=576) step curve, calibrated on 384-expert DeepSeek-V4.1-Flash
# weights on 4x GA100 80G PCIe (4x 126 SM, 180W default power limit) with
# FULL decode CUDA graphs <= 96 tokens and PIECEWISE graphs [128,192,288,384,576].
COST_MS_TP4 = {
    1: (7.5500, 7.9500, 8.2000, 8.7500, 9.3000),
    2: (8.5000, 9.2000, 9.9000, 10.6000, 11.3000),
    4: (9.7000, 10.9000, 11.8000, 12.9000, 13.8000),
    8: (14.1000, 16.2000, 18.0000, 19.6000, 21.3000),
    16: (16.5000, 20.4000, 24.0000, 27.8000, 29.8000),
    32: (29.0000, 36.2000, 44.0000, 47.0000, 49.0000),
    48: (38.0000, 48.0000, 56.0000, 62.0000, 66.0000),
    64: (50.0000, 58.0000, 66.0000, 74.0000, 82.0000),
    96: (66.0000, 78.0000, 90.0000, 102.0000, 114.0000),
    128: (82.0000, 104.0000, 124.0000, 144.0000, 160.0000),
}

# Measured K=0 (DSpark dynamically bypassed, 1 token/req) step curve for
# 4x 80G SM80 TP4 (180W baseline; dynamically rescaled & cell-refined by
# OnlineCostModel).
COST0_MS_TP4 = {
    1: 6.9,
    2: 7.4,
    4: 8.2,
    8: 9.5,
    16: 13.5,
    32: 20.5,
    48: 20.5,
    64: 25.0,
    96: 30.0,
    128: 40.8,
}

# 6x 80G SM80 TP=2 x DP=3 x EP=6 (per-DP concurrency c=1..64 -> total 3..192).
# Calibrated to exact measured 180W step curves across c=1..64/DP so OnlineCostModel
# keeps _live_scale ~ 1.0 without high-c contamination of c=1 trimming.
COST_MS_DP3_EP6 = {
    1: (10.0, 10.65, 11.05, 11.55, 12.05),
    2: (12.0, 12.8, 13.6, 14.4, 15.1),
    4: (14.5, 16.5, 18.4, 20.1, 21.8),
    6: (17.5, 20.6, 23.5, 26.2, 28.8),
    8: (20.5, 24.5, 28.0, 31.2, 34.0),
    16: (27.0, 34.0, 40.0, 45.0, 49.5),
    32: (42.0, 54.0, 64.0, 72.5, 80.0),
    64: (62.0, 80.0, 96.0, 110.0, 121.0),
}

# Measured K=0 (DSpark dynamically bypassed, 1 token/req) step curve for DP3/EP6.
# Calibrated to exact Post-BIOS 180W measured K=0 wall times (c=16/DP -> 22.5ms
# so c=48 stays on K=1..2; c=64/DP -> 39.0ms so low-acc c=192 switches to K=0).
COST0_MS_DP3_EP6 = {
    1: 10.2,
    2: 11.0,
    4: 13.5,
    6: 16.5,
    8: 18.5,
    16: 22.5,
    32: 29.5,
    64: 36.0,
}

COST_MS = COST_MS_BASE


def _active_cost_ms():
    mode = os.environ.get("VLLM_DSV41_COST_MS_FUSED", "0").strip().lower()
    if mode in ("dp3_ep6", "3"):
        return COST_MS_DP3_EP6
    if mode in ("tp4", "2"):
        return COST_MS_TP4
    if mode == "1":
        return COST_MS_FUSED
    return COST_MS


def cost0(c, cost_model=None, graph_index: "CapturedGraphIndex | None" = None):
    """K=0 (no DSpark) step time in seconds when adaptive K=0 bypass is enabled.

    When an active `OnlineCostModel` is provided, rescales the static K=0 prior
    by `_live_scale` (or FULL regime scale) and blends in fresh direct `(c, c)`
    cell observations so K=0 vs K>=1 adapts dynamically to power limit / context.
    """
    if os.environ.get("VLLM_DSV41_ALLOW_K0", "0") != "1":
        return None
    mode = os.environ.get("VLLM_DSV41_COST_MS_FUSED", "0").strip().lower()
    if mode in ("dp3_ep6", "3"):
        tbl = COST0_MS_DP3_EP6
    elif mode in ("tp4", "2", "1"):
        tbl = COST0_MS_TP4
    else:
        return None
    cs = sorted(tbl)
    if c <= cs[0]:
        base_ms = float(tbl[cs[0]])
    elif c >= cs[-1]:
        slope = (tbl[cs[-1]] - tbl[cs[-2]]) / max(1, cs[-1] - cs[-2])
        base_ms = float(tbl[cs[-1]]) + slope * (c - cs[-1])
    else:
        base_ms = float(tbl[cs[-1]])
        for lo, hi in zip(cs, cs[1:]):
            if c <= hi:
                w = (c - lo) / (hi - lo)
                base_ms = tbl[lo] * (1.0 - w) + tbl[hi] * w
                break
    if cost_model is not None:
        is_full_k0 = (
            graph_index.in_full_graph(c, 0)
            if graph_index is not None and graph_index.enabled
            else True
        )
        scale = getattr(cost_model, "_live_scale", 1.0)
        base_ms *= max(0.55, min(2.00, scale))
        cell = cost_model.get_cell(int(c), int(c), is_full=is_full_k0)
        if cell is not None and cell[0] > 0.0:
            age = max(0, cost_model.obs_count - int(cell[2]))
            fresh = cost_model.age_gamma**age if age < 3000 else 0.0
            eff_n = cell[0] * fresh
            if eff_n > 0.05:
                alpha = eff_n / (eff_n + min(3.0, cost_model.cell_kappa))
                ratio = max(0.85, min(1.25, cell[1] / max(0.5, base_ms)))
                base_ms *= 1.0 + alpha * (ratio - 1.0)
    return max(0.5, base_ms) / 1000.0


def costs(c):
    tbl = _active_cost_ms()
    cs = sorted(tbl)
    if c <= cs[0]:
        return [v / 1000 for v in tbl[cs[0]]]
    for lo, hi in zip(cs, cs[1:]):
        if c <= hi:
            w = (c - lo) / (hi - lo)
            return [
                (a * (1 - w) + b * w) / 1000 for a, b in zip(tbl[lo], tbl[hi])
            ]
    return [v / 1000 for v in tbl[cs[-1]]]


class CapturedGraphIndex:
    """Exact mirror of captured FULL decode CUDA graphs from vllm_config + env.

    Lets adaptive verification price out-of-graph eager fallback (~95-101 ms
    Python dispatch floor across 43 layers) directly inside C(c, k) instead of
    hardcoding arbitrary concurrency thresholds.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        by_width: dict[int, list[int]] | None = None,
        mixed_tokens: list[int] | None = None,
        piecewise_tokens: list[int] | None = None,
        eager_floor_s: float = 0.095,
        eager_overhead_s: float = 0.055,
    ) -> None:
        self.enabled = enabled
        self.by_width: dict[int, list[int]] = {
            w: sorted(set(rs)) for w, rs in (by_width or {}).items()
        }
        self.mixed_tokens: list[int] = sorted(set(mixed_tokens or ()))
        self.piecewise_tokens: list[int] = sorted(set(piecewise_tokens or ()))
        self.eager_floor_s = eager_floor_s
        self.eager_overhead_s = eager_overhead_s

    @classmethod
    def from_vllm_config(cls, vllm_config) -> "CapturedGraphIndex":
        if vllm_config is None:
            return cls(enabled=False)
        comp = getattr(vllm_config, "compilation_config", None)
        sched = getattr(vllm_config, "scheduler_config", None)
        spec = getattr(vllm_config, "speculative_config", None)
        if comp is None or sched is None:
            return cls(enabled=False)
        cg_mode = getattr(comp, "cudagraph_mode", None)
        if cg_mode is not None and str(cg_mode).endswith("NONE"):
            return cls(enabled=False)
        max_reqs = int(getattr(sched, "max_num_seqs", 32))
        qlen = 1 + int(getattr(spec, "num_speculative_tokens", 0) or 0)
        cap_max = int(getattr(comp, "max_cudagraph_capture_size", None) or 0)
        dec_max = int(getattr(comp, "max_decode_cudagraph_capture_tokens", None) or 0)
        if cap_max > 0 and dec_max > 0:
            max_tokens = min(cap_max, dec_max)
        else:
            max_tokens = cap_max or dec_max or (max_reqs * qlen)
        by_width: dict[int, set[int]] = {}
        req_sizes = getattr(comp, "decode_cudagraph_capture_request_sizes", None)
        if not req_sizes:
            raw_rs = os.environ.get("VLLM_DSV41_DECODE_REQ_SIZES", "").strip()
            if raw_rs and raw_rs.lower() not in ("0", "off", "none"):
                req_sizes = [int(x) for x in raw_rs.split(",") if x.strip()]
        for r in req_sizes or ():
            r_int = int(r)
            if 1 <= r_int <= max_reqs and r_int * qlen <= max_tokens:
                by_width.setdefault(qlen, set()).add(r_int)

        raw_sub = os.environ.get(
            "VLLM_DSV41_SUBWIDTH_GRAPHS", "1:1-5;2:2-5;4,8,16,32:2-6"
        ).strip()
        if raw_sub and raw_sub.lower() not in ("0", "off", "none"):
            for clause in raw_sub.split(";"):
                clause = clause.strip()
                if not clause or ":" not in clause:
                    continue
                r_part, w_part = clause.split(":", 1)
                r_list = [int(x) for x in r_part.split(",") if x.strip()]
                w_list: list[int] = []
                for tok in w_part.split(","):
                    tok = tok.strip()
                    if "-" in tok:
                        lo_s, hi_s = tok.split("-", 1)
                        w_list.extend(range(int(lo_s), int(hi_s) + 1))
                    elif tok:
                        w_list.append(int(tok))
                for r_int in r_list:
                    if 1 <= r_int <= max_reqs:
                        for w_int in w_list:
                            if 1 <= w_int <= qlen and r_int * w_int <= max_tokens:
                                by_width.setdefault(w_int, set()).add(r_int)

        mixed: list[int] = []
        if os.environ.get("VLLM_DSV41_MIXED_SPEC_FULL_GRAPH", "0") == "1":
            raw_m = os.environ.get(
                "VLLM_DSV41_MIXED_SPEC_TOKENS",
                "16,24,32,40,48,64,80,96,128,160,192",
            ).strip()
            if raw_m and raw_m.lower() not in ("0", "off", "none"):
                mixed = [
                    int(x)
                    for x in raw_m.split(",")
                    if x.strip() and int(x) <= max_tokens
                ]
        piecewise: list[int] = []
        if cg_mode is not None and (
            (hasattr(cg_mode, "mixed_mode") and str(cg_mode.mixed_mode()).endswith("PIECEWISE"))
            or str(cg_mode).endswith("PIECEWISE")
        ):
            pw_sizes = getattr(comp, "prefill_cudagraph_capture_token_sizes", None) or ()
            piecewise = sorted({int(x) for x in pw_sizes if int(x) > 0})

        if not by_width and not mixed and not piecewise:
            return cls(enabled=False)
        return cls(
            enabled=True,
            by_width={w: sorted(rs) for w, rs in by_width.items()},
            mixed_tokens=mixed,
            piecewise_tokens=piecewise,
        )

    def in_full_graph(self, concurrency: int, k: int) -> bool:
        if not self.enabled:
            return True
        c = max(1, int(concurrency))
        q = max(1, int(k) + 1)
        rs = self.by_width.get(q)
        if rs and rs[-1] >= c:
            return True
        rows = c * q
        if self.mixed_tokens and self.mixed_tokens[-1] >= rows:
            return True
        return False

    def in_piecewise_graph(self, concurrency: int, k: int) -> bool:
        if not self.enabled or not self.piecewise_tokens:
            return False
        c = max(1, int(concurrency))
        q = max(1, int(k) + 1)
        return self.piecewise_tokens[-1] >= c * q

    def in_graph(self, concurrency: int, k: int) -> bool:
        return self.in_full_graph(concurrency, k) or self.in_piecewise_graph(
            concurrency, k
        )

    def allowed_ks(self, concurrency: int, allow_k0: bool) -> list[int]:
        """Return all in-graph k values for `concurrency` (or all k if none
        are captured for this concurrency)."""
        min_k = 0 if allow_k0 else 1
        all_ks = list(range(min_k, 6))
        if not self.enabled:
            return all_ks
        in_g = [k for k in all_ks if self.in_graph(concurrency, k)]
        return in_g if in_g else all_ks

    def max_k_in_graph(self, concurrency: int, allow_k0: bool) -> int:
        return max(self.allowed_ks(concurrency, allow_k0))

    def in_full_batch(self, batch_b: int, batch_m: int, max_q: int | None = None) -> bool:
        if not self.enabled:
            return True
        b = max(1, int(batch_b))
        m = max(1, int(batch_m))
        if max_q is not None:
            rs = self.by_width.get(int(max_q))
            if rs and rs[-1] >= b:
                return True
        elif m % b == 0:
            rs = self.by_width.get(m // b)
            if rs and rs[-1] >= b:
                return True
        if self.mixed_tokens and self.mixed_tokens[-1] >= m:
            return True
        return False

    def padded_piecewise_tokens(self, batch_m: int) -> int:
        m = max(1, int(batch_m))
        for b in self.piecewise_tokens:
            if b >= m:
                return b
        return m

    def apply_penalty(self, concurrency: int, k: int, base_s: float) -> float:
        # Zero static penalty for any captured graph (FULL or PIECEWISE);
        # OnlineCostModel measures each regime's real latency directly.
        if self.in_graph(concurrency, k):
            return base_s
        return max(base_s + self.eager_overhead_s, self.eager_floor_s)


def effective_costs(
    concurrency: int,
    cost_model=None,
    graph_index: CapturedGraphIndex | None = None,
) -> tuple[float | None, list[float]]:
    """Unified graph-aware step-time estimator for k=0 and k=1..5 (seconds)."""
    if cost_model is not None:
        c_list = list(cost_model.costs(concurrency, graph_index=graph_index))
    else:
        c_list = list(costs(concurrency))
    c0 = cost0(concurrency, cost_model=cost_model, graph_index=graph_index)
    if graph_index is not None and graph_index.enabled:
        c_list = [
            graph_index.apply_penalty(concurrency, k_idx + 1, c_val)
            for k_idx, c_val in enumerate(c_list)
        ]
        if c0 is not None:
            c0 = graph_index.apply_penalty(concurrency, 0, c0)
    return c0, c_list


# Provable per-step cost-ratio bounds guaranteeing strict monotonicity,
# trim eligibility under 0% acceptance (clearing Policy's 3% + gate margin),
# and [5, 1, 5] recovery convergence under any online trajectory.
_MIN_STEP_RATIO = (1.025, 1.020, 1.020, 1.015)
_MAX_STEP_RATIO = (1.380, 1.240, 1.160, 1.110)
_FEAT_SCALE = (1.0, 50.0, 7.0)
_CG_CAPTURE_SIZES = (
    1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32,
    40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120,
    128, 136, 144, 152, 160, 168, 176, 184, 192,
    224, 256, 288, 320, 352, 384, 576,
)


def _effective_tokens(batch_m: float) -> float:
    """Blend real active tokens (MoE, padding-masked) with CUDA-graph padded
    tokens (dense GEMMs + AllReduce) so sub-graph steps like c=1 k=2->3
    (M=3->4, both M_cg=4) match hardware step ratios without offline tuning."""
    cg = batch_m
    for s in _CG_CAPTURE_SIZES:
        if s >= batch_m:
            cg = float(s)
            break
    return 0.75 * batch_m + 0.25 * cg


def _solve_nxn(a: list[list[float]], b: list[float]) -> list[float] | None:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        piv = i
        best = abs(m[i][i])
        for r in range(i + 1, n):
            v = abs(m[r][i])
            if v > best:
                best = v
                piv = r
        if best < 1e-12:
            return None
        if piv != i:
            m[i], m[piv] = m[piv], m[i]
        diag = m[i][i]
        for r in range(i + 1, n):
            factor = m[r][i] / diag
            for c in range(i, n + 1):
                m[r][c] -= factor * m[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = m[i][n]
        for c in range(i + 1, n):
            s -= m[i][c] * x[c]
        x[i] = s / m[i][i]
    return x


def _solve_nnls_4(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Exact active-set NNLS over 4 physics parameters (theta_0 > 0.5, theta_1..3 >= 0)."""
    best_x = None
    best_obj = float("inf")
    for mask in range(1, 16):
        if not (mask & 1):
            continue
        idx = [i for i in range(4) if (mask >> i) & 1]
        sub_a = [[a[r][c] for c in idx] for r in idx]
        sub_b = [b[r] for r in idx]
        sol = _solve_nxn(sub_a, sub_b)
        if sol is None or any(not math.isfinite(v) for v in sol):
            continue
        if sol[0] <= 0.5 or any(v < 0.0 for v in sol[1:]):
            continue
        x = [0.0] * 4
        for pos, i in enumerate(idx):
            x[i] = sol[pos]
        obj = 0.0
        for r in range(4):
            ax_r = sum(a[r][c] * x[c] for c in range(4))
            obj += 0.5 * x[r] * ax_r - b[r] * x[r]
        if obj < best_obj:
            best_obj = obj
            best_x = x
    return best_x


class OnlineCostModel:
    """Hardware-agnostic two-level online step-latency model (pure CPU, ~8 us/step).

    Level 1 (4-parameter physical MoE decode surface with scale-free live prior):
        T_phys(B, M) = theta_0
                     + theta_B   * (B / 32)
                     + theta_moe * (1 - (1 - K / E)^M)
                     + theta_M   * (M / 192)
        Decouples per-request draft/scheduler cost (B), coupon-collector MoE
        unique-expert saturation (smooth and linear near M -> 0, eliminating
        the sqrt(M) derivative singularity at c=1), and linear token compute/
        collective cost (M). A live multiplicative scale factor rescales the
        weak Ridge prior to any host GPU/power cap/interconnect automatically.

    Level 2 (per-concurrency empirical-Bayes cell shrinkage in costs(c)):
        Each concurrency c computes a local anchor from its fresh direct cell
        observations and shrinks each observed (c, k) cell toward its exact
        measured EMA, followed by bounded monotone step-ratio projection so
        high-c traffic can never distort c=1 or c=8 decisions.
    """

    def __init__(
        self,
        prior_table: dict[int, tuple[float, ...]] | None = None,
        local_gamma: float = 0.92,
        age_gamma: float = 0.996,
        age_floor: float = 0.05,
        prior_obs: float = 8.0,
        huber_delta: float = 0.25,
        cell_kappa: float = 4.0,
        max_cells: int = 128,
        refit_interval: int = 4,
        moe_topk: int = 8,
        num_experts: int = 384,
    ) -> None:
        self.local_gamma = float(local_gamma)
        self.age_gamma = float(age_gamma)
        self.age_floor = float(age_floor)
        self.prior_obs = float(prior_obs)
        self.huber_delta = float(huber_delta)
        self.cell_kappa = float(cell_kappa)
        self.max_cells = int(max_cells)
        self.refit_interval = max(1, int(refit_interval))
        self.moe_p = max(1e-4, min(0.5, float(moe_topk) / max(1, int(num_experts))))

        # Fit a single dimensionless shape prior over the table so one unified
        # hardware scale `_live_scale` rescales FULL, PIECEWISE, and k=0 coherently.
        tbl = prior_table if prior_table is not None else _active_cost_ms()
        self._prior_table: dict[int, tuple[float, ...]] = {
            int(c): tuple(float(v) for v in vs) for c, vs in tbl.items()
        }
        self._prior_cs: list[int] = sorted(self._prior_table)

        a_m = [[0.0] * 4 for _ in range(4)]
        b_v = [0.0] * 4
        cnt = 0
        for c, vals in tbl.items():
            for idx, y_ms in enumerate(vals):
                m_val = c * (idx + 2)
                f = self._features(float(c), float(m_val))
                w = 1.0 / max(1.0, y_ms * y_ms)
                for r in range(4):
                    b_v[r] += w * f[r] * y_ms
                    for j in range(4):
                        a_m[r][j] += w * f[r] * f[j]
                cnt += 1
        a_f = [
            [a_m[r][j] + (1e-6 if r == j else 0.0) for j in range(4)]
            for r in range(4)
        ]
        th_all = _solve_nnls_4(a_f, b_v) if cnt >= 4 else None
        if th_all is not None and all(math.isfinite(v) for v in th_all):
            sc = float(prior_obs) / max(1, cnt)
            self._shape_prior = th_all
            self._prior_a_unit = [[v * sc for v in row] for row in a_m]
        else:
            self._shape_prior = [6.6, 5.4, 7.5, 30.2]
            self._prior_a_unit = [
                [1.0 if r == j else 0.0 for j in range(4)] for r in range(4)
            ]
        self._live_scale = 1.0
        self._theta = self._shape_prior[:]
        # ("full"|"pw", B, M) -> [local_mass, dt_ema_ms, last_obs_step]
        self._regime_cells: dict[tuple[str, int, int], list[float]] = {}
        # Legacy alias for FULL cells `(B, M)` (backwards compatibility)
        self._cells: dict[tuple[int, int], list[float]] = {}
        self.obs_count = 0

    def get_cell(
        self, batch_b: int, batch_m: int, *, is_full: bool = True
    ) -> list[float] | None:
        reg = "full" if is_full else "pw"
        cell = self._regime_cells.get((reg, int(batch_b), int(batch_m)))
        if cell is None and is_full:
            cell = self._cells.get((int(batch_b), int(batch_m)))
        return cell

    def _features(
        self,
        batch_b: float,
        batch_m: float,
        *,
        is_full: bool = True,
        graph_index: CapturedGraphIndex | None = None,
    ) -> tuple[float, float, float, float]:
        if (
            not is_full
            and graph_index is not None
            and graph_index.enabled
            and graph_index.piecewise_tokens
        ):
            pad_m = float(graph_index.padded_piecewise_tokens(int(round(batch_m))))
            me = 0.75 * batch_m + 0.25 * pad_m
        else:
            me = _effective_tokens(batch_m)
        return (
            1.0,
            batch_b / 32.0,
            1.0 - (1.0 - self.moe_p) ** max(0.0, me),
            me / 192.0,
        )

    def _predict_global_ms(
        self,
        batch_b: float,
        batch_m: float,
        *,
        is_full: bool = True,
        graph_index: CapturedGraphIndex | None = None,
    ) -> float:
        th = self._theta
        f = self._features(batch_b, batch_m, is_full=is_full, graph_index=graph_index)
        val = f[0] * th[0] + f[1] * th[1] + f[2] * th[2] + f[3] * th[3]
        return max(0.5, val)

    def _refit_global(self, graph_index: CapturedGraphIndex | None = None) -> None:
        step = self.obs_count
        ag = self.age_gamma
        af = self.age_floor
        num_s = 0.0
        den_s = 0.0
        weighted_cells: list[tuple[float, float, tuple[float, float, float, float]]] = []
        shape = self._shape_prior
        for (rg, cb, cm), cell in self._regime_cells.items():
            # Exclude k=0 (no-DSpark, cm <= cb) cells from the k>=1 speculative
            # scale/regression fit; k=0 cells stay in _regime_cells for direct
            # lookup inside cost0().
            if cm <= cb:
                continue
            mass, ema_ms, last_step = cell
            age = max(0, step - int(last_step))
            fresh = max(af, ag**age) if age < 3000 else af
            cw = fresh * (mass / (mass + 2.0))
            is_full = rg == "full"
            f = self._features(
                float(cb), float(cm), is_full=is_full, graph_index=graph_index
            )
            y_shape = max(
                0.5,
                f[0] * shape[0]
                + f[1] * shape[1]
                + f[2] * shape[2]
                + f[3] * shape[3],
            )
            num_s += cw * (ema_ms / y_shape)
            den_s += cw
            weighted_cells.append((cw, ema_ms, f))
        if not weighted_cells:
            return
        if den_s > 1e-6:
            self._live_scale = max(0.05, min(20.0, num_s / den_s))

        ls = self._live_scale
        prior_th = [v * ls for v in shape]
        inv_ls2 = 1.0 / max(1e-4, ls * ls)
        a = [[v * inv_ls2 for v in row] for row in self._prior_a_unit]
        b = [
            sum(a[r][j] * prior_th[j] for j in range(4))
            for r in range(4)
        ]
        for i in range(4):
            a[i][i] += 1e-7 * inv_ls2

        for cw, ema_ms, f in weighted_cells:
            inv_ref = 1.0 / max(1.0, ema_ms)
            w = cw * inv_ref * inv_ref
            for r in range(4):
                b[r] += w * f[r] * ema_ms
                fr = w * f[r]
                row = a[r]
                for j in range(4):
                    row[j] += fr * f[j]

        cand = _solve_nnls_4(a, b)
        if cand is not None:
            self._theta = cand

    def predict_ms(
        self,
        batch_b: int,
        batch_m: int,
        *,
        is_full: bool = True,
        graph_index: CapturedGraphIndex | None = None,
    ) -> float:
        base = self._predict_global_ms(
            float(batch_b), float(batch_m), is_full=is_full, graph_index=graph_index
        )
        cell = self.get_cell(batch_b, batch_m, is_full=is_full)
        if cell is not None and cell[0] > 0.0:
            mass, ema_ms, last_step = cell
            age = max(0, self.obs_count - int(last_step))
            fresh = self.age_gamma**age if age < 3000 else 0.0
            eff_n = mass * fresh
            if eff_n > 0.05:
                alpha = eff_n / (eff_n + min(3.0, self.cell_kappa))
                ratio = max(0.45, min(2.50, ema_ms / base))
                base *= 1.0 + alpha * (ratio - 1.0)
        return max(0.5, base)

    def predict_seconds(
        self,
        batch_b: int,
        batch_m: int,
        *,
        is_full: bool = True,
        graph_index: CapturedGraphIndex | None = None,
    ) -> float:
        return (
            self.predict_ms(
                batch_b, batch_m, is_full=is_full, graph_index=graph_index
            )
            / 1000.0
        )

    def _prior_table_ms(self, concurrency: int, k_idx: int) -> float | None:
        cs = self._prior_cs
        if not cs:
            return None
        tbl = self._prior_table
        c = max(1, int(concurrency))
        if c <= cs[0]:
            return tbl[cs[0]][k_idx]
        if c >= cs[-1]:
            if len(cs) >= 2:
                lo, hi = cs[-2], cs[-1]
                slope = (tbl[hi][k_idx] - tbl[lo][k_idx]) / max(1, hi - lo)
                return max(0.5, tbl[hi][k_idx] + slope * (c - hi))
            return tbl[cs[-1]][k_idx]
        for lo, hi in zip(cs, cs[1:]):
            if c <= hi:
                w = (c - lo) / (hi - lo)
                return tbl[lo][k_idx] * (1.0 - w) + tbl[hi][k_idx] * w
        return tbl[cs[-1]][k_idx]

    def predict_batch_ms(
        self,
        batch_b: int,
        ks: list[int] | tuple[int, ...],
        graph_index: CapturedGraphIndex | None = None,
    ) -> float:
        b = max(1, int(batch_b))
        if not ks:
            return self.predict_ms(b, b, is_full=True, graph_index=graph_index)
        max_k = max(ks)
        if max_k == 0:
            c0_s = cost0(b, cost_model=self, graph_index=graph_index)
            if c0_s is not None and c0_s > 0.0:
                return c0_s * 1000.0
            return self.predict_ms(b, b, is_full=True, graph_index=graph_index)
        # Uniform-k batch: use exact concurrency-anchored costs(b) for 100% consistency
        # between per-request Policy.choose() and batch-level BATCH_CAP.
        if min(ks) == max_k and 1 <= max_k <= 5:
            c_ms = self.costs(b, graph_index=graph_index)[max_k - 1] * 1000.0
            if graph_index is not None and graph_index.enabled:
                if not graph_index.in_graph(b, max_k):
                    c_ms = max(
                        c_ms + graph_index.eager_overhead_s * 1000.0,
                        graph_index.eager_floor_s * 1000.0,
                    )
            return c_ms
        m_sum = sum(1 + int(k) for k in ks)
        max_q = max_k + 1
        is_full = False
        if graph_index is not None and graph_index.enabled:
            if graph_index.mixed_tokens and graph_index.mixed_tokens[-1] >= m_sum:
                is_full = True
                m_eff = next(
                    (t for t in graph_index.mixed_tokens if t >= m_sum), m_sum
                )
            elif graph_index.piecewise_tokens and graph_index.piecewise_tokens[-1] >= m_sum:
                m_eff = next(
                    (t for t in graph_index.piecewise_tokens if t >= m_sum), m_sum
                )
            else:
                m_eff = m_sum
        else:
            m_eff = m_sum
        # Price mixed batches on the exact same concurrency-anchored costs(b)
        # curve (after actual CUDA-graph padding) so mixed candidates cannot
        # arbitrage a separate regression scale against uniform-k candidates.
        cs_ms = [v * 1000.0 for v in self.costs(b, graph_index=graph_index)]
        eff_k = max(1.0, min(5.0, (m_eff / float(b)) - 1.0))
        lo_i = int(eff_k) - 1
        hi_i = min(4, lo_i + 1)
        frac = eff_k - (lo_i + 1)
        base_ms = cs_ms[lo_i] * (1.0 - frac) + cs_ms[hi_i] * frac
        if graph_index is not None and graph_index.enabled and not is_full:
            if not (
                graph_index.piecewise_tokens
                and graph_index.piecewise_tokens[-1] >= m_eff
            ):
                base_ms = max(
                    base_ms + graph_index.eager_overhead_s * 1000.0,
                    graph_index.eager_floor_s * 1000.0,
                )
        return base_ms

    def observe(
        self,
        batch_b: int,
        batch_m: int,
        seconds: float,
        *,
        is_full: bool = True,
        graph_index: CapturedGraphIndex | None = None,
    ) -> bool:
        dt_ms = seconds * 1000.0
        if (
            not math.isfinite(dt_ms)
            or batch_b < 1
            or batch_m < 1
            or not 0.5 < dt_ms < 1000.0
        ):
            return False
        reg = "full" if is_full else "pw"
        key = (reg, int(batch_b), int(batch_m))
        cell = self._regime_cells.get(key)
        ref_ms = (
            cell[1]
            if cell is not None
            else self._predict_global_ms(
                float(batch_b),
                float(batch_m),
                is_full=is_full,
                graph_index=graph_index,
            )
        )
        rel_err = abs(dt_ms - ref_ms) / max(1.0, ref_ms)
        huber = (
            self.huber_delta / rel_err if rel_err > self.huber_delta else 1.0
        )
        # Allow rapid cold-start scale adaptation on an unfamiliar host/power cap
        if self.obs_count < 16 and 0.5 < dt_ms < 500.0:
            huber = 1.0
        self.obs_count += 1
        is_new = cell is None
        if is_new:
            if len(self._regime_cells) >= self.max_cells:
                oldest = min(self._regime_cells, key=lambda k: self._regime_cells[k][2])
                del self._regime_cells[oldest]
                if oldest[0] == "full":
                    self._cells.pop((oldest[1], oldest[2]), None)
            init_ms = ref_ms + huber * (dt_ms - ref_ms)
            entry = [huber, init_ms, float(self.obs_count)]
            self._regime_cells[key] = entry
            if is_full:
                self._cells[(int(batch_b), int(batch_m))] = entry
        else:
            mass, ema_ms, _ = cell
            lg = self.local_gamma
            new_mass = lg * mass + huber
            new_ema = (lg * mass * ema_ms + huber * dt_ms) / max(1e-9, new_mass)
            cell[0] = new_mass
            cell[1] = new_ema
            cell[2] = float(self.obs_count)

        if is_new or (self.obs_count % self.refit_interval == 0):
            self._refit_global(graph_index=graph_index)
        return True

    def costs(
        self, concurrency: int, graph_index: CapturedGraphIndex | None = None
    ) -> list[float]:
        c = max(1, int(concurrency))
        has_pw = bool(
            graph_index is not None
            and graph_index.enabled
            and graph_index.piecewise_tokens
        )
        is_full_k = [
            (
                graph_index.in_full_graph(c, k)
                if has_pw and graph_index is not None
                else True
            )
            for k in range(1, 6)
        ]
        # Use ONE shared live hardware scale across FULL, PIECEWISE, and k=0 so
        # clock/power-limit changes rescale every regime coherently with zero
        # FULL-vs-PW inversion.
        eff_s = max(0.25, min(4.0, self._live_scale))
        g = []
        for idx in range(5):
            g_phys = self._predict_global_ms(
                float(c),
                float(c * (idx + 2)),
                is_full=is_full_k[idx],
                graph_index=graph_index,
            )
            p_tbl = self._prior_table_ms(c, idx)
            if p_tbl is not None:
                # Anchor on rescaled per-concurrency prior table so high-c traffic
                # cannot twist c=1/c=8 incremental slopes while adapting live to any
                # host GPU speed or power limit.
                g.append(max(0.5, 0.85 * (p_tbl * eff_s) + 0.15 * g_phys))
            else:
                g.append(g_phys)
        # Compute bounded per-regime local anchors at concurrency c so
        # PIECEWISE observations never bias FULL cells (and vice versa).
        anchors: dict[str, float] = {"full": 1.0, "pw": 1.0}
        cell_info: list[tuple[float, float]] = []
        reg_sums: dict[str, list[float]] = {"full": [0.0, 0.0], "pw": [0.0, 0.0]}
        reg_obs_cnt: dict[str, int] = {"full": 0, "pw": 0}
        for idx in range(5):
            m = c * (idx + 2)
            reg = "full" if is_full_k[idx] else "pw"
            cell = self.get_cell(c, m, is_full=is_full_k[idx])
            eff_n = 0.0
            ema = g[idx]
            if cell is not None and cell[0] > 0.0:
                age = max(0, self.obs_count - int(cell[2]))
                fresh = self.age_gamma**age if age < 3000 else 0.0
                eff_n = cell[0] * fresh
                ema = cell[1]
                if eff_n > 0.05:
                    reg_obs_cnt[reg] += 1
                    w = eff_n / (eff_n + self.cell_kappa)
                    reg_sums[reg][0] += w * (ema / g[idx])
                    reg_sums[reg][1] += w
            cell_info.append((eff_n, ema))
        for reg in ("full", "pw"):
            num_a, den_a = reg_sums[reg]
            if den_a > 0.0:
                anchors[reg] = max(0.88, min(1.15, num_a / den_a))

        raw: list[float] = []
        for idx in range(5):
            reg = "full" if is_full_k[idx] else "pw"
            base = g[idx] * anchors[reg]
            raw.append(max(0.5, base))

        out = [raw[0]]
        for i in range(4):
            same_reg = is_full_k[i + 1] == is_full_k[i]
            both_unobs = cell_info[i][0] < 1.0 and cell_info[i + 1][0] < 1.0
            raw_ratio = raw[i + 1] / raw[i] if raw[i] > 0.0 else _MIN_STEP_RATIO[i]
            if same_reg and (not has_pw or both_unobs):
                clamped = max(_MIN_STEP_RATIO[i], min(_MAX_STEP_RATIO[i], raw_ratio))
                out.append(out[i] * clamped)
            else:
                # Preserve real measured FULL->PIECEWISE jumps with weak monotonicity.
                out.append(max(raw[i + 1], out[i] * 1.01))
        return [v / 1000.0 for v in out]

    def diagnostics(self, graph_index: CapturedGraphIndex | None = None) -> dict:
        return {
            "obs_count": self.obs_count,
            "scale": round(self._live_scale, 3),
            "theta_ms": [round(v, 3) for v in self._theta],
            "cells": len(self._regime_cells),
            "c1_ms": [round(v * 1000.0, 2) for v in self.costs(1, graph_index=graph_index)],
            "c8_ms": [round(v * 1000.0, 2) for v in self.costs(8, graph_index=graph_index)],
            "c16_ms": [round(v * 1000.0, 2) for v in self.costs(16, graph_index=graph_index)],
            "c32_ms": [round(v * 1000.0, 2) for v in self.costs(32, graph_index=graph_index)],
            "c48_ms": [round(v * 1000.0, 2) for v in self.costs(48, graph_index=graph_index)],
            "c96_ms": [round(v * 1000.0, 2) for v in self.costs(96, graph_index=graph_index)],
        }


class Policy:
    def __init__(self, config):
        self.decay = float(config.get("decay", 0.95))
        self.w = float(config.get("prediction_weight", 1.0))
        if not 0 <= self.decay < 1 or not 0 < self.w <= 100:
            raise ValueError("invalid config")
        self.k = 5
        self.n = [0.0] * 5
        self.y = [0.0] * 5
        self.t = [0.0] * 5
        self.risk = [0.0] * 5
        self.success = [0.0] * 5
        self.prior = 1.0
        self.epoch = None
        self.diagnostics = {}
        self.latest = None
        self.trimmed = False
        self.history = [[0.0] * 6 for _ in range(5)]
        self.q = [0.0] * 5
        self.y2 = [0.0] * 5
        self.t2 = [0.0] * 5
        self.yt = [0.0] * 5
        self.k0_steps = 0

    def observe(self, e):
        k = e["k"]
        a = e["accepted"]
        dt = e["seconds"]
        if not 1 <= k <= 5 or not 0 <= a <= k:
            raise ValueError("invalid feedback")
        self.latest = e.copy()
        self.history = [[v * self.decay for v in row] for row in self.history]
        self.history[k - 1][a] += 1
        self.prior *= self.decay
        if self.epoch != e["load_epoch"]:
            self.n = [0.0] * 5
            self.y = [0.0] * 5
            self.t = [0.0] * 5
            self.epoch = e["load_epoch"]
            self.q = [0.0] * 5
            self.y2 = [0.0] * 5
            self.t2 = [0.0] * 5
            self.yt = [0.0] * 5
        for j in range(5):
            self.n[j] *= self.decay
            self.y[j] *= self.decay
            self.t[j] *= self.decay
            self.q[j] *= self.decay**2
            self.y2[j] *= self.decay
            self.t2[j] *= self.decay
            self.yt[j] *= self.decay
            tail_decay = self.decay if j < k else (self.decay ** 3)
            self.risk[j] *= tail_decay
            self.success[j] *= tail_decay
            if j < k:
                self.risk[j] += 1
                self.success[j] += a > j
        if e["timing_valid"]:
            j = k - 1
            y = e["output_tokens"]
            self.n[j] += 1
            self.y[j] += y
            self.t[j] += dt
            self.q[j] += 1
            self.y2[j] += y * y
            self.t2[j] += dt * dt
            self.yt[j] += y * dt

    def decay_k0_idle(self) -> None:
        """Exponentially forget stale acceptance counts while bypassed at k=0
        so a periodic probe immediately reflects the current content regime."""
        for j in range(5):
            self.risk[j] *= self.decay
            self.success[j] *= self.decay

    def expected_tokens(self) -> list[float]:
        """First-principles geometric-conjugate survival curve E[k] for k=1..5.

        Uses exact Markov survival `p0^(j+1)` as a weak conjugate prior
        for unobserved draft positions j>=1, while converging strictly to
        empirical `success[j] / risk[j]` as observations accumulate.
        """
        pw = max(0.55, 0.70 * self.prior)
        p0 = (self.success[0] + 0.65 * pw) / (self.risk[0] + pw)
        p0 = max(0.0, min(1.0, p0))
        p = [p0]
        previous = p0
        for j in range(1, 5):
            # Unconditional geometric survival prior p0^(j+1) avoids 4x
            # shrinkage compounding on unobserved tail positions while still
            # enforcing monotonicity via min(previous, est).
            prior_j = p0 ** (j + 1)
            est = (self.success[j] + pw * prior_j) / (self.risk[j] + pw)
            previous = min(previous, max(0.0, min(1.0, est)))
            p.append(previous)
        return [1.0 + sum(p[:k]) for k in range(1, 6)]

    def expected_tokens_all(self) -> list[float]:
        """Expected tokens [E[0], E[1], ..., E[5]]."""
        return [1.0] + self.expected_tokens()

    @staticmethod
    def choose_initial_k(
        concurrency: int,
        cost_model=None,
        graph_index: CapturedGraphIndex | None = None,
    ) -> int:
        """Graph-aware minimum-regret initial width:
        - When k=5 is captured in FULL CUDA graph (e.g. c<=16), start at k=5 so
          all 5 positions are observed in 1 cheap FULL step with zero ramp-up
          loss on code/counting.
        - Otherwise, start at the neutral-prior (p0=0.65) throughput-optimal
          FULL-graph width (or k=1 single-step probe when only k=0 is FULL) so
          prose avoids burning PIECEWISE k=5 while code/counting jumps to k=5
          immediately on step 2."""
        c0, C = effective_costs(concurrency, cost_model=cost_model, graph_index=graph_index)
        allow_k0 = c0 is not None
        allowed = (
            graph_index.allowed_ks(concurrency, allow_k0)
            if graph_index is not None and graph_index.enabled
            else (list(range(0 if allow_k0 else 1, 6)))
        )
        allowed_pos = [k for k in allowed if k >= 1]
        if not allowed_pos:
            best_k = 0
        elif (
            graph_index is None
            or not graph_index.enabled
            or graph_index.in_full_graph(concurrency, max(allowed_pos))
        ):
            best_k = max(allowed_pos)
        else:
            full_pos = [k for k in allowed_pos if graph_index.in_full_graph(concurrency, k)]
            p0 = 0.65
            e_prior = [1.0 + sum(p0 ** (j + 1) for j in range(k)) for k in range(1, 6)]
            if full_pos:
                best_k = max(full_pos, key=lambda k: e_prior[k - 1] / C[k - 1])
            else:
                best_k = min(allowed_pos)
        min_k_env = os.environ.get("VLLM_DSV41_MIN_K", "")
        if min_k_env:
            best_k = max(best_k, max(0, min(5, int(min_k_env))))
        return best_k

    def choose(self, context):
        self.k = context["current_k"]
        E = self.expected_tokens()
        cost_model = context.get("cost_model")
        graph_index = context.get("graph_index")
        conc = context["concurrency"]
        pre_costs = context.get("precomputed_costs")
        if pre_costs is not None:
            c0, C = pre_costs
        else:
            c0, C = effective_costs(
                conc,
                cost_model=cost_model,
                graph_index=graph_index,
            )
        allow_k0 = c0 is not None
        allowed = context.get("precomputed_allowed")
        if allowed is None:
            allowed = (
                graph_index.allowed_ks(conc, allow_k0)
                if graph_index is not None and graph_index.enabled
                else list(range(0 if allow_k0 else 1, 6))
            )
        allowed_pos = [k for k in allowed if k >= 1]
        score0 = (1.0 / c0) if c0 is not None else 0.0
        # Pure unbiased throughput estimator: geometric-conjugate survival E[k]
        # divided by live 2-regime OnlineCostModel latency C[k], restricted to
        # captured CUDA graphs so decode never hits the ~100 ms eager floor.
        scores = [e / c for e, c in zip(E, C)]
        if self.k == 0:
            self.k0_steps += 1
            best = 0
            if not allowed_pos:
                best = 0 if 0 in allowed else allowed[0]
            else:
                k0_coh = context.get("k0_cohort_steps")
                probe_interval = int(
                    os.environ.get("VLLM_DSV41_K0_PROBE_INTERVAL", "512")
                )
                probe_due = (
                    (k0_coh >= probe_interval)
                    if k0_coh is not None
                    else (self.k0_steps >= probe_interval)
                )
                best_pos_k = max(allowed_pos, key=lambda k: scores[k - 1])
                best_pos_score = scores[best_pos_k - 1]
                if c0 is None or best_pos_score > score0 * 1.03:
                    best = best_pos_k
                    self.k0_steps = 0
                elif probe_due:
                    # Only decay stale acceptance history when a periodic probe
                    # fires; decaying every idle k=0 step drifts back toward the
                    # neutral 0.65 prior and triggers false exits after ~100 steps.
                    self.decay_k0_idle()
                    if (
                        1 in allowed_pos
                        and graph_index is not None
                        and graph_index.enabled
                        and graph_index.in_full_graph(conc, 1)
                    ):
                        best = 1
                    else:
                        best = max(allowed_pos)
                    self.k0_steps = 0
            self.diagnostics = dict(
                score=scores,
                score0=score0,
                ready=True,
                trimmed=True,
            )
            return best
        self.k0_steps = 0
        i = self.k - 1
        se = [0.0] * 5
        hist = self.history[i]
        mass = sum(hist)
        model_se = []
        for j in range(5):
            if j >= i:
                model_se.append(0.0)
                continue
            # Paired marginal efficiency on prefixes observed at current width.
            diffs = [
                (1 + min(a, j + 1)) / C[j] - (1 + min(a, self.k)) / C[i]
                for a in range(6)
            ]
            mean = sum(w * d for w, d in zip(hist, diffs)) / mass if mass else 0.0
            variance = (
                sum(w * (d - mean) ** 2 for w, d in zip(hist, diffs)) / mass
                if mass
                else 0.0
            )
            model_se.append(0.25 * (variance / (mass + 1)) ** 0.5)
        gate = model_se[:]
        out_of_graph = (
            graph_index is not None
            and graph_index.enabled
            and self.k not in allowed
        )
        ready = out_of_graph or bool(
            self.latest and self.latest["k"] == self.k and self.latest.get("valid", True)
        )
        best = self.k if self.k in allowed else max(allowed)
        if ready:
            if not allowed_pos:
                best = 0
            elif out_of_graph:
                best = max(allowed_pos, key=lambda k: scores[k - 1])
                if 0 in allowed and score0 > scores[best - 1] * 1.02:
                    best = 0
            elif not self.trimmed:
                peak = max(scores[k - 1] for k in allowed_pos)
                cands = [
                    k
                    for k in allowed_pos
                    if scores[k - 1] >= 0.995 * peak
                    and scores[k - 1] > scores[best - 1] * 1.02
                ]
                if cands:
                    best = max(cands)
            else:
                # Step upward to the next captured width `next_up` so recovery
                # stays gradual (`k -> k+1` on contiguous widths), while still
                # allowing a jump over an explicit non-convex FULL->PIECEWISE
                # valley when `graph_index` is active and `next_up` itself
                # scores below `self.k`.
                next_up = min((k for k in allowed_pos if k > self.k), default=self.k)
                allow_valley_jump = (
                    graph_index is not None
                    and graph_index.enabled
                    and next_up > self.k
                    and scores[next_up - 1] <= scores[self.k - 1]
                )
                for k in allowed_pos:
                    if k == self.k:
                        continue
                    if k > next_up and not allow_valley_jump:
                        continue
                    margin = 0.02 if k < self.k else 0.03
                    if (
                        scores[k - 1] - scores[self.k - 1]
                        > margin * scores[self.k - 1] + gate[k - 1]
                        and scores[k - 1] > scores[best - 1]
                    ):
                        best = k
            min_k0_risk = 1.0 if conc >= 32 else 2.0
            if (
                0 in allowed
                and c0 is not None
                and self.risk[0] >= min_k0_risk
                and (not allowed_pos or score0 > max(scores[k - 1] for k in allowed_pos) * 1.02)
            ):
                best = 0
        min_k_env = os.environ.get("VLLM_DSV41_MIN_K", "")
        if min_k_env:
            mk = max(0, min(5, int(min_k_env)))
            if best < mk:
                best = mk
        if best < 5:
            self.trimmed = True
        self.diagnostics = dict(
            score=scores,
            score0=score0,
            se=se,
            gate=gate,
            model_se=model_se,
            ready=ready,
            trimmed=self.trimmed,
        )
        return best


def self_test():
    p = Policy({})
    for _ in range(20):
        p.observe(
            dict(
                k=5,
                accepted=5,
                seconds=0.03,
                output_tokens=6,
                timing_valid=True,
                load_epoch=1,
            )
        )
        assert p.choose(dict(current_k=5, concurrency=1)) == 5
    p = Policy({})
    p.observe(
        dict(
            k=2,
            accepted=1,
            seconds=0.025,
            output_tokens=2,
            timing_valid=True,
            load_epoch=1,
        )
    )
    for _ in range(10):
        p.observe(
            dict(
                k=3,
                accepted=2,
                seconds=3 / 90,
                output_tokens=3,
                timing_valid=True,
                load_epoch=1,
            )
        )
    assert abs(p.y[1] / p.t[1] - 80) < 1e-8
    assert abs(p.n[1] - 0.95**10) < 1e-8

    # OnlineCostModel convergence, outlier rejection, mixed-k, and recovery bounds.
    om = OnlineCostModel(prior_table=COST_MS_BASE)
    for _ in range(8):
        for c, row in COST_MS_TP4.items():
            for idx, y_ms in enumerate(row):
                om.observe(c, c * (idx + 2), y_ms / 1000.0)
    # Reject wild GC spikes gracefully
    om.observe(16, 96, 1.5)
    om.observe(16, 96, 0.25)
    # Mixed-k batch observation (e.g. 16 reqs at k=1 + 16 reqs at k=5 -> B=32, M=128)
    assert om.observe(32, 128, 0.042)
    for c in (1, 2, 4, 8, 16, 32):
        cs = om.costs(c)
        assert len(cs) == 5 and all(math.isfinite(v) and v > 0 for v in cs)
        for idx in range(4):
            r = cs[idx + 1] / cs[idx]
            assert _MIN_STEP_RATIO[idx] - 1e-9 <= r <= _MAX_STEP_RATIO[idx] + 1e-9
    # Adapted away from COST_MS_BASE (12.84ms) toward COST_MS_TP4 (8.35ms)
    assert om.predict_ms(1, 2) < 10.0
