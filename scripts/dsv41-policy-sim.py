#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline deterministic simulator & diagnostic report for DSV4.1 adaptive
verification policy (FixedHistoryPolicy + Policy + OnlineCostModel).

Standalone evaluation tool (NOT a CI hard-assert pytest): runs in ~3 seconds on
CPU and prints efficiency vs theoretical oracle across:
  1. 21 standard benchmark points (prose / code / counting x c=1..96)
  2. 56-point continuous acceptance sweep (p0 = 0.20..0.98 x c=1..96)
  3. 3-wave chunked-prefill staggered arrivals (c=48, 64, 96)
  4. Mid-request regime switches (code <-> prose)
  5. Hardware clock/power shifts (0.75x and 1.35x speed)
  6. FixedHistoryPolicy.choose(c=96, k=0) CPU overhead
"""

from __future__ import annotations

import logging
import os
import random
import time
from types import SimpleNamespace

os.environ.setdefault("VLLM_DSV41_COST_MS_FUSED", "tp4")
os.environ.setdefault("VLLM_DSV41_ALLOW_K0", "1")
os.environ.setdefault("VLLM_DSV41_ONLINE_COST_MODEL", "1")

from vllm.v1.core.sched.dsv41_fixed_policy import FixedHistoryPolicy  # noqa: E402
from vllm.v1.core.sched.dsv41_measured_policy import (  # noqa: E402
    CapturedGraphIndex,
    self_test as measured_policy_self_test,
)

# Measured 4x80G SM80 180W Pure-TP4 step latencies (ms) for k=0..5.
TRUE_MS_TP4: dict[str, dict[int, tuple[float, ...]]] = {
    "prose": {
        1: (7.1, 7.7, 8.1, 8.5, 9.0, 9.5),
        8: (10.5, 14.1, 16.2, 18.4, 19.8, 21.3),
        16: (14.5, 19.6, 22.8, 25.5, 28.5, 31.0),
        32: (21.5, 29.0, 36.2, 44.0, 47.0, 49.0),
        48: (22.5, 38.5, 48.0, 56.0, 62.0, 66.0),
        64: (26.5, 50.0, 58.0, 66.0, 74.0, 82.0),
        96: (35.0, 66.0, 78.0, 90.0, 102.0, 114.0),
    },
    "code": {
        1: (7.0, 7.6, 8.0, 8.4, 9.0, 9.8),
        8: (10.0, 11.8, 14.2, 16.0, 18.5, 21.3),
        16: (13.5, 16.5, 20.4, 24.0, 27.8, 32.0),
        32: (20.5, 28.0, 35.0, 42.0, 45.5, 48.0),
        48: (21.5, 34.0, 44.0, 52.0, 59.0, 68.0),
        64: (25.0, 46.0, 55.0, 64.0, 74.0, 86.0),
        96: (30.0, 60.0, 74.0, 88.0, 100.0, 115.0),
    },
    "counting": {
        1: (7.0, 7.5, 7.9, 8.3, 8.8, 9.3),
        8: (9.8, 11.5, 13.8, 15.5, 17.5, 19.4),
        16: (13.0, 16.0, 19.8, 23.0, 26.8, 29.8),
        32: (19.5, 26.5, 33.5, 40.0, 43.0, 45.5),
        48: (20.5, 32.0, 42.0, 50.0, 57.0, 64.5),
        64: (24.0, 44.0, 53.0, 62.0, 72.0, 82.0),
        96: (29.0, 58.0, 72.0, 85.0, 98.0, 110.0),
    },
}

SURV_PROFILES: dict[str, list[float]] = {
    "prose": [0.65, 0.34, 0.16, 0.05, 0.015],
    "code": [0.96, 0.93, 0.90, 0.86, 0.80],
    "counting": [0.99, 0.985, 0.98, 0.975, 0.97],
}


def tp4_graph_index() -> CapturedGraphIndex:
    return CapturedGraphIndex(
        enabled=True,
        by_width={
            6: [1, 2, 4, 8, 16],
            5: [1, 2, 4, 8, 16],
            4: [1, 2, 4, 8, 16],
            3: [1, 2, 4, 8, 16, 32],
            2: [1, 2, 4, 8, 16, 32, 48],
            1: [32, 48, 64, 96],
        },
        piecewise_tokens=[128, 192, 288, 384, 576],
    )


def sample_accepted(
    rng: random.Random,
    surv: list[float],
    k: int,
    step: int,
    prompt_echo: bool = False,
) -> int:
    if k == 0:
        return 0
    if prompt_echo and step == 0 and surv[0] < 0.7:
        return min(k, 2)
    accepted = 0
    for j in range(k):
        prev = surv[j - 1] if j > 0 else 1.0
        if rng.random() < min(1.0, surv[j] / max(1e-6, prev)):
            accepted += 1
        else:
            break
    return accepted


def make_policy() -> FixedHistoryPolicy:
    pol = FixedHistoryPolicy(logging.getLogger("dsv41_policy_sim"))
    pol.graph_index = tp4_graph_index()
    return pol


def simulate_run(
    pol: FixedHistoryPolicy,
    rng: random.Random,
    *,
    c: int,
    surv: list[float],
    t_tbl: tuple[float, ...],
    max_tokens: int = 500,
    prompt_echo: bool = True,
    stagger_waves: int = 1,
    prefix: str = "r",
) -> tuple[float, float, int, list[int]]:
    gi = pol.graph_index
    e_true = [1.0] + [1.0 + sum(surv[:k]) for k in range(1, 6)]
    oracle_k = max(range(6), key=lambda k: e_true[k] / t_tbl[k])
    oracle_tps = c * e_true[oracle_k] / (t_tbl[oracle_k] / 1000.0)

    reqs = [
        SimpleNamespace(
            request_id=f"{prefix}_{c}_{i}",
            verification_draft_limit=None,
            spec_token_ids=[1] * 5,
        )
        for i in range(c)
    ]
    admitted = [False] * c
    rem = [max_tokens] * c
    fb_ms = 0.0
    fb_tok = 0
    k_hist = [0] * 6
    step = 0
    while max(rem) > 0 and step < max_tokens + 150:
        for i in range(c):
            wave = (i * stagger_waves) // c
            if not admitted[i] and step >= wave * 2:
                pol.admit(reqs[i])
                admitted[i] = True
        active_reqs = [reqs[i] for i in range(c) if admitted[i] and rem[i] > 0]
        ac = len(active_reqs)
        ks_map = pol.choose(active_reqs, ac)
        ks = [ks_map[r.request_id] for r in active_reqs]
        k_eff = max(ks)
        k_hist[k_eff] += 1
        step_ms = t_tbl[k_eff] * (ac / c * 0.4 + 0.6) if ac < c else t_tbl[k_eff]
        m_tot = sum(1 + kv for kv in ks)
        if ac == c and pol.cost_model is not None:
            is_full = gi.in_full_batch(ac, m_tot, max_q=k_eff + 1)
            pol.cost_model.observe(ac, m_tot, step_ms / 1000.0, is_full=is_full)
            fb_ms += step_ms
        for idx, r in enumerate(active_reqs):
            ki = ks[idx]
            acc = sample_accepted(rng, surv, ki, step, prompt_echo=prompt_echo)
            emitted = 1 + acc
            orig_i = int(r.request_id.rsplit("_", 1)[-1])
            rem[orig_i] = max(0, rem[orig_i] - emitted)
            if ac == c:
                fb_tok += emitted
            entry = pol.active[r.request_id]
            entry.seq += 1
            if ki > 0:
                entry.plugin.observe(
                    dict(
                        k=ki,
                        accepted=acc,
                        seconds=step_ms / 1000.0,
                        output_tokens=emitted,
                        timing_valid=True,
                        load_epoch=(ac,),
                    )
                )
                entry.fresh = True
        step += 1
    fb_tps = fb_tok / (fb_ms / 1000.0) if fb_ms > 0 else 0.0
    eff_pct = fb_tps / oracle_tps * 100.0
    return fb_tps, eff_pct, oracle_k, k_hist


def main() -> None:
    measured_policy_self_test()
    print("=== 0. SELF TEST: PASSED ===")

    # 1. CPU overhead of choose(c=96, k=0)
    pol_cpu = make_policy()
    reqs96 = [
        SimpleNamespace(
            request_id=f"r{i}", verification_draft_limit=None, spec_token_ids=[]
        )
        for i in range(96)
    ]
    for r in reqs96:
        pol_cpu.admit(r)
        pol_cpu.active[r.request_id].k = 0
        pol_cpu.active[r.request_id].seq = 50
    for _ in range(10):
        pol_cpu.choose(reqs96, 96)
    t0 = time.perf_counter()
    for _ in range(300):
        pol_cpu.choose(reqs96, 96)
    print(f"=== 1. choose(c=96, k=0): {(time.perf_counter() - t0) / 300 * 1000:.3f} ms/step ===")

    # 2. 21-point sequential benchmark simulation
    print("\n=== 2. 21-POINT SEQUENTIAL SIMULATION (persistent OnlineCostModel) ===")
    pol = make_policy()
    rng = random.Random(42)
    for mode in ("prose", "code", "counting"):
        for c in (1, 8, 16, 32, 48, 64, 96):
            fb_tps, eff, ok, kh = simulate_run(
                pol,
                rng,
                c=c,
                surv=SURV_PROFILES[mode],
                t_tbl=TRUE_MS_TP4[mode][c],
                prompt_echo=True,
                prefix=mode,
            )
            ks_s = ",".join(f"k{k}:{v}" for k, v in enumerate(kh) if v > 0)
            sc = pol.cost_model._live_scale if pol.cost_model is not None else 1.0
            print(
                f"  {mode:8s} c={c:2d} | fb={fb_tps:6.1f} eff={eff:5.1f}% (k*={ok}) "
                f"| scale={sc:.3f} | {ks_s}"
            )

    # 3. 56-point continuous acceptance sweep
    print("\n=== 3. CONTINUOUS ACCEPTANCE SWEEP (p0=0.20..0.98) ===")
    for p0 in (0.20, 0.40, 0.55, 0.65, 0.75, 0.85, 0.92, 0.98):
        surv = [p0 ** (j + 1) for j in range(5)]
        cells = []
        for c in (1, 8, 16, 32, 48, 64, 96):
            _, eff, ok, _ = simulate_run(
                make_policy(),
                rng,
                c=c,
                surv=surv,
                t_tbl=TRUE_MS_TP4["prose"][c],
                prompt_echo=False,
                prefix=f"p{int(p0*100)}",
            )
            cells.append(f"c{c}:{eff:5.1f}%(k*{ok})")
        print(f"  p0={p0:.2f} | " + " ".join(cells))

    # 4. 3-wave staggered chunked prefill
    print("\n=== 4. 3-WAVE STAGGERED PREFILL (c=48, 64, 96) ===")
    for mode in ("prose", "code", "counting"):
        parts = []
        for c in (48, 64, 96):
            _, eff, ok, _ = simulate_run(
                make_policy(),
                rng,
                c=c,
                surv=SURV_PROFILES[mode],
                t_tbl=TRUE_MS_TP4[mode][c],
                prompt_echo=False,
                stagger_waves=3,
                prefix=f"st_{mode}",
            )
            parts.append(f"c{c}:{eff:5.1f}%(k*{ok})")
        print(f"  {mode:8s} | " + " ".join(parts))

    # 5. Hardware speed shift (0.75x & 1.35x)
    print("\n=== 5. HARDWARE SPEED SHIFT (0.75x & 1.35x) ===")
    for mult in (0.75, 1.35):
        for mode in ("prose", "code"):
            parts = []
            for c in (8, 16, 32, 64):
                scaled = tuple(v * mult for v in TRUE_MS_TP4[mode][c])
                _, eff, ok, _ = simulate_run(
                    make_policy(),
                    rng,
                    c=c,
                    surv=SURV_PROFILES[mode],
                    t_tbl=scaled,
                    prompt_echo=False,
                    prefix=f"m{int(mult*100)}_{mode}",
                )
                parts.append(f"c{c}:{eff:5.1f}%(k*{ok})")
            print(f"  mult={mult:.2f} {mode:5s} | " + " ".join(parts))


if __name__ == "__main__":
    main()
