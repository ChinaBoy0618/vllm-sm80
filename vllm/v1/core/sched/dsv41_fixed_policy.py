# SPDX-License-Identifier: Apache-2.0
"""Fixed measured CPU policy adapter. No external source loading, capability or trace IO.

Per-request state is generation-pinned. Only valid actual-width feedback can
advance selection; scheduled widths remain retained when a fresh choice is
ineligible. Feedback recurrence is CPU-visible cadence, not GPU kernel time.
"""

import math
import os
import time
from types import SimpleNamespace
from .dsv41_measured_policy import (
    CapturedGraphIndex,
    OnlineCostModel,
    Policy,
    _CG_CAPTURE_SIZES,
    costs as _static_costs,
    effective_costs as _effective_costs,
)


class FixedHistoryPolicy:
    def __init__(self, logger, decay=0.95, vllm_config=None):
        if isinstance(decay, bool) or not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("invalid history decay")
        self.logger = logger
        self.decay = decay
        self.active = {}
        self.generation = 0
        self.feedback_time = None
        self.warned = False
        self._step_seq = 0
        self._last_batch_fb = None
        self._next_cost_log = 100
        self._batch_target_k = None
        self.graph_index = CapturedGraphIndex.from_vllm_config(vllm_config)
        online_enabled = (
            os.environ.get("VLLM_DSV41_ONLINE_COST_MODEL", "1").strip().lower()
            not in ("0", "false", "off", "no")
        )
        self.cost_model = OnlineCostModel() if online_enabled else None
        self.logger.info(
            "DSV41 fixed measured CPU policy enabled: decay=%s; online_cost_model=%s; graph_aware=%s (full=%s, piecewise=%s)",
            decay,
            online_enabled,
            self.graph_index.enabled,
            self.graph_index.by_width if self.graph_index.enabled else "off",
            self.graph_index.piecewise_tokens if self.graph_index.enabled else [],
        )

    def make_entry(self, request):
        return self.new_entry(Policy({"decay": self.decay}))

    def new_entry(self, plugin):
        self.generation += 1
        return SimpleNamespace(
            plugin=plugin,
            k=5,
            generation=self.generation,
            previous=None,
            fresh=False,
            seq=0,
            failed=False,
        )

    def admit(self, request):
        if getattr(request, "verification_draft_limit", None) is None:
            self.active[request.request_id] = self.make_entry(request)

    def is_disabled(self, entry):
        return entry.failed

    def trace(self, event):
        pass

    def _clamp_in_graph(self, k: int, concurrency: int) -> int:
        if not self.graph_index.enabled:
            return k
        allow_k0 = os.environ.get("VLLM_DSV41_ALLOW_K0", "0") == "1"
        allowed = self.graph_index.allowed_ks(max(1, int(concurrency)), allow_k0)
        if k in allowed:
            return k
        le = [ak for ak in allowed if ak <= k]
        return le[-1] if le else allowed[0]

    def fail(self, rid, entry, exc, concurrency: int = 1):
        # Fail closed to the widest captured in-graph width (up to 5), not an
        # unvalidated or out-of-graph width. Manual never enters this adapter.
        entry.failed = True
        entry.k = self._clamp_in_graph(5, concurrency)
        entry.fresh = False
        if not self.warned:
            self.logger.warning(
                "DSV41 fixed policy failure (%s); clamped k=%d retained",
                type(exc).__name__,
                entry.k,
            )
            self.warned = True

    def retained_limits(self, requests):
        conc = max(1, len(requests))
        result = {
            r.request_id: self._clamp_in_graph(self.active[r.request_id].k, conc)
            for r in requests
            if r.request_id in self.active
            and getattr(r, "verification_draft_limit", None) is None
        }
        if (
            len(result) >= 2
            and os.environ.get("VLLM_DSV41_COHORT_UNIFORM_K", "0") == "1"
        ):
            sorted_ks = sorted(result.values())
            cohort_k = self._clamp_in_graph(
                sorted_ks[(len(sorted_ks) - 1) // 2], conc
            )
            for rid in list(result):
                result[rid] = cohort_k
        return result

    def choose(self, requests, concurrency, residents=None):
        result = {}
        newly_trimmed = []
        all_k0 = bool(requests) and all(
            (e := self.active.get(r.request_id)) is not None and e.k == 0
            for r in requests
            if getattr(r, "verification_draft_limit", None) is None
        )
        prev_conc = getattr(self, "_k0_cohort_conc", -1)
        if all_k0 and concurrency == prev_conc:
            self._k0_cohort_steps = getattr(self, "_k0_cohort_steps", 0) + 1
        else:
            self._k0_cohort_steps = 0
            self._k0_cohort_conc = concurrency
        allow_k0 = os.environ.get("VLLM_DSV41_ALLOW_K0", "0") == "1"
        probe_interval = int(os.environ.get("VLLM_DSV41_K0_PROBE_INTERVAL", "512"))
        k0_probe_due = all_k0 and self._k0_cohort_steps >= probe_interval
        # Fast path on steady-state all-k=0 steps: skip 96x redundant Python
        # policy evaluations (~0.8 ms/step at c=96) when no request is fresh,
        # no probe is due, and the cost model has not crossed a refresh bucket.
        obs_bucket = (self.cost_model.obs_count // 16) if self.cost_model is not None else 0
        if (
            all_k0
            and allow_k0
            and not k0_probe_due
            and self._k0_cohort_steps > 0
            and obs_bucket == getattr(self, "_k0_last_obs_bucket", -1)
            and all(
                not e.fresh and not e.failed and e.seq > 0
                for r in requests
                if (e := self.active.get(r.request_id)) is not None
                and getattr(r, "verification_draft_limit", None) is None
            )
        ):
            self._batch_target_k = 0
            return {
                r.request_id: 0
                for r in requests
                if r.request_id in self.active
                and getattr(r, "verification_draft_limit", None) is None
            }
        if all_k0:
            self._k0_last_obs_bucket = obs_bucket
        allowed_batch = self.graph_index.allowed_ks(concurrency, allow_k0)
        precomputed_costs = _effective_costs(
            concurrency,
            cost_model=self.cost_model,
            graph_index=self.graph_index,
        )
        needs_init = any(
            (e := self.active.get(r.request_id)) is not None
            and getattr(r, "verification_draft_limit", None) is None
            and e.seq == 0
            and not e.fresh
            for r in requests
        )
        if needs_init:
            init_k = Policy.choose_initial_k(
                concurrency,
                cost_model=self.cost_model,
                graph_index=self.graph_index,
            )
            active_running_ks = [
                self.active[r.request_id].k
                for r in requests
                if r.request_id in self.active
                and getattr(r, "verification_draft_limit", None) is None
                and (self.active[r.request_id].seq > 0 or self.active[r.request_id].k == 0)
            ]
            cohort_init_k = (
                0
                if (
                    allow_k0
                    and 0 in allowed_batch
                    and len(active_running_ks) >= 4
                    and sum(1 for kv in active_running_ks if kv == 0)
                    > len(active_running_ks) // 2
                )
                else init_k
            )
        else:
            cohort_init_k = 5

        prev_ks_map = {
            r.request_id: self.active[r.request_id].k
            for r in requests
            if r.request_id in self.active
            and getattr(r, "verification_draft_limit", None) is None
        }

        for r in requests:
            entry = self.active.get(r.request_id)
            if (
                entry is None
                or getattr(r, "verification_draft_limit", None) is not None
            ):
                continue
            if entry.seq == 0 and not entry.fresh:
                entry.k = cohort_init_k
                if cohort_init_k == 0:
                    entry.plugin.trimmed = True
            # If a sudden concurrency surge pushes an active request's retained
            # width out of captured CUDA graphs, immediately re-select in-graph.
            out_of_graph_now = (
                self.graph_index.enabled
                and not self.graph_index.in_graph(concurrency, entry.k)
            )
            if not self.is_disabled(entry) and (
                entry.fresh or entry.k == 0 or out_of_graph_now
            ):
                was_trimmed = bool(getattr(entry.plugin, "trimmed", False))
                try:
                    k = entry.plugin.choose(
                        dict(
                            current_k=entry.k,
                            concurrency=concurrency,
                            cohort_size=len(requests),
                            cost_model=self.cost_model,
                            graph_index=self.graph_index,
                            step_seq=self._step_seq,
                            k0_cohort_steps=self._k0_cohort_steps,
                            precomputed_costs=precomputed_costs,
                            precomputed_allowed=allowed_batch,
                        )
                    )
                    min_k = 0 if allow_k0 else 1
                    if type(k) is not int or not min_k <= k <= 5:
                        raise ValueError("policy width outside allowed range")
                    avail = len(getattr(r, "spec_token_ids", ()) or ())
                    if avail > 0 and k > avail:
                        k = avail
                    self.trace(
                        dict(
                            event="choose",
                            request=r.request_id,
                            seq=entry.seq,
                            old=entry.k,
                            next=k,
                            concurrency=concurrency,
                            diagnostics=getattr(entry.plugin, "diagnostics", {}),
                        )
                    )
                    entry.k = k
                    entry.fresh = False
                    if not was_trimmed and bool(getattr(entry.plugin, "trimmed", False)):
                        newly_trimmed.append(entry)
                except Exception as exc:
                    self.fail(r.request_id, entry, exc, concurrency=concurrency)
            result[r.request_id] = entry.k
        if (
            len(result) >= 2
            and os.environ.get("VLLM_DSV41_COHORT_UNIFORM_K", "0") == "1"
        ):
            sorted_ks = sorted(result.values())
            cohort_k = sorted_ks[(len(sorted_ks) - 1) // 2]
            if cohort_k == 5:
                for entry in newly_trimmed:
                    entry.plugin.trimmed = False
            for r in requests:
                rid = r.request_id
                if rid in result:
                    entry = self.active.get(rid)
                    if entry is not None and not self.is_disabled(entry):
                        entry.k = cohort_k
                    result[rid] = cohort_k
        self._batch_target_k = None
        any_pos_result = any(kv > 0 for kv in result.values())
        any_observed_entry = any(
            (e := self.active.get(rid)) is not None and e.seq > 0
            for rid in result
        )
        if (
            len(result) >= 2
            and os.environ.get("VLLM_DSV41_BATCH_CAP", "1") != "0"
            and any_pos_result
            and any_observed_entry
            and not k0_probe_due
        ):
            rids = list(result.keys())
            entries = [self.active.get(rid) for rid in rids]
            req_by_id = {r.request_id: r for r in requests}
            if all(
                e is not None
                and not self.is_disabled(e)
                and hasattr(e.plugin, "expected_tokens_all")
                for e in entries
            ):
                b_cnt = len(rids)
                Es = [e.plugin.expected_tokens_all() for e in entries]
                cur_ks = [result[rid] for rid in rids]
                prev_ks = [prev_ks_map.get(rid, cur_ks[i]) for i, rid in enumerate(rids)]
                avails = [
                    len(getattr(req_by_id.get(rid), "spec_token_ids", ()) or ())
                    for rid in rids
                ]

                def _batch_ms(ks_vec: list[int]) -> float:
                    if self.cost_model is not None:
                        return self.cost_model.predict_batch_ms(
                            b_cnt, ks_vec, graph_index=self.graph_index
                        )
                    max_k = max(ks_vec)
                    if max_k == 0:
                        from .dsv41_measured_policy import cost0 as _static_cost0

                        c0_s = _static_cost0(b_cnt, graph_index=self.graph_index)
                        if c0_s is not None and c0_s > 0.0:
                            return c0_s * 1000.0
                    static_c_ms = [v * 1000.0 for v in _static_costs(b_cnt)]
                    eff_k = max(1.0, min(5.0, sum(1 + kv for kv in ks_vec) / b_cnt - 1.0))
                    lo_i = int(eff_k) - 1
                    hi_i = min(4, lo_i + 1)
                    frac = eff_k - (lo_i + 1)
                    return static_c_ms[lo_i] * (1.0 - frac) + static_c_ms[hi_i] * frac

                def _batch_tps(ks_vec: list[int]) -> float:
                    tok = sum(Es[i][ks_vec[i]] for i in range(b_cnt))
                    return tok / max(0.5, _batch_ms(ks_vec))

                # Pure batch-level throughput objective: compare mixed-width
                # (keeping k_i >= 1 when speculative so DSpark is never wasted
                # on k=0 stragglers) against every uniform in-graph width.
                allowed_pos = [ak for ak in allowed_batch if ak >= 1]
                min_pos = allowed_pos[0] if allowed_pos else 1
                mix_pos = [
                    min(avails[i], max(min_pos, cur_ks[i]))
                    if avails[i] > 0
                    else max(min_pos, cur_ks[i])
                    for i in range(b_cnt)
                ]
                cands: list[list[int]] = []
                if allowed_pos:
                    cands.append(mix_pos)
                obs_cnt = sum(
                    1
                    for i, e in enumerate(entries)
                    if e.plugin.risk[0] >= (1.0 if b_cnt >= 32 else 2.0) or prev_ks[i] == 0
                )
                all_observed = obs_cnt >= max(1, (b_cnt + 1) // 2)
                for uk in allowed_batch:
                    if uk == 0 and not all_observed:
                        continue
                    if uk > 0:
                        cands.append(
                            [min(avails[i], uk) if avails[i] > 0 else uk for i in range(b_cnt)]
                        )
                    else:
                        cands.append([0] * b_cnt)

                if cands:
                    # Track unclamped batch-optimal uniform k so draft_budget()
                    # keeps DSpark's k-aware tail split minimal (e.g. tail k=1
                    # on prose c=32/48 -> -3.5..-6 ms/step) while still allowing
                    # instant 1-step upward jumps to k=5 when acceptance rises.
                    unclamped_ks = [
                        uk for uk in allowed_batch if uk > 0 or all_observed
                    ]
                    if unclamped_ks:
                        self._batch_target_k = max(
                            unclamped_ks, key=lambda uk: _batch_tps([uk] * b_cnt)
                        )
                    best_cand = max(cands, key=_batch_tps)
                    # Evaluate against retained prev_ks (if all in-graph) to prevent jitter.
                    prev_in_graph = all(
                        (not self.graph_index.enabled)
                        or self.graph_index.in_graph(concurrency, kv)
                        for kv in prev_ks
                    )
                    if prev_in_graph and _batch_tps(best_cand) <= _batch_tps(prev_ks) * 1.015:
                        chosen_ks = [
                            min(avails[i], prev_ks[i]) if (avails[i] > 0 and prev_ks[i] > 0) else prev_ks[i]
                            for i in range(b_cnt)
                        ]
                    else:
                        chosen_ks = best_cand
                    for i, rid in enumerate(rids):
                        e = entries[i]
                        if chosen_ks[i] != result[rid]:
                            result[rid] = chosen_ks[i]
                            if e is not None and not self.is_disabled(e):
                                e.k = chosen_ks[i]
                        if (
                            e is not None
                            and not self.is_disabled(e)
                            and chosen_ks[i] < 5
                            and e.seq >= 1
                        ):
                            e.plugin.trimmed = True
        return result

    def scheduled(self, output, residents, concurrency):
        now = time.perf_counter()
        self._step_seq += 1
        prefilling = any(r.is_prefill_chunk for r in residents)
        if self.cost_model is not None:
            num_sched = getattr(output, "num_scheduled_tokens", None)
            if num_sched:
                batch_b = len(num_sched)
                batch_m = sum(num_sched.values())
                max_q = max(num_sched.values())
                is_pure_decode = (
                    not prefilling
                    and batch_b >= 1
                    and batch_m >= 1
                    and batch_m <= batch_b * 6
                    and (
                        len(output.scheduled_spec_decode_tokens) == batch_b
                        or (
                            len(output.scheduled_spec_decode_tokens) == 0
                            and batch_m == batch_b
                        )
                    )
                )
                output._dsv41_batch_stamp = (
                    self._step_seq,
                    now,
                    is_pure_decode,
                    batch_b,
                    batch_m,
                    max_q,
                )
        if not self.active:
            return
        key = tuple(sorted(r.request_id for r in residents))
        stamps = {}
        for rid, drafts in output.scheduled_spec_decode_tokens.items():
            entry = self.active.get(rid)
            if entry is not None and not self.is_disabled(entry):
                entry.seq += 1
                stamps[rid] = (
                    entry.generation,
                    now,
                    key,
                    prefilling,
                    concurrency,
                    len(drafts),
                    entry.seq,
                )
        output._dsv41_policy_stamps = stamps

    def begin_feedback(self):
        self.feedback_time = time.perf_counter()

    def _observe_batch_cost(self, output):
        if self.cost_model is None or getattr(output, "_dsv41_batch_cost_done", False):
            return
        output._dsv41_batch_cost_done = True
        stamp = getattr(output, "_dsv41_batch_stamp", None)
        if stamp is None:
            return
        step_seq, sent, is_pure_decode, batch_b, batch_m, max_q = stamp
        now = (
            self.feedback_time
            if self.feedback_time is not None
            else time.perf_counter()
        )
        prev = self._last_batch_fb
        self._last_batch_fb = (step_seq, now, is_pure_decode)
        if (
            not is_pure_decode
            or prev is None
            or not prev[2]
            or step_seq != prev[0] + 1
            or sent - prev[1] > 0.02
        ):
            return
        dt = now - prev[1]
        if not 0.0005 < dt < 0.5:
            return
        # Classify graph regime (FULL vs PIECEWISE) and ignore out-of-graph eager steps.
        is_full_step = True
        if self.graph_index.enabled:
            is_full_step = self.graph_index.in_full_batch(batch_b, batch_m, max_q=max_q)
            if not is_full_step:
                in_pw = bool(
                    self.graph_index.piecewise_tokens
                    and self.graph_index.piecewise_tokens[-1] >= batch_m
                )
                if not in_pw:
                    return
        try:
            if self.cost_model.observe(
                batch_b,
                batch_m,
                dt,
                is_full=is_full_step,
                graph_index=self.graph_index,
            ):
                if self.cost_model.obs_count >= self._next_cost_log:
                    self.logger.info(
                        "DSV41 online cost model updated: %s",
                        self.cost_model.diagnostics(graph_index=self.graph_index),
                    )
                    self._next_cost_log = (
                        500
                        if self._next_cost_log < 500
                        else self._next_cost_log + 2000
                    )
        except Exception:
            pass

    def feedback(self, output, request, drafted, accepted, output_tokens, valid):
        self._observe_batch_cost(output)
        rid = request.request_id
        entry = self.active.get(rid)
        stamp = getattr(output, "_dsv41_policy_stamps", {}).get(rid)
        if (
            entry is None
            or stamp is None
            or stamp[0] != entry.generation
            or self.is_disabled(entry)
        ):
            return
        _, sent, key, prefilling, concurrency, actual_k, seq = stamp
        now = (
            self.feedback_time
            if self.feedback_time is not None
            else time.perf_counter()
        )
        latency = now - sent
        previous = entry.previous
        entry.previous = (now, key, prefilling, actual_k)
        seconds = latency
        timing_valid = bool(
            valid
            and not prefilling
            and previous is not None
            and previous[1] == key
            and not previous[2]
            and previous[3] == actual_k
        )
        if timing_valid:
            seconds = now - previous[0]
        if not valid:
            entry.previous = None
        if not 0 < seconds < 60 or actual_k != drafted:
            timing_valid = False
        event = dict(
            request=rid,
            seq=seq,
            k=drafted,
            accepted=accepted,
            output_tokens=output_tokens,
            seconds=seconds,
            latency_s=latency,
            timing_kind="feedback_recurrence"
            if timing_valid
            else "dispatch_to_feedback",
            timing_valid=timing_valid,
            valid=valid,
            concurrency=concurrency,
            load_epoch=hash(key),
        )
        self.trace(dict(event="feedback", **event))
        if not valid:
            return
        try:
            entry.plugin.observe(event)
            entry.fresh = True
        except Exception as exc:
            self.fail(rid, entry, exc)

    def draft_budget(self, request) -> int | None:
        """Max draft tokens this request can possibly use on the next step.

        Returns 0 when bypassed at k=0 (skips DSpark completely). When trimmed
        at 1 <= k < 5, returns the batch-optimal target width so DSpark runs its
        k-aware split tail graph (`nr * k` tokens + `k` Markov steps instead of
        always burning `k=5`), while instantly opening back to 5 whenever the
        unclamped throughput estimator wants to climb.
        """
        entry = self.active.get(request.request_id)
        if entry is None or self.is_disabled(entry):
            return None
        if entry.k == 0:
            return 0
        if not getattr(entry.plugin, "trimmed", False) or entry.k >= 5:
            return 5
        if self._batch_target_k is not None:
            return max(entry.k, min(5, self._batch_target_k))
        diag = getattr(entry.plugin, "diagnostics", None)
        scores = diag.get("score") if isinstance(diag, dict) else None
        if isinstance(scores, list) and len(scores) >= 5:
            cur_sc = scores[entry.k - 1]
            if scores[4] >= cur_sc * 1.01:
                return 5
            if scores[entry.k] >= cur_sc * 1.01:
                return min(5, entry.k + 1)
        return entry.k

    def forget(self, request_id):
        self.active.pop(request_id, None)

    def observe(self, request_id, drafted, accepted):
        # Compatibility with old scheduler call; actual observations are
        # exclusively processed by feedback() with attributed timing.
        pass
