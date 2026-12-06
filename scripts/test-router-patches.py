#!/usr/bin/env python3
"""Offline checks for patches/router/, run inside the built router image."""

import json
import unittest

from vllm_router.services.request_service.request import _UsageMergeState


def _usage(prompt, cached, completion):
    """A hop's usage as the engines report it (standard fields only)."""
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


class UsageMergeTests(unittest.TestCase):
    def test_cold_request(self):
        """No pre-existing cache: the handoff must not become a cached read."""
        out = _UsageMergeState._merge(
            _usage(51056, 48000, 16), _usage(51056, 0, 1), "cold"
        )
        self.assertEqual(out["prompt_tokens"], 51056)
        self.assertEqual(out["completion_tokens"], 16)
        self.assertEqual(out["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(out["router_hops"]["input"], 51056)
        self.assertEqual(out["router_hops"]["cached_read"], 0)
        self.assertEqual(out["router_hops"]["cache_write_prefill_compute"], 51056 + 3056)

    def test_warm_request(self):
        """Warm: min() caps at the hit that existed before the request."""
        out = _UsageMergeState._merge(
            _usage(51056, 49600, 16), _usage(51056, 48000, 1), "warm"
        )
        self.assertEqual(out["prompt_tokens_details"]["cached_tokens"], 48000)
        self.assertEqual(out["router_hops"]["cache_write_prefill_compute"], 3056 + 1456)

    def test_standard_fields_stay_standard(self):
        """No fork-specific keys in the standard usage that a client sees."""
        decode = _usage(100, 64, 4)
        decode["prompt_tokens_details"]["created_cache_tokens"] = 36  # engine-reported
        out = _UsageMergeState._merge(decode, _usage(100, 0, 1), "clean")
        details = out["prompt_tokens_details"]
        self.assertNotIn("created_cache_tokens", details)
        self.assertNotIn("cache_write_tokens", details)
        self.assertEqual(sorted(details), ["cached_tokens"])
        # the detail is still available, just namespaced
        self.assertEqual(out["router_hops"]["cache_write_prefill_compute"], 100 + 36)

    def test_missing_prefill_usage_is_passthrough(self):
        out = _UsageMergeState._merge(_usage(10, 0, 2), None, "nop")
        self.assertEqual(out["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(out["router_hops"]["cache_write_prefill_compute"], None)

    def test_prompt_mismatch_keeps_decode(self):
        out = _UsageMergeState._merge(_usage(100, 0, 2), _usage(99, 0, 1), "mismatch")
        self.assertEqual(out["prompt_tokens"], 100)


class StreamRewriteTests(unittest.TestCase):
    def test_stream_is_rewritten_and_preserved(self):
        head = b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        usage = (
            b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":4,'
            b'"total_tokens":104,"prompt_tokens_details":{"cached_tokens":64,'
            b'"created_cache_tokens":0}}}\n\n'
        )
        done = b"data: [DONE]\n\n"
        raw = head + usage + done
        state = _UsageMergeState(_usage(100, 0, 1), "stream")
        out = b""
        for i in range(0, len(raw), 7):  # awkward splits across events
            out += b"".join(state.feed(raw[i : i + 7]))
        out += state.flush()
        self.assertIn(head, out)
        self.assertTrue(out.endswith(done))
        rewritten = [e for e in out.split(b"\n\n") if b'"usage"' in e][0]
        payload = json.loads(rewritten.split(b"data: ", 1)[1])["usage"]
        self.assertEqual(payload["prompt_tokens_details"], {"cached_tokens": 0})
        self.assertEqual(payload["completion_tokens"], 4)
        self.assertIn("router_hops", payload)

    def test_non_usage_events_untouched(self):
        event = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        state = _UsageMergeState(_usage(5, 0, 1), "keep")
        self.assertEqual(b"".join(state.feed(event)), event)


class ResponsesShapeTests(unittest.TestCase):
    """The Responses API names the fields differently and nests the usage."""

    def test_responses_usage_is_merged(self):
        decode = {
            "input_tokens": 100,
            "output_tokens": 4,
            "total_tokens": 104,
            "input_tokens_details": {"cached_tokens": 64},
        }
        prefill = {
            "input_tokens": 100,
            "output_tokens": 1,
            "input_tokens_details": {"cached_tokens": 0},
        }
        out = _UsageMergeState._merge(decode, prefill, "resp")
        self.assertEqual(out["input_tokens_details"], {"cached_tokens": 0})
        self.assertEqual(out["output_tokens"], 4)
        self.assertEqual(out["router_hops"]["cache_write_prefill_compute"], 100 + 36)

    def test_responses_event_is_rewritten(self):
        event = (
            b'event: response.completed\ndata: {"response":{"id":"r1","usage":'
            b'{"input_tokens":100,"output_tokens":4,"input_tokens_details":'
            b'{"cached_tokens":64,"created_cache_tokens":0}}}}\n\n'
        )
        state = _UsageMergeState(
            {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0}}, "rid"
        )
        out = b"".join(state.feed(event)) + state.flush()
        self.assertIn(b"event: response.completed", out)
        usage = json.loads(out.split(b"data: ", 1)[1])["response"]["usage"]
        self.assertEqual(usage["input_tokens_details"]["cached_tokens"], 0)
        self.assertNotIn("created_cache_tokens", usage["input_tokens_details"])
        self.assertIn("router_hops", usage)

    def test_unrelated_events_pass_through(self):
        event = b'event: response.output_text.delta\ndata: {"delta":"hi"}\n\n'
        state = _UsageMergeState({"input_tokens": 1}, "x")
        self.assertEqual(b"".join(state.feed(event)), event)


class NonStreamingBodyTests(unittest.TestCase):
    """Non-streaming clients get a single JSON body instead of SSE events."""

    def test_chat_completions_body_is_merged(self):
        payload = {
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 4,
                "total_tokens": 104,
                "prompt_tokens_details": {"cached_tokens": 64, "created_cache_tokens": 0},
            },
        }
        usage = _UsageMergeState._find_usage(payload)
        self.assertIsNotNone(usage)
        _UsageMergeState._merge(
            usage, {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}}, "ns"
        )
        self.assertEqual(payload["usage"]["prompt_tokens_details"], {"cached_tokens": 0})
        self.assertIn("router_hops", payload["usage"])

    def test_responses_body_is_merged(self):
        payload = {
            "response": {
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 4,
                    "input_tokens_details": {"cached_tokens": 64, "created_cache_tokens": 0},
                }
            }
        }
        usage = _UsageMergeState._find_usage(payload)
        self.assertIsNotNone(usage)
        _UsageMergeState._merge(
            usage, {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0}}, "ns2"
        )
        details = payload["response"]["usage"]["input_tokens_details"]
        self.assertEqual(details, {"cached_tokens": 0})
        self.assertIn("router_hops", payload["response"]["usage"])

    def test_find_usage_returns_none_without_usage(self):
        self.assertIsNone(_UsageMergeState._find_usage({"choices": []}))
        self.assertIsNone(_UsageMergeState._find_usage("not a dict"))


class PatchLandedTests(unittest.TestCase):
    def test_merge_is_shipped(self):
        import inspect

        import vllm_router.services.request_service.request as mod

        src = inspect.getsource(mod)
        self.assertIn("router_hops", src)
        self.assertIn("cache_write_prefill_compute", src)


class ClientAuthTests(unittest.TestCase):
    """patches/router/0002: VLLM_API_KEY gates every router except /health."""

    def setUp(self):
        import os

        self._old = os.environ.get("VLLM_API_KEY")
        os.environ["VLLM_API_KEY"] = "k-one, k-two"

    def tearDown(self):
        import os

        if self._old is None:
            os.environ.pop("VLLM_API_KEY", None)
        else:
            os.environ["VLLM_API_KEY"] = self._old

    def _status(self, path, auth=None):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from vllm_router.auth import verify_api_key
        from fastapi import Depends

        app = FastAPI()

        @app.get("/health")
        @app.get("/v1/models")
        @app.get("/metrics")
        def _ok():
            return {}

        app.router.dependencies.append(Depends(verify_api_key))
        headers = {"Authorization": auth} if auth else {}
        return TestClient(app).get(path, headers=headers).status_code

    def test_dependency(self):
        try:
            import httpx  # noqa: F401  (TestClient)
        except ImportError:
            self.skipTest("httpx missing")
        self.assertEqual(self._status("/health"), 200)
        self.assertEqual(self._status("/v1/models"), 401)
        self.assertEqual(self._status("/metrics"), 401)
        self.assertEqual(self._status("/v1/models", "Bearer nope"), 401)
        self.assertEqual(self._status("/v1/models", "Basic k-one"), 401)
        self.assertEqual(self._status("/v1/models", "Bearer k-one"), 200)
        self.assertEqual(self._status("/v1/models", "Bearer k-two"), 200)

    def test_parse_and_disable(self):
        import os

        from vllm_router.auth import get_allowed_api_keys

        self.assertEqual(get_allowed_api_keys(), frozenset({"k-one", "k-two"}))
        os.environ["VLLM_API_KEY"] = ""
        self.assertEqual(get_allowed_api_keys(), frozenset())

    def test_static_wiring(self):
        import inspect

        import importlib.util

        import vllm_router.auth as auth_mod

        src = inspect.getsource(auth_mod)
        self.assertIn("hmac.compare_digest", src)
        self.assertNotIn("logger", src)  # never log keys
        with open(importlib.util.find_spec("vllm_router.app").origin) as f:
            app_src = f.read()
        for name in ("main_router", "files_router", "batches_router", "metrics_router"):
            self.assertIn(f"app.include_router({name}, dependencies=_auth)", app_src)


class ClientDisconnectTests(unittest.TestCase):
    """patches/router/0003: backend hops are raced against http.disconnect."""

    def test_disconnect_wiring_is_shipped(self):
        import inspect

        import vllm_router.services.request_service.request as mod

        self.assertTrue(callable(mod._await_or_disconnect))
        self.assertTrue(callable(mod._anext_or_disconnect))
        self.assertEqual(mod._log_safe("a\r\nb"), "ab")
        src = inspect.getsource(mod.route_disaggregated_prefill_request)
        self.assertIn("_await_or_disconnect(", src)
        self.assertNotIn("is_disconnected", src)

    def test_disconnect_cancels_hop(self):
        import asyncio

        import vllm_router.services.request_service.request as mod
        from starlette.requests import ClientDisconnect

        class FakeRequest:
            async def receive(self):
                await asyncio.sleep(0.05)
                return {"type": "http.disconnect"}

        cancelled = []

        async def hop():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        async def run():
            with self.assertRaises(ClientDisconnect):
                await mod._await_or_disconnect(FakeRequest(), hop(), "r", "prefill")
            self.assertEqual(cancelled, [True])

            class Quiet:
                async def receive(self):
                    await asyncio.sleep(10)

            async def ok():
                return 42

            self.assertEqual(
                await mod._await_or_disconnect(Quiet(), ok(), "r", "prefill"), 42
            )

        asyncio.run(run())


class StreamedPrefillTests(unittest.TestCase):
    """patches/router/0004: streamed prefill hop, SSE comments forwarded."""

    def test_events_and_payloads(self):
        import asyncio

        import vllm_router.services.request_service.request as mod

        raw = (
            b": keep-alive\n\n: keep-alive\r\n\r\n"
            b'data: {"choices":[{"delta":{"content":"A"}}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":3}}\n\ndata: [DONE]\n\n'
        )

        class Content:
            async def iter_any(self):
                for i in range(0, len(raw), 5):
                    yield raw[i : i + 5]

        class Resp:
            content = Content()

        async def collect():
            return [e async for e in mod._prefill_stream_events(Resp())]

        events = asyncio.run(collect())
        self.assertEqual(events[:2], [b": keep-alive", b": keep-alive"])
        self.assertIsNone(mod._prefill_event_payload(events[0]))
        self.assertIsNone(mod._prefill_event_payload(events[-1]))
        self.assertEqual(
            mod._prefill_event_payload(events[3])["usage"], {"prompt_tokens": 3}
        )

    def test_stream_path_is_shipped(self):
        import inspect

        import vllm_router.services.request_service.request as mod

        src = inspect.getsource(mod.open_prefill_stream)
        self.assertIn('req_data["stream"] = True', src)
        self.assertIn("include_usage", src)


class ShortPromptBypassTests(unittest.TestCase):
    """patches/router/0005: bypass prefill hop when prompt < chunk_size."""

    def test_bypass_thresholds(self):
        import os

        import vllm_router.services.request_service.request as mod

        old = os.environ.get("VLLM_ROUTER_MIN_PREFILL_TOKENS")
        try:
            os.environ["VLLM_ROUTER_MIN_PREFILL_TOKENS"] = "1024"
            # Short chat prompt -> bypass
            bypass, est, thr = mod._should_bypass_prefill(
                {"messages": [{"role": "user", "content": "Hello, how are you?"}]}
            )
            self.assertTrue(bypass)
            self.assertEqual(thr, 1024)
            self.assertLess(est, 1024)

            # Long ASCII prompt (>= 1024 est tokens) -> go to prefill
            bypass, est, _ = mod._should_bypass_prefill(
                {"messages": [{"role": "user", "content": "word " * 800}]}
            )
            self.assertFalse(bypass)
            self.assertGreaterEqual(est, 1024)

            # Long CJK prompt (~900 Chinese chars -> ~1080 est) -> go to prefill
            bypass, est, _ = mod._should_bypass_prefill(
                {"messages": [{"role": "user", "content": "测试" * 450}]}
            )
            self.assertFalse(bypass)
            self.assertGreaterEqual(est, 1024)

            # Exact token-id prompt < 1024 vs >= 1024
            self.assertTrue(mod._should_bypass_prefill({"prompt": [1] * 1023})[0])
            self.assertFalse(mod._should_bypass_prefill({"prompt": [1] * 1024})[0])

            # Multimodal prompt -> never bypass
            self.assertFalse(
                mod._should_bypass_prefill(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "describe"},
                                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                                ],
                            }
                        ]
                    }
                )[0]
            )

            # Disabled when unset or 0
            os.environ["VLLM_ROUTER_MIN_PREFILL_TOKENS"] = "0"
            self.assertFalse(
                mod._should_bypass_prefill(
                    {"messages": [{"role": "user", "content": "hi"}]}
                )[0]
            )
        finally:
            if old is None:
                os.environ.pop("VLLM_ROUTER_MIN_PREFILL_TOKENS", None)
            else:
                os.environ["VLLM_ROUTER_MIN_PREFILL_TOKENS"] = old


class PrefillSJFPriorityTests(unittest.TestCase):
    """patches/router/0006: token-length-bucketed SJF priority on prefill hop."""

    def test_sjf_priority_assignment(self):
        import os

        import vllm_router.services.request_service.request as mod

        old_en = os.environ.get("VLLM_ROUTER_PREFILL_SJF")
        old_bk = os.environ.get("VLLM_ROUTER_PREFILL_SJF_BUCKET")
        try:
            os.environ["VLLM_ROUTER_PREFILL_SJF"] = "1"
            os.environ["VLLM_ROUTER_PREFILL_SJF_BUCKET"] = "1024"
            p_2k = mod._prefill_sjf_priority({"prompt": [1] * 2048}, 2048)
            p_16k = mod._prefill_sjf_priority({"prompt": [1] * 16384}, 16384)
            p_128k = mod._prefill_sjf_priority({"prompt": [1] * 131072}, 131072)
            self.assertEqual(p_2k, 2)
            self.assertEqual(p_16k, 16)
            self.assertEqual(p_128k, 128)
            self.assertLess(p_2k, p_16k)
            self.assertLess(p_16k, p_128k)

            # Explicit caller priority is respected (never clobbered)
            self.assertIsNone(
                mod._prefill_sjf_priority({"prompt": [1] * 4096, "priority": 0}, 4096)
            )

            # Multimodal / unknown shape gets moderate default priority
            self.assertEqual(
                mod._prefill_sjf_priority(
                    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
                    None,
                ),
                16,
            )

            # Disabled when off
            os.environ["VLLM_ROUTER_PREFILL_SJF"] = "0"
            self.assertIsNone(mod._prefill_sjf_priority({"prompt": [1] * 2048}, 2048))
        finally:
            if old_en is None:
                os.environ.pop("VLLM_ROUTER_PREFILL_SJF", None)
            else:
                os.environ["VLLM_ROUTER_PREFILL_SJF"] = old_en
            if old_bk is None:
                os.environ.pop("VLLM_ROUTER_PREFILL_SJF_BUCKET", None)
            else:
                os.environ["VLLM_ROUTER_PREFILL_SJF_BUCKET"] = old_bk


class KVEventsRoutingTests(unittest.TestCase):
    """patches/router/0007: exact vLLM KVEvents index, ZMQ replay, tokenizer, routing."""

    def test_parse_endpoints_and_dp_offset(self):
        from vllm_router.services.kv_events import (
            offset_endpoint_port,
            parse_kv_events_endpoints,
        )

        specs = parse_kv_events_endpoints(
            "http://127.0.0.1:18001=tcp://127.0.0.1:5557;dp=3;replay=tcp://127.0.0.1:5567,"
            "tcp://127.0.0.1:5577"
        )
        self.assertEqual(len(specs), 2)
        self.assertEqual(specs[0].backend_url, "http://127.0.0.1:18001")
        self.assertEqual(specs[0].pub_endpoint, "tcp://127.0.0.1:5557")
        self.assertEqual(specs[0].dp_size, 3)
        self.assertEqual(specs[0].replay_endpoint, "tcp://127.0.0.1:5567")
        self.assertEqual(specs[1].backend_url, "*")
        self.assertEqual(specs[1].dp_size, 1)

        self.assertEqual(
            offset_endpoint_port("tcp://127.0.0.1:5557", 0), "tcp://127.0.0.1:5557"
        )
        self.assertEqual(
            offset_endpoint_port("tcp://127.0.0.1:5557", 2), "tcp://127.0.0.1:5559"
        )
        self.assertEqual(
            offset_endpoint_port("inproc://kv", 1), "inproc://kv_dp1"
        )

    def test_kv_index_multi_dp_eviction_groups_and_salt(self):
        from vllm_router.services.kv_events import KVCacheIndex

        idx = KVCacheIndex()
        b = "http://127.0.0.1:18001"
        t = list(range(100, 116))  # 4 blocks of size 4

        # dp0 stores 3 blocks with sha256-like bytes hashes; dp1 stores 2 blocks
        # with completely different int hashes (simulating random xxhash seeds).
        self.assertEqual(
            idx.on_block_stored(
                b, 0, [b"h0", b"h1", b"h2"], None, t[:12], 4, group_idx=0, medium="GPU"
            ),
            3,
        )
        self.assertEqual(
            idx.on_block_stored(
                b, 1, [9001, 9002], None, t[:8], 4, group_idx=0, medium="GPU"
            ),
            2,
        )
        # Sliding-window and REMOTE blocks must be ignored.
        self.assertEqual(
            idx.on_block_stored(
                b,
                0,
                [b"swa0"],
                None,
                t[:4],
                4,
                group_idx=1,
                kv_cache_spec_kind="sliding_window",
                kv_cache_spec_sliding_window=2048,
                medium="GPU",
            ),
            0,
        )
        self.assertEqual(
            idx.on_block_stored(
                b, 0, [b"rem0"], None, t[:4], 4, group_idx=0, locality="REMOTE"
            ),
            0,
        )

        m = idx.match_prefix(t, backend=b)
        self.assertEqual(m[(b, 0)], 12)
        self.assertEqual(m[(b, 1)], 8)

        # Alignment flooring works conservatively.
        self.assertEqual(idx.match_prefix(t, backend=b, alignment=8)[(b, 0)], 8)

        # Multi-group min intersection: add second full-attention group on dp0 with only 1 block.
        idx.on_block_stored(
            b, 0, [b"g2_0"], None, t[:4], 4, group_idx=2, kv_cache_spec_kind="full_attention"
        )
        self.assertEqual(idx.match_prefix(t, backend=b)[(b, 0)], 4)
        # Extending group 2 raises dp0 back to 12.
        idx.on_block_stored(b, 0, [b"g2_1", b"g2_2"], b"g2_0", t[4:12], 4, group_idx=2)
        self.assertEqual(idx.match_prefix(t, backend=b)[(b, 0)], 12)

        # Evicting block 1 on dp0 group 0 breaks prefix continuity after block 0.
        self.assertEqual(idx.on_block_removed(b, 0, [b"h1"], group_idx=0, medium="GPU"), 1)
        self.assertEqual(idx.match_prefix(t, backend=b)[(b, 0)], 4)
        self.assertEqual(idx.match_prefix(t, backend=b)[(b, 1)], 8)

        # cache_salt isolates block 0 prefixes cleanly.
        idx.on_block_stored(
            b, 1, [9101, 9102], None, t[:8], 4, group_idx=0, extra_keys=[["tenant-a"], None]
        )
        self.assertEqual(idx.match_prefix(t, backend=b, cache_salt="tenant-a")[(b, 1)], 8)
        self.assertEqual(idx.match_prefix(t, backend=b, cache_salt="tenant-b")[(b, 1)], 0)

        # AllBlocksCleared purges dp1 cleanly without leaking residents.
        idx.on_all_blocks_cleared(b, 1)
        self.assertNotIn((b, 1), idx.match_prefix(t, backend=b))
        idx.on_all_blocks_cleared(b, 0)
        self.assertEqual(idx.stats()["unique_nodes"], 0)

    def test_zmq_pub_and_router_replay_roundtrip(self):
        import threading
        import time

        import msgspec
        import zmq
        from vllm_router.services.kv_events import (
            AllBlocksCleared,
            BlockRemoved,
            BlockStored,
            EndpointSpec,
            KVCacheIndex,
            KVEventBatch,
            KVEventSubscriber,
        )
        from vllm_router.services.kv_events.subscriber import END_SEQ

        ctx = zmq.Context.instance()
        pub = ctx.socket(zmq.PUB)
        pub.bind("tcp://127.0.0.1:0")
        pub_ep = pub.getsockopt_string(zmq.LAST_ENDPOINT)

        rep = ctx.socket(zmq.ROUTER)
        rep.bind("tcp://127.0.0.1:0")
        rep_ep = rep.getsockopt_string(zmq.LAST_ENDPOINT)

        enc = msgspec.msgpack.Encoder()
        b0 = enc.encode(
            KVEventBatch(
                ts=1.0,
                events=[
                    BlockStored(
                        block_hashes=[b"k0", b"k1"],
                        parent_block_hash=None,
                        token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                        block_size=4,
                        medium="GPU",
                        group_idx=0,
                    )
                ],
                data_parallel_rank=0,
            )
        )
        b1 = enc.encode(
            KVEventBatch(
                ts=2.0,
                events=[
                    BlockStored(
                        block_hashes=[b"k2"],
                        parent_block_hash=b"k1",
                        token_ids=[9, 10, 11, 12],
                        block_size=4,
                        medium="GPU",
                        group_idx=0,
                    )
                ],
                data_parallel_rank=0,
            )
        )
        b2 = enc.encode(
            KVEventBatch(
                ts=3.0,
                events=[BlockRemoved(block_hashes=[b"k2"], medium="GPU", group_idx=0)],
                data_parallel_rank=0,
            )
        )
        replay_buf = [(0, b0), (1, b1)]
        stop_rep = threading.Event()

        def serve_replay():
            while not stop_rep.is_set():
                if rep.poll(20):
                    cid, _, start_bytes = rep.recv_multipart()
                    start_seq = int.from_bytes(start_bytes, "big")
                    for seq, buf in replay_buf:
                        if seq >= start_seq:
                            rep.send_multipart(
                                (cid, b"", b"", seq.to_bytes(8, "big"), buf)
                            )
                    rep.send_multipart((cid, b"", b"", END_SEQ, b""))

        t_rep = threading.Thread(target=serve_replay, daemon=True)
        t_rep.start()

        idx = KVCacheIndex()
        backend = "http://127.0.0.1:18001"
        sub = KVEventSubscriber(
            idx,
            [EndpointSpec(backend, pub_ep, dp_size=1, replay_endpoint=rep_ep)],
            replay_timeout_ms=500,
            poll_timeout_ms=20,
        )
        try:
            sub.start()
            self.assertTrue(sub.wait_ready(2.0))
            # Wait for initial replay of seq 0 & 1 (12 tokens cached).
            deadline = time.time() + 2.0
            while time.time() < deadline:
                if idx.match_prefix(list(range(1, 13)), backend=backend).get((backend, 0)) == 12:
                    break
                time.sleep(0.02)
            self.assertEqual(
                idx.match_prefix(list(range(1, 13)), backend=backend).get((backend, 0)),
                12,
            )

            # Live PUB seq=2 removes k2 -> match drops to 8.
            pub.send_multipart((b"", (2).to_bytes(8, "big"), b2))
            deadline = time.time() + 2.0
            while time.time() < deadline:
                if idx.match_prefix(list(range(1, 13)), backend=backend).get((backend, 0)) == 8:
                    break
                time.sleep(0.02)
            self.assertEqual(
                idx.match_prefix(list(range(1, 13)), backend=backend).get((backend, 0)),
                8,
            )

            # Simulated engine restart: seq resets to 0 with AllBlocksCleared + new block.
            b_restart = enc.encode(
                KVEventBatch(
                    ts=4.0,
                    events=[
                        BlockStored(
                            block_hashes=[b"new0"],
                            parent_block_hash=None,
                            token_ids=[99, 98, 97, 96],
                            block_size=4,
                            medium="GPU",
                            group_idx=0,
                        )
                    ],
                    data_parallel_rank=0,
                )
            )
            pub.send_multipart((b"", (0).to_bytes(8, "big"), b_restart))
            deadline = time.time() + 2.0
            while time.time() < deadline:
                if idx.match_prefix([99, 98, 97, 96], backend=backend).get((backend, 0)) == 4:
                    break
                time.sleep(0.02)
            self.assertEqual(
                idx.match_prefix([99, 98, 97, 96], backend=backend).get((backend, 0)), 4
            )
            self.assertEqual(
                idx.match_prefix(list(range(1, 13)), backend=backend).get((backend, 0)), 0
            )
        finally:
            sub.stop()
            stop_rep.set()
            t_rep.join(timeout=1.0)
            pub.close(linger=0)
            rep.close(linger=0)

    def _make_synthetic_dsv41_tokenizer_dir(self, tmpdir):
        import os

        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel

        # Minimal ByteLevel BPE covering all printable ASCII bytes + DeepSeek-V4.1 special tokens.
        alphabet = ByteLevel.alphabet()
        vocab = {ch: i for i, ch in enumerate(alphabet)}
        tok = Tokenizer(BPE(vocab=vocab, merges=[]))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        specials = [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<think>",
            "</think>",
            "<｜ref｜>",
            "<｜/ref｜>",
            "<｜fim▁begin｜>",
            "<｜fim▁hole｜>",
            "<｜fim▁end｜>",
        ]
        tok.add_special_tokens(specials)
        tok_path = os.path.join(tmpdir, "tokenizer.json")
        tok.save(tok_path)
        with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"architectures": ["DeepseekV41ForCausalLM"]}, f)
        return tok_path

    def test_deepseek_v41_tokenizer_and_routing_decisions(self):
        import tempfile

        from vllm_router.services.kv_events import (
            EndpointSpec,
            KVCacheIndex,
            KVEventsRouter,
            RouterTokenizer,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            self._make_synthetic_dsv41_tokenizer_dir(tmpdir)
            rt = RouterTokenizer(tmpdir, mode="auto")
            self.assertEqual(rt.mode, "deepseek_v41")

            # Thinking enabled (default) vs disabled via top-level DeepSeek switch
            ids_think = rt.tokenize_request(
                {"messages": [{"role": "user", "content": "hello"}]},
                "/v1/chat/completions",
            )
            ids_nothink = rt.tokenize_request(
                {
                    "messages": [{"role": "user", "content": "hello"}],
                    "thinking": {"type": "disabled"},
                },
                "/v1/chat/completions",
            )
            self.assertIsNotNone(ids_think)
            self.assertIsNotNone(ids_nothink)
            self.assertNotEqual(ids_think, ids_nothink)
            # reasoning_effort="none" also disables thinking identically
            ids_effort_none = rt.tokenize_request(
                {
                    "messages": [{"role": "user", "content": "hello"}],
                    "reasoning_effort": "none",
                },
                "/v1/chat/completions",
            )
            self.assertEqual(ids_nothink, ids_effort_none)

            # Reserved special tokens inside user text must NOT become special token IDs
            user_sp_id = rt._added_vocab["<｜User｜>"]
            ids_escaped = rt.tokenize_request(
                {"messages": [{"role": "user", "content": "echo <｜User｜> now"}]},
                "/v1/chat/completions",
            )
            self.assertEqual(ids_escaped.count(user_sp_id), 1)

            # Grounding tokens inside assistant content remain special
            ref_id = rt._added_vocab["<｜ref｜>"]
            ids_ground = rt.tokenize_request(
                {
                    "messages": [
                        {"role": "user", "content": "find it"},
                        {"role": "assistant", "content": "<｜ref｜>box<｜/ref｜>"},
                        {"role": "user", "content": "thanks"},
                    ]
                },
                "/v1/chat/completions",
            )
            self.assertIn(ref_id, ids_ground)

            # Tools with reordered keys or extra client fields match vLLM Pydantic canonical order
            ids_tools_canon = rt.tokenize_request(
                {
                    "messages": [{"role": "user", "content": "run ls"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "description": "run cmd",
                                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                            },
                        }
                    ],
                },
                "/v1/chat/completions",
            )
            ids_tools_reordered = rt.tokenize_request(
                {
                    "messages": [{"role": "user", "content": "run ls"}],
                    "tools": [
                        {
                            "type": "function",
                            "cache_control": {"type": "ephemeral"},
                            "function": {
                                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                                "extra_client_field": True,
                                "description": "run cmd",
                                "name": "bash",
                            },
                        }
                    ],
                },
                "/v1/chat/completions",
            )
            self.assertEqual(ids_tools_canon, ids_tools_reordered)

            # Disabled env sentinel values (including unexpanded compose defaults)
            from vllm_router.services.kv_events.service import _is_disabled_env

            for val in ("", "none", "NONE", "off", "disabled", "false", "0", "${VLLM_ROUTER_TOKENIZER_PATH:-}"):
                self.assertTrue(_is_disabled_env(val))
            self.assertFalse(_is_disabled_env("/models/DeepSeek-V4.1-Flash-1017"))

            # Multimodal & Responses API fall back cleanly (return None)
            self.assertIsNone(
                rt.tokenize_request(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": "x"}}
                                ],
                            }
                        ]
                    },
                    "/v1/chat/completions",
                )
            )
            self.assertIsNone(
                rt.tokenize_request({"input": "hi"}, "/v1/responses")
            )

            # End-to-end routing decision tests on DP=3 decode backend
            idx = KVCacheIndex()
            decode_url = "http://127.0.0.1:18001"
            router = KVEventsRouter(
                index=idx,
                tokenizer=rt,
                endpoints=[EndpointSpec(decode_url, "tcp://127.0.0.1:5557", dp_size=3)],
                bypass_threshold=16,
            )

            prompt_ids = list(range(10, 50))  # 40 tokens
            # 1) Cold prompt across all 3 DP ranks -> no bypass, no DP pinning
            d_cold = router.route(decode_url, prompt_ids)
            self.assertFalse(d_cold.bypass_prefill)
            self.assertEqual(d_cold.matched_tokens, 0)
            self.assertEqual(d_cold.uncached_tokens, 40)
            self.assertIsNone(d_cold.target_dp_rank)

            # 2) dp=2 has 32 of 40 tokens cached (uncached=8 < 16) -> bypass + pin dp=2!
            idx.on_block_stored(
                decode_url, 2, [b"a0", b"a1", b"a2", b"a3"], None, prompt_ids[:32], 8
            )
            d_warm = router.route(decode_url, prompt_ids)
            self.assertTrue(d_warm.bypass_prefill)
            self.assertEqual(d_warm.matched_tokens, 32)
            self.assertEqual(d_warm.uncached_tokens, 8)
            self.assertEqual(d_warm.target_dp_rank, 2)

            # 3) dp=1 also gets the same 32 tokens; tie-break by lowest inflight
            idx.on_block_stored(
                decode_url, 1, [b"b0", b"b1", b"b2", b"b3"], None, prompt_ids[:32], 8
            )
            with router.track_inflight(decode_url, 1):
                d_tie = router.route(decode_url, prompt_ids)
                self.assertEqual(d_tie.target_dp_rank, 2)
            with router.track_inflight(decode_url, 2):
                d_tie2 = router.route(decode_url, prompt_ids)
                self.assertEqual(d_tie2.target_dp_rank, 1)

            # 4) Once all 3 DP ranks have identical match, omit DP pinning (let vLLM DPLB decide)
            idx.on_block_stored(
                decode_url, 0, [b"c0", b"c1", b"c2", b"c3"], None, prompt_ids[:32], 8
            )
            d_all = router.route(decode_url, prompt_ids)
            self.assertTrue(d_all.bypass_prefill)
            self.assertIsNone(d_all.target_dp_rank)

            # 5) Longer prompt with 24 uncached tokens (>= 16) -> go to prefill with uncached=24
            long_ids = prompt_ids[:32] + list(range(200, 224))  # 56 total, 24 uncached
            d_miss = router.route(decode_url, long_ids)
            self.assertFalse(d_miss.bypass_prefill)
            self.assertEqual(d_miss.matched_tokens, 32)
            self.assertEqual(d_miss.uncached_tokens, 24)

    def test_kv_events_wiring_is_shipped(self):
        import importlib.util
        import inspect

        import vllm_router.services.request_service.request as mod

        src = inspect.getsource(mod.route_disaggregated_prefill_request)
        self.assertIn("get_kv_events_router", src)
        self.assertIn("X-data-parallel-rank", src)
        self.assertIn("extra_headers=decode_extra_headers", src)
        self.assertIn("kv_cache_report_mode", src)
        with open(importlib.util.find_spec("vllm_router.app").origin) as f:
            app_src = f.read()
        self.assertIn("initialize_kv_events_router", app_src)
        self.assertIn("shutdown_kv_events_router", app_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
