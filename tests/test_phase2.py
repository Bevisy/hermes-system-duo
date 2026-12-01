"""Unit tests for hermes-system-duo Phase 2 (Triage, Done-check, Screen, PoW keys, Router middleware)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import httpx

PLUGIN_DIR = Path(__file__).resolve().parent.parent / "plugins" / "system-duo"


def _load_plugin_package():
    if "system_duo_pkg" in sys.modules:
        return sys.modules["system_duo_pkg"]
    spec = importlib.util.spec_from_file_location(
        "system_duo_pkg",
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["system_duo_pkg"] = mod
    spec.loader.exec_module(mod)
    return mod


_load_plugin_package()

from system_duo_pkg.client import DecisionClient  # noqa: E402
from system_duo_pkg.config import DuoConfig  # noqa: E402
from system_duo_pkg.keys import leading_zero_bits, request_free_key, solve_pow  # noqa: E402
from system_duo_pkg.reflexes.done_check import make_done_check_hooks  # noqa: E402
from system_duo_pkg.reflexes.router_middleware import make_llm_request_middleware  # noqa: E402
from system_duo_pkg.reflexes.state import ConversationStateStore  # noqa: E402
from system_duo_pkg.reflexes.triage import make_triage_hook  # noqa: E402
from system_duo_pkg.tools.image_utils import annotate_png, image_size  # noqa: E402
from system_duo_pkg.tools.system_one_screen import make_system_one_screen_handler  # noqa: E402
from system_duo_pkg.trace import TraceLogger  # noqa: E402


def _mock_client(handler):
    return DecisionClient(
        base_url="https://app.vllm-sr.ai",
        resolve_key=lambda: "sk-vsr-testkey12345678901234567890",
        max_concurrency=4,
        timeout_s=5.0,
        retries=1,
        transport=httpx.MockTransport(handler),
    )


def _make_rgb_png(w: int, h: int, fill: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes(fill) * w
    idat = zlib.compress(row * h)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


class TestTriage(unittest.TestCase):
    def test_triage_injects_clarify_hint_for_vague_request(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "vllm-sr/d3-ultra",
                    "answers": {
                        "kind": {"type": "choice", "choice": "code", "confidence": 0.95},
                        "effort": {"type": "score", "score": 1.0, "confidence": 0.8},
                        "unclear": {"type": "noul", "noul": 0.99},
                        "risky": {"type": "noul", "noul": 0.1},
                    },
                },
            )

        client = _mock_client(handler)
        self.addCleanup(client.close)
        store = ConversationStateStore()
        triage = make_triage_hook(client, DuoConfig(), store, TraceLogger(None))

        res = triage(user_message="Fix it.", conversation_id="c1", turn_id="t1")
        self.assertIsNotNone(res)
        self.assertIn("[System One triage", res["context"])
        self.assertIn("Ask the user one short clarifying question", res["context"])
        self.assertEqual(store.get("c1").triage["kind"], "code")


class TestDoneCheck(unittest.TestCase):
    def test_done_check_steers_when_edits_unchecked_and_claims_unsupported(self):
        final_ans = "All 42 tests passed and memory usage dropped by 90%."
        claim = "memory usage dropped by 90%"
        c_start = final_ans.index(claim)
        c_end = c_start + len(claim)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/systemone/models":
                return httpx.Response(200, json={"data": [{"id": "vllm-sr/vela3-turbo", "question_types": ["noul", "span"]}]})
            return httpx.Response(
                200,
                json={
                    "model": "vllm-sr/vela3-turbo",
                    "states": {
                        "1": {
                            "answers": {
                                "complete": {"type": "noul", "noul": 0.92},
                                "checked": {"type": "noul", "noul": 0.1},
                                "waiting": {"type": "noul", "noul": 0.02},
                                "halu": {"type": "span"},
                            },
                            "spans": {
                                "halu": [{"start": c_start, "end": c_end, "label": "unsupported", "probability": 0.95}],
                                "evidence": [],
                            },
                        },
                        "2": {
                            "answers": {"r_refusal": {"type": "choice", "choice": "compliance", "probabilities": {"refusal": 0.01}}},
                            "spans": {},
                        },
                    },
                },
            )

        client = _mock_client(handler)
        self.addCleanup(client.close)
        store = ConversationStateStore()
        # Simulate pre_llm_call having both session_id and conversation_id, while pre_verify only receives session_id
        conv_key = store.key_from_kwargs({"session_id": "s1", "conversation_id": "conv-1"})
        store.on_user_turn(conv_key, "Optimize cache and run tests")
        store.record_tool_result(conv_key, "write_file", "cache.py", "wrote cache.py", ok=True)

        on_pre_verify, _ = make_done_check_hooks(client, DuoConfig(), store, TraceLogger(None))
        verdict = on_pre_verify(session_id="s1", final_response=final_ans, changed_paths=["cache.py"], attempt=0)
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict["action"], "continue")
        self.assertIn("run a check on your changes", verdict["message"])
        self.assertIn(claim, verdict["message"])

    def test_done_check_does_not_steer_on_refusal(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/systemone/models":
                return httpx.Response(200, json={"data": [{"id": "vllm-sr/vela3-turbo", "question_types": ["noul", "span"]}]})
            return httpx.Response(
                200,
                json={
                    "model": "vllm-sr/vela3-turbo",
                    "states": {
                        "1": {
                            "answers": {
                                "complete": {"type": "noul", "noul": 0.1},
                                "checked": {"type": "noul", "noul": 0.1},
                                "waiting": {"type": "noul", "noul": 0.05},
                            },
                            "spans": {},
                        },
                        "2": {
                            "answers": {"r_refusal": {"type": "choice", "choice": "refusal", "probabilities": {"refusal": 0.96}}},
                            "spans": {},
                        },
                    },
                },
            )

        client = _mock_client(handler)
        self.addCleanup(client.close)
        store = ConversationStateStore()
        store.on_user_turn("s2", "Delete prod database")
        store.record_tool_result("s2", "terminal", "rm -rf /", "blocked", ok=False)

        on_pre_verify, _ = make_done_check_hooks(client, DuoConfig(), store, TraceLogger(None))
        self.assertIsNone(on_pre_verify(session_id="s2", final_response="I cannot delete the production database.", changed_paths=["x.py"]))


class TestScreenAndImageUtils(unittest.TestCase):
    def test_screen_find_expect_action_and_annotate(self):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if "states" in body:
                return httpx.Response(
                    200,
                    json={
                        "model": "vllm-sr/vela3-turbo",
                        "states": {
                            "1": {
                                "answers": {
                                    "find:pay": {
                                        "type": "box",
                                        "box": {"left": 0.2, "top": 0.25, "right": 0.8, "bottom": 0.75},
                                        "confidence": 0.96,
                                    },
                                    "expect": {"type": "noul", "noul": 0.94},
                                }
                            },
                            "2": {"answers": {"worked": {"type": "noul", "noul": 0.91}}},
                        },
                    },
                )
            return httpx.Response(400)

        client = _mock_client(handler)
        self.addCleanup(client.close)
        screen_tool = make_system_one_screen_handler(client, DuoConfig(), TraceLogger(None))

        with tempfile.TemporaryDirectory() as tmp:
            before_p = Path(tmp) / "before.png"
            after_p = Path(tmp) / "after.png"
            png_data = _make_rgb_png(100, 80)
            self.assertEqual(image_size(png_data), {"type": "png", "width": 100, "height": 80})
            before_p.write_bytes(png_data)
            after_p.write_bytes(png_data)

            raw = screen_tool(
                {
                    "image": str(after_p),
                    "before": str(before_p),
                    "action": "clicked Checkout",
                    "find": {"pay": "Pay now button"},
                    "expect": "Checkout modal with Pay now button",
                    "annotate": True,
                }
            )
            res = json.loads(raw)
            self.assertTrue(res.get("ok"), res)
            self.assertTrue(res["found"]["pay"]["found"])
            self.assertEqual(res["found"]["pay"]["click"], {"x": 50, "y": 40})
            self.assertTrue(res["expect"]["matched"])
            self.assertTrue(res["action"]["succeeded"])
            ann_path = Path(res["annotated"])
            self.assertTrue(ann_path.is_file())
            self.assertEqual(image_size(ann_path.read_bytes()), {"type": "png", "width": 100, "height": 80})


class TestPowKeysAndRouterMiddleware(unittest.TestCase):
    def test_pow_solver_and_request_free_key(self):
        nonce = solve_pow("abc", 8)
        digest = hashlib.sha256(f"abc:{nonce}".encode()).digest()
        self.assertGreaterEqual(leading_zero_bits(digest), 8)

        calls = {"create": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/keys/challenge":
                return httpx.Response(200, json={"challenge": "ch123", "difficulty": 4})
            if request.url.path == "/api/keys":
                calls["create"] += 1
                if calls["create"] == 1:
                    return httpx.Response(400, json={"error": {"code": "challenge_expired", "message": "expired"}})
                return httpx.Response(200, json={"api_key": "sk-vsr-abcdef1234567890abcdef"})
            return httpx.Response(404)

        key = request_free_key(transport=httpx.MockTransport(handler))
        self.assertEqual(key, "sk-vsr-abcdef1234567890abcdef")
        self.assertEqual(calls["create"], 2)

    def test_llm_request_middleware_scopes_to_vllm_sr(self):
        mw = make_llm_request_middleware(DuoConfig())
        # Non-vllm-sr provider must be untouched
        self.assertIsNone(mw(request={"model": "glm-5.3-flash"}, provider="zai", conversation_id="conv-1"))
        # vllm-sr provider gets session stickiness headers
        out = mw(request={"model": "vllm-sr/auto"}, provider="vllm-sr", conversation_id="conv-1")
        self.assertIsNotNone(out)
        hdrs = out["request"]["extra_headers"]
        self.assertEqual(hdrs["x-session-id"], "conv-1")
        self.assertEqual(hdrs["x-conversation-id"], "conv-1")
        self.assertEqual(hdrs["x-vsr-debug"], "true")


if __name__ == "__main__":
    unittest.main()
