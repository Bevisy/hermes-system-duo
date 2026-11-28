"""Unit tests for Phase 3: tolerant rubric parser, image-batch box/annotate, and RPC/events."""

from __future__ import annotations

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
from system_duo_pkg.tools.image_utils import image_size  # noqa: E402
from system_duo_pkg.tools.rubric import parse_rubric  # noqa: E402
from system_duo_pkg.tools.system_one import make_system_one_handler  # noqa: E402
from system_duo_pkg.trace import TraceLogger  # noqa: E402


def _make_rgb_png(w: int, h: int) -> bytes:
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    row = bytes([0]) + bytes((255, 255, 255)) * w
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b"")


class TestRubricParser(unittest.TestCase):
    def test_aliases_and_list_and_double_json(self):
        raw = json.dumps(
            json.dumps(
                [
                    {"id": "urgent", "type": "yes_no", "question": "Is this urgent?"},
                    {"id": "cat", "type": "classification", "options": ["bug", "feature"]},
                    {"id": "tags", "type": "spans", "labels": "ERR: error code; PROD: product", "threshold": 60},
                    {"id": "where", "bbox": {"target": "the red spike"}},
                ]
            )
        )
        q, notes = parse_rubric(raw)
        self.assertEqual(q["urgent"]["type"], "noul")
        self.assertEqual(q["urgent"]["instructions"], "Is this urgent?")
        self.assertEqual(q["cat"]["type"], "choice")
        self.assertEqual(set(q["cat"]["criteria"].keys()), {"bug", "feature"})
        self.assertEqual(q["tags"]["type"], "span")
        self.assertAlmostEqual(q["tags"]["threshold"], 0.6)
        self.assertEqual(q["where"]["type"], "box")
        self.assertTrue(len(notes) >= 2)


class TestImageBatchAndEmit(unittest.TestCase):
    def test_system_one_image_batch_box_annotate_and_emit(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "vllm-sr/d3-ultra",
                    "answers": {
                        "spike": {"type": "box", "box": {"left": 0.1, "top": 0.1, "right": 0.5, "bottom": 0.5}, "confidence": 0.92}
                    },
                },
            )

        client = DecisionClient(
            base_url="https://app.vllm-sr.ai",
            resolve_key=lambda: "sk-vsr-testkey12345678901234567890",
            transport=httpx.MockTransport(handler),
        )
        self.addCleanup(client.close)

        emitted: list[tuple[str | None, dict]] = []
        tool = make_system_one_handler(client, DuoConfig(), TraceLogger(None), emit=lambda sid, rec: emitted.append((sid, rec)))

        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "chart.png"
            img.write_bytes(_make_rgb_png(60, 40))
            out_jsonl = Path(tmp) / "res.jsonl"
            res = json.loads(
                tool(
                    {
                        "images": [str(img)],
                        "questions": {"spike": {"type": "bbox", "target": "the spike"}},
                        "annotate": True,
                        "output": str(out_jsonl),
                    },
                    session_id="sess-42",
                )
            )
            self.assertTrue(res.get("ok"), res)
            self.assertEqual(res["summary"]["spike"], {"type": "box", "found": 1, "of": 1})
            self.assertEqual(len(res["annotated"]["files"]), 1)
            ann = Path(res["annotated"]["files"][0])
            self.assertTrue(ann.is_file())
            self.assertEqual(image_size(ann.read_bytes()), {"type": "png", "width": 60, "height": 40})
            self.assertEqual(len(emitted), 1)
            self.assertEqual(emitted[0][0], "sess-42")


if __name__ == "__main__":
    unittest.main()
