"""Model-facing `system_one_screen` tool: visual grounding and action verification for computer use."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

from ..client import DecisionClient, DecisionError, compact_answer, unavailable, unavailable_text, yes
from ..config import DuoConfig
from ..trace import TraceLogger, clip
from .image_utils import annotate_png, image_size
from .rubric import parse_rubric
from .system_one import _check_read, _check_write, _resolve_cwd

SCREEN_TOOL = "system_one_screen"
FOUND_AT = 0.4
_DEFAULT_MAX_BYTES = 8_000_000
_MODEL_MAX_BYTES = {"vllm-sr/d3-ultra": 16_777_216, "vllm-sr/vela3-turbo": 8_000_000}
_MIME = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}
_ALIASES = {
    "find": ("targets", "locate", "where"),
    "check": ("checks", "questions"),
    "expect": ("expected",),
    "before": ("before_image", "previous", "previous_image"),
    "action": ("last_action",),
}


def _pick_arg(args: dict[str, Any], key: str) -> Any:
    if key in args and args[key] not in (None, ""):
        return args[key]
    for alias in _ALIASES.get(key, ()):
        if alias in args and args[alias] not in (None, ""):
            return args[alias]
    return None


def _parse_targets(raw: Any) -> dict[str, str]:
    if raw in (None, ""):
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = [raw]
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, list):
        out: dict[str, str] = {}
        for item in raw:
            if isinstance(item, dict):
                tid = str(item.get("id") or item.get("name") or item.get("what") or item.get("description") or "target")
                what = str(item.get("instructions") or item.get("what") or item.get("description") or item.get("text") or tid)
                out[tid] = what
            else:
                s = str(item)
                out[clip(s, 80)] = s
        return out
    if isinstance(raw, dict):
        return {str(k): (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) for k, v in raw.items()}
    raise ValueError('find must be {"id": "what to locate"} or a list of descriptions')


def _read_shot(cwd: Path, rel_path: str, label: str, max_bytes: int) -> dict[str, Any]:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"{label} must be the path of a screenshot")
    full = (cwd / rel_path).resolve()
    if not full.is_file():
        raise ValueError(f"{label} file does not exist: {rel_path}")
    if err := _check_read(full):
        raise ValueError(err)
    data = full.read_bytes()
    if len(data) > max_bytes:
        raise ValueError(f"{label} is {len(data) / 1e6:.1f} MB, exceeding model limit of {max_bytes / 1e6:.1f} MB")
    size = image_size(data)
    if not size:
        raise ValueError(f"{rel_path} is not a valid PNG, JPEG, or WebP image")
    data_url = f"data:{_MIME[size['type']]};base64,{base64.b64encode(data).decode('ascii')}"
    return {"path": full, "shown": rel_path, "bytes": data, "size": size, "url": data_url}


def make_system_one_screen_handler(client: DecisionClient, config: DuoConfig, trace: TraceLogger):
    """Build the Hermes tool handler for `system_one_screen`."""

    def handle_screen(args: dict[str, Any], **kwargs: Any) -> str:
        started = time.perf_counter()
        try:
            cwd = _resolve_cwd()
            model = str(args.get("model") or config.span_model)
            max_bytes = _MODEL_MAX_BYTES.get(model, _DEFAULT_MAX_BYTES)

            shot = _read_shot(cwd, str(args.get("image") or ""), "image", max_bytes)
            find_targets = _parse_targets(_pick_arg(args, "find"))
            raw_checks = _pick_arg(args, "check")
            if isinstance(raw_checks, str):
                raw_checks = json.loads(raw_checks)
            expect = _pick_arg(args, "expect")
            before_path = _pick_arg(args, "before")
            action_desc = _pick_arg(args, "action")

            if not find_targets and not raw_checks and not expect and not before_path:
                return json.dumps({"error": "provide at least one of: find, check, expect, or before"})

            before_shot = _read_shot(cwd, str(before_path), "before", max_bytes) if before_path else None

            # Main questions over the current screenshot
            questions: dict[str, Any] = {}
            for tid, what in find_targets.items():
                questions[f"find:{tid}"] = {"type": "box", "instructions": what}
            if isinstance(raw_checks, dict) and raw_checks:
                norm_checks, _ = parse_rubric(raw_checks)
                for cid, meta in norm_checks.items():
                    wire = {k: v for k, v in meta.items() if not k.startswith("_") and k != "signal"}
                    questions[f"check:{cid}"] = wire
            if expect:
                questions["expect"] = {"type": "noul", "instructions": f"Does this screenshot show: {expect}?"}

            inputs: list[dict[str, Any]] = []
            if questions:
                inputs.append({"state": "Inspect this screenshot.", "images": [shot["url"]], "questions": questions})
            if before_shot is not None:
                act_text = str(action_desc or "the last step of the task")
                inputs.append(
                    {
                        "state": f"Image 1 is BEFORE the action. Image 2 is AFTER the action: {act_text}.",
                        "images": [before_shot["url"], shot["url"]],
                        "questions": {
                            "worked": {
                                "type": "noul",
                                "instructions": f"Did the action ({act_text}) succeed based on comparing the before and after screenshots?",
                            }
                        },
                    }
                )

            response = client.ask_all(inputs, model=model, timeout_s=config.timeout_s, retries=2)
            w, h = shot["size"]["width"], shot["size"]["height"]

            found_out: dict[str, Any] = {}
            checks_out: dict[str, Any] = {}
            expect_out: dict[str, Any] | None = None
            action_out: dict[str, Any] | None = None

            ans_idx = 0
            if questions:
                main_ans = response["answers"][ans_idx]
                ans_idx += 1
                for tid, what in find_targets.items():
                    raw_a = main_ans.get(f"find:{tid}") or {}
                    if raw_a.get("error"):
                        found_out[tid] = {"what": what, "found": False, "error": str(raw_a.get("error"))}
                        continue
                    conf = round(float(raw_a.get("confidence", 0.0)), 3)
                    box = raw_a.get("box") or {}
                    is_found = bool(box) and conf >= FOUND_AT
                    if is_found:
                        left = max(0, min(w - 1, round(float(box.get("left", 0.0)) * w)))
                        top = max(0, min(h - 1, round(float(box.get("top", 0.0)) * h)))
                        right = max(left, min(w - 1, round(float(box.get("right", 0.0)) * w)))
                        bottom = max(top, min(h - 1, round(float(box.get("bottom", 0.0)) * h)))
                        cx = max(0, min(w - 1, round((left + right) / 2)))
                        cy = max(0, min(h - 1, round((top + bottom) / 2)))
                        found_out[tid] = {
                            "what": what,
                            "found": True,
                            "confidence": conf,
                            "pixels": {"left": left, "top": top, "right": right, "bottom": bottom},
                            "click": {"x": cx, "y": cy},
                        }
                    else:
                        found_out[tid] = {"what": what, "found": False, "confidence": conf}
                if isinstance(raw_checks, dict):
                    for cid in raw_checks:
                        checks_out[str(cid)] = compact_answer(main_ans.get(f"check:{cid}"))
                if expect:
                    p_exp = yes(main_ans.get("expect"))
                    expect_out = {
                        "expected": str(expect),
                        "matched": (p_exp >= 0.5) if p_exp is not None else None,
                        "probability": round(p_exp, 3) if p_exp is not None else None,
                    }

            if before_shot is not None:
                act_ans = response["answers"][ans_idx]
                p_work = yes(act_ans.get("worked"))
                action_out = {
                    "action": str(action_desc or "last step"),
                    "succeeded": (p_work >= 0.5) if p_work is not None else None,
                    "probability": round(p_work, 3) if p_work is not None else None,
                }

            # Optional PNG annotation
            annotated_out: str | None = None
            annotate_note: str | None = None
            ann_arg = args.get("annotate")
            if ann_arg not in (None, False, "false", "") and found_out:
                boxes = [v["pixels"] for v in found_out.values() if v.get("found") and v.get("pixels")]
                pts = [(v["click"]["x"], v["click"]["y"]) for v in found_out.values() if v.get("found") and v.get("click")]
                if boxes:
                    png_bytes, ann_err = annotate_png(shot["bytes"], boxes, pts)
                    if ann_err:
                        annotate_note = f"could not annotate screenshot: {ann_err}"
                    elif png_bytes is not None:
                        if ann_arg is True or str(ann_arg).lower() == "true":
                            target = shot["path"].with_name(f"{shot['path'].stem}.annotated.png")
                        else:
                            cand = (cwd / str(ann_arg)).resolve()
                            if cand.is_dir() or str(ann_arg).endswith(("/", "\\")):
                                target = cand / f"{shot['path'].stem}.annotated.png"
                            else:
                                target = cand.with_suffix(".png")
                        protected = {shot["path"], *([before_shot["path"]] if before_shot else [])}
                        if target in protected:
                            target = shot["path"].with_name(f"{shot['path'].stem}.annotated.png")
                        if w_err := _check_write(target):
                            annotate_note = f"could not write annotated copy: {w_err}"
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(png_bytes)
                            annotated_out = str(target)

            elapsed_s = round(time.perf_counter() - started, 2)
            trace.write(
                {
                    "ev": "s1",
                    "reflex": "screen",
                    "image": shot["shown"],
                    "model": response["model"],
                    "seconds": elapsed_s,
                    "found": sum(1 for v in found_out.values() if v.get("found")),
                }
            )
            return json.dumps(
                {
                    "ok": True,
                    "model": response["model"],
                    "image": shot["shown"],
                    "size": {"width": w, "height": h},
                    "seconds": elapsed_s,
                    **({"found": found_out} if found_out else {}),
                    **({"checks": checks_out} if checks_out else {}),
                    **({"expect": expect_out} if expect_out else {}),
                    **({"action": action_out} if action_out else {}),
                    **({"annotated": annotated_out} if annotated_out else {}),
                    **({"note": annotate_note} if annotate_note else {}),
                },
                ensure_ascii=False,
            )
        except DecisionError as exc:
            if unavailable(exc):
                return json.dumps({"error": unavailable_text(exc)})
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return handle_screen
