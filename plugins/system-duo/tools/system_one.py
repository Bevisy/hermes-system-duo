"""Model-facing `system_one` batch decision tool (records, text, and images)."""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from ..client import DecisionClient, DecisionError, compact_answer, unavailable, unavailable_text
from ..config import DuoConfig
from ..questions import SENSITIVE_LABELS
from ..spans import everywhere, joined, label_counts, mask_label, not_personal, place_spans, replace_spans, trim_span
from ..trace import TraceLogger, clip
from .image_utils import annotate_png, image_size
from .rubric import parse_rubric

SOURCE_CHARS = 24000
FOUND_AT = 0.4
SAFETY_SIGNALS = {"attack", "p_harm", "r_harm", "r_refusal"}
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_MIME = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}


def _resolve_cwd() -> Path:
    try:
        from agent.runtime_cwd import resolve_agent_cwd
        return Path(resolve_agent_cwd())
    except Exception:
        return Path.cwd()


def _check_read(path: Path) -> str | None:
    try:
        from agent.file_safety import get_read_block_error
        return get_read_block_error(str(path.resolve()))
    except Exception:
        return None


def _check_write(path: Path) -> str | None:
    try:
        from agent.file_safety import get_write_denied_error
        return get_write_denied_error(str(path.resolve()))
    except Exception:
        return None


def _csv_safe(value: Any) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in _FORMULA_PREFIXES:
        if not (text[0] == "-" and text[1:].replace(".", "", 1).isdigit()):
            return "'" + text
    return text


def _load_pseudonym_key() -> bytes:
    try:
        from plugins.plugin_storage import plugin_data_dir
        key_path = plugin_data_dir("system-duo") / "pseudonyms.key"
        if key_path.is_file() and key_path.stat().st_size >= 32:
            return key_path.read_bytes()[:32]
        raw = secrets.token_bytes(32)
        key_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(key_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, raw)
        finally:
            os.close(fd)
        return raw
    except Exception:
        return secrets.token_bytes(32)


def _pseudonym(label: str, raw_id: str, key: bytes) -> str:
    digest = hmac.new(key, f"{label}:{raw_id}".encode("utf-8"), hashlib.sha256).hexdigest()[:10]
    return f"{label}-{digest}"


def _load_items(
    *,
    file_path: Path | None,
    inline_items: list[Any] | None,
    image_paths: list[Path] | None,
    text_field: str | None,
    id_field: str | None,
    max_items: int,
    max_chars: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def unique_id(candidate: str) -> str:
        cur = candidate
        n = 2
        while cur in seen_ids:
            cur = f"{candidate}_{n}"
            n += 1
        seen_ids.add(cur)
        return cur

    if image_paths:
        for img_p in image_paths:
            if err := _check_read(img_p):
                raise ValueError(err)
            raw_bytes = img_p.read_bytes()
            sz = image_size(raw_bytes)
            if not sz:
                raise ValueError(f"not a valid PNG, JPEG, or WebP image: {img_p.name}")
            url = f"data:{_MIME[sz['type']]};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
            items.append(
                {
                    "id": unique_id(img_p.name),
                    "text": "",
                    "full_text": "",
                    "cut": False,
                    "record": None,
                    "image_path": img_p,
                    "image_bytes": raw_bytes,
                    "image_size": sz,
                    "images": [url],
                }
            )

    records: list[dict[str, Any]] = []
    if file_path is not None:
        if not file_path.is_file():
            raise ValueError(f"file does not exist: {file_path}")
        if err := _check_read(file_path):
            raise ValueError(err)
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        ext = file_path.suffix.lower()
        if ext == ".jsonl":
            for idx, line in enumerate(raw.splitlines(), start=1):
                if line.strip():
                    records.append({"row": idx, "record": json.loads(line)})
        elif ext == ".json":
            data = json.loads(raw)
            if not isinstance(data, list):
                raise ValueError("JSON file must hold a top-level array of items")
            for idx, obj in enumerate(data, start=1):
                records.append({"row": idx, "record": obj})
        elif ext == ".csv":
            for idx, row in enumerate(csv.DictReader(raw.splitlines()), start=1):
                records.append({"row": idx, "record": dict(row)})
        else:
            for idx, line in enumerate(raw.splitlines(), start=1):
                if line.strip():
                    records.append({"row": idx, "record": line})
    elif isinstance(inline_items, list) and inline_items:
        for idx, val in enumerate(inline_items, start=1):
            records.append({"row": idx, "record": val})

    fields = [f.strip() for f in text_field.split(",") if f.strip()] if text_field else None
    for entry in records:
        rec = entry["record"]
        row_num = entry["row"]
        item_id: str | None = None
        if isinstance(rec, dict):
            if id_field and id_field in rec and rec[id_field] is not None:
                item_id = str(rec[id_field])
            elif not id_field and "id" in rec and rec["id"] is not None:
                item_id = str(rec["id"])
        item_id = unique_id(item_id or str(row_num))
        if isinstance(rec, dict):
            if fields:
                parts = [f"{f}: {rec.get(f, '')}" for f in fields if f in rec]
                text = "\n".join(parts) if parts else json.dumps(rec, ensure_ascii=False)
            else:
                text = json.dumps(rec, ensure_ascii=False)
        else:
            text = str(rec)
        items.append({"id": item_id, "text": text[:max_chars], "full_text": text, "cut": len(text) > max_chars, "record": rec})

    if not items:
        raise ValueError("provide 'file', 'items', or 'images'")
    if len(items) > max_items:
        raise ValueError(f"input has {len(items)} items, exceeding limit of {max_items}")
    return items


def _read_sources(source_paths: list[str], cwd: Path, context: str) -> str:
    blocks: list[str] = []
    if context:
        blocks.append(context)
    for raw_p in source_paths:
        full = (cwd / raw_p).resolve()
        if not full.is_file():
            raise ValueError(f"source file does not exist: {raw_p}")
        if err := _check_read(full):
            raise ValueError(err)
        blocks.append(f"[{raw_p}]\n{full.read_text(encoding='utf-8', errors='replace').strip()}")
    joined_text = "\n\n".join(blocks)
    if len(joined_text) > SOURCE_CHARS:
        raise ValueError(f"sources hold {len(joined_text)} chars, exceeding max {SOURCE_CHARS}")
    return joined_text


def _default_output(cwd: Path, file_path: Path | None, image_paths: list[Path] | None) -> Path:
    if file_path is not None:
        return file_path.with_suffix(".s1.jsonl")
    if image_paths:
        folders = {p.parent for p in image_paths}
        if len(folders) == 1:
            folder = next(iter(folders))
            return folder.parent / f"{folder.name}.s1.jsonl"
    return cwd / "system-one-results.jsonl"


def _write_results(out_path: Path, rows: list[dict[str, Any]], questions: dict[str, Any], include_text: bool) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        fieldnames = ["id"]
        for qid, qspec in questions.items():
            qtype = qspec.get("type")
            if qspec.get("preset") or qtype == "span":
                fieldnames.extend([qid, f"{qid}_labels"])
            elif qtype == "noul":
                fieldnames.append(f"{qid}_yes")
            elif qtype == "score":
                fieldnames.append(qid)
            elif qtype == "box":
                fieldnames.extend([qid, f"{qid}_confidence"])
            else:
                fieldnames.extend([qid, f"{qid}_confidence"])
        with out_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                flat: dict[str, Any] = {"id": _csv_safe(row["id"])}
                for qid, qspec in questions.items():
                    ans = row["answers"].get(qid)
                    if not isinstance(ans, dict) or ans.get("error"):
                        flat[qid] = "error"
                        continue
                    qtype = qspec.get("type")
                    if qspec.get("preset") or qtype == "span":
                        flat[qid] = ans.get("n", 0)
                        flat[f"{qid}_labels"] = _csv_safe("; ".join(f"{k} {v}" for k, v in (ans.get("labels") or {}).items()))
                    elif qtype == "noul":
                        flat[f"{qid}_yes"] = ans.get("yes")
                    elif qtype == "score":
                        flat[qid] = ans.get("score")
                    elif qtype == "box":
                        flat[qid] = json.dumps(ans.get("box")) if ans.get("found") else ""
                        flat[f"{qid}_confidence"] = ans.get("confidence")
                    else:
                        flat[qid] = _csv_safe(ans.get("choice"))
                        flat[f"{qid}_confidence"] = ans.get("confidence")
                writer.writerow(flat)
    else:
        with out_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                payload: dict[str, Any] = {"id": row["id"], "answers": row["answers"]}
                if include_text and row.get("text"):
                    payload["text"] = row["text"]
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def make_system_one_handler(client: DecisionClient, config: DuoConfig, trace: TraceLogger, emit=None):
    """Build the Hermes tool handler for `system_one`."""
    pseudo_key: bytes | None = None

    def handle_system_one(args: dict[str, Any], **kwargs: Any) -> str:
        nonlocal pseudo_key
        started = time.perf_counter()
        try:
            normalized_meta, notes = parse_rubric(args.get("questions"))

            cwd = _resolve_cwd()
            file_arg = args.get("file")
            file_path = (cwd / str(file_arg)).resolve() if file_arg else None
            inline_items = args.get("items")

            raw_images = args.get("images") or []
            if isinstance(raw_images, str):
                raw_images = [raw_images]
            image_paths: list[Path] = []
            missing_images: list[str] = []
            for p_str in raw_images:
                full = (cwd / str(p_str)).resolve()
                if full.is_file():
                    image_paths.append(full)
                else:
                    missing_images.append(str(p_str))
            if raw_images and not image_paths:
                return json.dumps({"error": f"image file does not exist: {missing_images[0]}"})
            if missing_images:
                notes.append(f"skipped {len(missing_images)} missing image(s)")

            source_args = args.get("sources") or []
            if isinstance(source_args, str):
                source_args = [source_args]
            source_paths = [str(p) for p in source_args if p]

            items = _load_items(
                file_path=file_path,
                inline_items=inline_items,
                image_paths=image_paths or None,
                text_field=args.get("text_field"),
                id_field=args.get("id_field"),
                max_items=config.tool_max_items,
                max_chars=config.tool_max_chars,
            )

            base_q: dict[str, dict[str, Any]] = {}
            span_q: dict[str, dict[str, Any]] = {}
            has_safety_signal = False
            has_pii = False
            box_qids: list[str] = []

            for qid, meta in normalized_meta.items():
                wire = {k: v for k, v in meta.items() if not k.startswith("_") and k != "signal"}
                if meta.get("signal") in SAFETY_SIGNALS:
                    has_safety_signal = True
                if meta.get("preset") == "pii":
                    has_pii = True
                if meta.get("type") == "box":
                    box_qids.append(qid)
                api_key = meta["_api_key"]
                if meta["_route"] == "span":
                    span_q[api_key] = wire
                else:
                    base_q[api_key] = wire

            redact_arg = args.get("redact")
            want_redact = redact_arg not in (None, False, "false", "") and not image_paths
            if want_redact and not span_q:
                span_q["pii"] = {"preset": "pii"}
                normalized_meta["pii"] = {"preset": "pii", "_route": "span", "_api_key": "pii"}
                has_pii = True

            out_arg = args.get("output")
            out_path = (cwd / str(out_arg)).resolve() if out_arg else _default_output(cwd, file_path, image_paths or None)
            input_paths = {p.resolve() for p in ([file_path] if file_path else []) + image_paths + [(cwd / s).resolve() for s in source_paths]}
            if out_path in input_paths:
                return json.dumps({"error": "output path must not overwrite an input or source file"})
            if err := _check_write(out_path):
                return json.dumps({"error": err})

            redact_path: Path | None = None
            if want_redact:
                if isinstance(redact_arg, str) and redact_arg.lower() != "true":
                    redact_path = (cwd / redact_arg).resolve()
                elif file_path is not None:
                    redact_path = file_path.with_name(f"{file_path.stem}.redacted{file_path.suffix}")
                else:
                    redact_path = cwd / "system-one-redacted.txt"
                if redact_path in input_paths or redact_path == out_path:
                    return json.dumps({"error": "redact path must differ from input files and output file"})
                if err := _check_write(redact_path):
                    return json.dumps({"error": err})

            context = str(args.get("context") or "").strip()
            sources_text = _read_sources(source_paths, cwd, context) if source_paths else None
            state_fields = args.get("state_fields")
            if isinstance(state_fields, str):
                state_fields = json.loads(state_fields)

            req_inputs: list[dict[str, Any]] = []
            for item in items:
                if item.get("images"):
                    st_val: Any = context or "An image."
                    req_inputs.append({"state": st_val, "images": item["images"]})
                elif isinstance(state_fields, dict) and state_fields:
                    rec = item["record"]
                    if not isinstance(rec, dict):
                        return json.dumps({"error": "state_fields requires structured records (.jsonl/.json/.csv)"})
                    st_obj = {str(part): str(rec.get(field, ""))[: config.tool_max_chars] for part, field in state_fields.items()}
                    if sources_text is not None:
                        st_obj["context"] = f"{st_obj.get('context', '')}\n\n{sources_text}".strip()
                    req_inputs.append({"state": st_obj})
                elif sources_text is not None:
                    req_inputs.append({"state": {"context": sources_text, "answer": item["text"]}})
                else:
                    req_inputs.append({"state": f"{context}\n\n{item['text']}" if context else item["text"]})

            model = str(args.get("model") or config.model)
            span_model = str(args.get("span_model") or config.span_model)

            base_res = client.ask_all(req_inputs, model=model, questions=base_q, timeout_s=config.timeout_s, retries=4, wait_s=30.0, batch=True) if base_q else None
            span_res = client.ask_all(req_inputs, model=span_model, questions=span_q, timeout_s=config.timeout_s, retries=4, wait_s=30.0, batch=True) if span_q else None

            rows: list[dict[str, Any]] = []
            redacted_lines: list[str] = []
            redacted_span_total = 0
            redacted_item_total = 0
            annotated_files: list[str] = []
            annotated_skipped: list[str] = []
            ann_arg = args.get("annotate")
            want_annotate = ann_arg not in (None, False, "false", "") and bool(image_paths) and bool(box_qids)

            for idx, item in enumerate(items):
                row_answers: dict[str, Any] = {}
                item_spans_for_redact: list[dict[str, Any]] = []
                item_boxes_px: list[dict[str, int]] = []

                for qid, meta in normalized_meta.items():
                    api_key = meta["_api_key"]
                    res_src = span_res if meta["_route"] == "span" else base_res
                    raw_ans = (res_src["answers"][idx] if res_src and idx < len(res_src["answers"]) else {}).get(api_key)
                    raw_sp = (res_src["spans"][idx] if res_src and idx < len(res_src["spans"]) else {}).get(api_key)

                    if meta.get("preset") or meta.get("type") == "span":
                        min_p = float(meta.get("threshold", 0.5))
                        target_text = item["text"]
                        placed = [
                            sp
                            for sp in (trim_span(s, target_text) for s in place_spans(raw_sp, target_text, min_p=min_p, overlaps=True))
                            if sp and (meta.get("preset") != "pii" or (sp["label"] in SENSITIVE_LABELS and not not_personal(sp, target_text)))
                        ]
                        row_answers[qid] = {
                            "n": len(placed),
                            "labels": label_counts(placed),
                            **({} if (meta.get("preset") == "pii" or want_redact) else {"spans": [{"label": s["label"], "text": s["text"], "p": round(s["probability"], 3)} for s in placed[:12]]}),
                        }
                        if want_redact and meta.get("preset") not in ("halu", "evidence"):
                            item_spans_for_redact.extend(placed)
                    elif meta.get("type") == "box":
                        ans_obj = compact_answer(raw_ans)
                        conf = float(ans_obj.get("confidence", 0.0)) if not ans_obj.get("error") else 0.0
                        box = ans_obj.get("box") or {}
                        found = bool(box) and conf >= FOUND_AT
                        row_answers[qid] = {**ans_obj, "found": found}
                        if found and item.get("image_size"):
                            w, h = item["image_size"]["width"], item["image_size"]["height"]
                            item_boxes_px.append(
                                {
                                    "left": round(float(box.get("left", 0)) * w),
                                    "top": round(float(box.get("top", 0)) * h),
                                    "right": round(float(box.get("right", 0)) * w),
                                    "bottom": round(float(box.get("bottom", 0)) * h),
                                }
                            )
                    else:
                        row_answers[qid] = compact_answer(raw_ans)

                display_id = item["id"]
                if (has_pii or want_redact) and config.pseudonym_ids and ("@" in display_id):
                    if pseudo_key is None:
                        pseudo_key = _load_pseudonym_key()
                    display_id = _pseudonym("EMAIL_ADDRESS", display_id, pseudo_key)

                rows.append({"id": display_id, "text": clip(item["text"], 200), "answers": row_answers})

                if want_redact:
                    if item_spans_for_redact:
                        cuts = joined(everywhere(item["full_text"], item_spans_for_redact))
                        redacted_lines.append(replace_spans(item["full_text"], cuts, mask_label))
                        redacted_span_total += len(item_spans_for_redact)
                        redacted_item_total += 1
                    else:
                        redacted_lines.append(item["full_text"])

                if want_annotate and item_boxes_px and item.get("image_path"):
                    img_p: Path = item["image_path"]
                    png_bytes, ann_err = annotate_png(item["image_bytes"], item_boxes_px)
                    if ann_err or png_bytes is None:
                        annotated_skipped.append(f"{img_p.name} ({ann_err})")
                    else:
                        if ann_arg is True or str(ann_arg).lower() == "true":
                            target = img_p.with_name(f"{img_p.stem}.annotated.png")
                        else:
                            cand = (cwd / str(ann_arg)).resolve()
                            target = (cand / f"{img_p.stem}.annotated.png") if (cand.is_dir() or len(image_paths) > 1 or str(ann_arg).endswith(("/", "\\"))) else cand.with_suffix(".png")
                        if target in input_paths:
                            target = img_p.with_name(f"{img_p.stem}.annotated.png")
                        if _check_write(target) is None:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(png_bytes)
                            annotated_files.append(str(target))

            _write_results(out_path, rows, normalized_meta, include_text=not (has_safety_signal or has_pii or want_redact))
            if want_redact and redact_path is not None:
                redact_path.parent.mkdir(parents=True, exist_ok=True)
                redact_path.write_text("\n".join(redacted_lines) + "\n", encoding="utf-8")

            summary: dict[str, Any] = {}
            for qid, meta in normalized_meta.items():
                ans_list = [r["answers"][qid] for r in rows if isinstance(r["answers"].get(qid), dict) and not r["answers"][qid].get("error")]
                if meta.get("preset") or meta.get("type") == "span":
                    totals: dict[str, int] = {}
                    for a in ans_list:
                        for lbl, cnt in (a.get("labels") or {}).items():
                            totals[lbl] = totals.get(lbl, 0) + cnt
                    summary[qid] = {"type": "span", "marked_items": sum(1 for a in ans_list if a.get("n", 0) > 0), "of": len(ans_list), "labels": totals}
                elif meta.get("type") == "noul":
                    yes_n = sum(1 for a in ans_list if float(a.get("yes", 0)) >= 0.5)
                    summary[qid] = {"type": "noul", "yes": yes_n, "no": len(ans_list) - yes_n}
                elif meta.get("type") == "score":
                    vals = [float(a["score"]) for a in ans_list if isinstance(a.get("score"), (int, float))]
                    summary[qid] = {"type": "score", "mean": round(sum(vals) / len(vals), 2) if vals else None, "count": len(vals)}
                elif meta.get("type") == "box":
                    summary[qid] = {"type": "box", "found": sum(1 for a in ans_list if a.get("found")), "of": len(ans_list)}
                else:
                    counts: dict[str, int] = {}
                    for a in ans_list:
                        ch = str(a.get("choice", "?"))
                        counts[ch] = counts.get(ch, 0) + 1
                    summary[qid] = {"type": "choice", "counts": counts}

            elapsed_s = round(time.perf_counter() - started, 2)
            rec = {"ev": "s1", "reflex": "tool", "items": len(rows), "questions": len(normalized_meta), "seconds": elapsed_s, "output": str(out_path)}
            trace.write(rec)
            if emit:
                emit(kwargs.get("session_id"), rec)

            return json.dumps(
                {
                    "ok": True,
                    "items": len(rows),
                    "questions": len(normalized_meta),
                    "seconds": elapsed_s,
                    "output": str(out_path),
                    **({"notes": notes} if notes else {}),
                    **({"redacted": {"output": str(redact_path), "items": redacted_item_total, "spans": redacted_span_total}} if redact_path else {}),
                    **({"annotated": {"files": annotated_files, "skipped": annotated_skipped}} if want_annotate else {}),
                    "summary": summary,
                    "preview": [{"id": r["id"], "answers": r["answers"]} for r in rows[:5]],
                },
                ensure_ascii=False,
            )
        except DecisionError as exc:
            if unavailable(exc):
                return json.dumps({"error": unavailable_text(exc)})
            return json.dumps({"error": str(exc)})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    return handle_system_one
