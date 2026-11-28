"""Decision API HTTP client with Keep-Alive pooling, slot reservation, and retries."""

from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import httpx

ITEMS_PER_REQUEST = 9
QUESTIONS_PER_REQUEST = 64
REQUEST_TOKENS = 112000

MODELS_FOR_S = 600.0
MODELS_RETRY_S = 15.0


class DecisionError(Exception):
    def __init__(self, message: str, status: int = 0, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


def state_cost(state: Any) -> int:
    raw = state if isinstance(state, str) else json.dumps(state if state is not None else "", ensure_ascii=False)
    return len(raw.encode("utf-8")) + 160


def request_slices(states: list[Any], questions: int | list[int]) -> list[tuple[int, int]]:
    """Slice states into consecutive (start, count) batches respecting API limits."""
    def asks(idx: int) -> int:
        if isinstance(questions, list):
            return max(1, int(questions[idx]) if idx < len(questions) else 1)
        return max(1, int(questions))

    slices: list[tuple[int, int]] = []
    start = 0
    total = len(states)
    while start < total:
        count = 0
        cost = 0
        asked = 0
        while start + count < total and count < ITEMS_PER_REQUEST:
            q_count = asks(start + count)
            nxt = state_cost(states[start + count]) * q_count
            if count > 0 and (cost + nxt > REQUEST_TOKENS or asked + q_count > QUESTIONS_PER_REQUEST):
                break
            cost += nxt
            asked += q_count
            count += 1
        slices.append((start, count))
        start += count
    return slices


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    try:
        from agent.retry_utils import parse_retry_after_seconds
        return parse_retry_after_seconds(headers)
    except Exception:
        val = headers.get("retry-after") or headers.get("Retry-After")
        if val is None:
            return None
        try:
            return max(0.0, float(val))
        except ValueError:
            return None


def yes(answer: Any) -> float | None:
    if isinstance(answer, dict) and isinstance(answer.get("noul"), (int, float)):
        return float(answer["noul"])
    return None


def unanswered(answer: Any) -> str | None:
    if isinstance(answer, dict) and answer.get("error") is None:
        if (
            isinstance(answer.get("noul"), (int, float))
            or isinstance(answer.get("score"), (int, float))
            or isinstance(answer.get("choice"), str)
            or isinstance(answer.get("box"), dict)
        ):
            return None
    err = answer.get("error") if isinstance(answer, dict) else None
    if isinstance(err, dict):
        err = err.get("code") or err.get("message")
    reason = answer.get("reason") if isinstance(answer, dict) else None
    parts = [p.strip() for p in (err, reason) if isinstance(p, str) and p.strip()]
    said = ": ".join(parts)
    return " ".join(said.split())[:200] if said else "no answer"


def span_unanswered(answers: Any, spans: Any, qid: str) -> str | None:
    ans = answers.get(qid) if isinstance(answers, dict) else None
    sp = spans.get(qid) if isinstance(spans, dict) else None
    if (not isinstance(ans, dict) or ans.get("error") is None) and (ans is not None or isinstance(sp, list)):
        return None
    return unanswered(ans)


def unavailable(error: BaseException) -> bool:
    return isinstance(error, DecisionError) and (
        error.status == 0 or error.status in (401, 403, 429) or error.status >= 500
    )


def unavailable_text(error: DecisionError) -> str:
    if error.status == 429 and error.code == "quota_exceeded":
        why = "the key's daily quota is spent until 00:00 UTC"
    elif error.status == 429:
        why = "it is busy"
    elif error.status == 401:
        why = "it has no valid key"
    elif error.status == 403:
        why = "the key may not use this model"
    else:
        why = "it could not be reached"
    return f"System One is unavailable: {why} ({error}). Go on without it: do this step another way, or tell the user."


def compact_answer(answer: Any) -> dict[str, Any]:
    if not isinstance(answer, dict) or answer.get("error") is not None:
        return {
            "error": (answer.get("error") if isinstance(answer, dict) else None) or "missing",
            "reason": answer.get("reason") if isinstance(answer, dict) else None,
        }
    kind = answer.get("type")
    if kind == "choice":
        probs = answer.get("probabilities") or {}
        return {
            "choice": answer.get("choice"),
            "confidence": round(float(answer.get("confidence", 0.0)), 3),
            "p": {k: round(float(v), 3) for k, v in probs.items()},
        }
    if kind == "noul":
        return {"yes": round(float(answer.get("noul", 0.0)), 3)}
    if kind == "score":
        probs = answer.get("probabilities") or {}
        legend = answer.get("legend") or {}
        return {
            "score": round(float(answer.get("score", 0.0)), 3),
            "confidence": round(float(answer.get("confidence", 0.0)), 3),
            "p": {str(legend.get(k, k)): round(float(v), 3) for k, v in probs.items()},
        }
    if kind == "box":
        box = answer.get("box") or {}
        return {
            "box": {k: round(float(v), 4) for k, v in box.items()},
            "confidence": round(float(answer.get("confidence", 0.0)), 3),
        }
    return dict(answer)


class DecisionClient:
    """Thread-safe HTTP client for vLLM Semantic Router's System One Decision API."""

    def __init__(
        self,
        *,
        base_url: str,
        resolve_key: Callable[[], str | None],
        max_concurrency: int = 12,
        timeout_s: float = 30.0,
        retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._resolve_key = resolve_key
        self._max_concurrency = max(1, int(max_concurrency))
        self._timeout_s = float(timeout_s)
        self._retries = max(0, int(retries))

        # Reserve at least 1 slot for real-time reflexes so batch calls never starve Guard/Shield.
        self._all_slots = threading.BoundedSemaphore(self._max_concurrency)
        self._batch_slots = threading.BoundedSemaphore(max(1, self._max_concurrency - 1))

        limits = httpx.Limits(
            max_connections=self._max_concurrency + 2,
            max_keepalive_connections=self._max_concurrency,
            keepalive_expiry=30.0,
        )
        self._http = httpx.Client(
            base_url=self.base_url,
            limits=limits,
            timeout=self._timeout_s,
            transport=transport,
        )

        self._models_lock = threading.Lock()
        self._span_models: set[str] | None = None
        self._models_until: float = 0.0
        self._models_failed: str | None = None

    def close(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass

    def has_key(self) -> bool:
        return bool(self._resolve_key())

    def _post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        timeout_s: float | None = None,
        retries: int | None = None,
        wait_s: float = 10.0,
    ) -> tuple[dict[str, Any], str | None]:
        key = self._resolve_key()
        if not key:
            raise DecisionError(
                "no System One key: set DECISION_API_KEY or VLLM_SR_API_KEY (free key at https://app.vllm-sr.ai)",
                status=401,
                code="missing_api_key",
            )
        deadline = timeout_s if timeout_s is not None else self._timeout_s
        max_retries = retries if retries is not None else self._retries
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        attempt = 0
        while True:
            try:
                resp = self._http.post(path, json=body, headers=headers, timeout=deadline)
            except httpx.HTTPError as exc:
                if attempt < max_retries:
                    time.sleep(0.3 * (2 ** attempt))
                    attempt += 1
                    continue
                raise DecisionError(f"Decision API unreachable: {exc}", status=0, code="network") from exc

            if 200 <= resp.status_code < 300:
                return resp.json(), resp.headers.get("x-request-id")

            code: str | None = None
            said: str | None = None
            try:
                err_obj = resp.json().get("error") or {}
                if isinstance(err_obj, dict):
                    code = err_obj.get("code")
                    msg = err_obj.get("message")
                    if isinstance(msg, str):
                        said = " ".join(msg.split())[:240]
            except Exception:
                pass

            retryable = (resp.status_code == 429 and code != "quota_exceeded") or resp.status_code in (502, 503)
            if retryable and attempt < max_retries:
                after = _parse_retry_after(resp.headers)
                wait = min(after, wait_s) if (after is not None and after > 0) else 0.4 * (2 ** attempt)
                time.sleep(wait + random.random() * 0.2)
                attempt += 1
                continue

            why = f": {said}" if (said and 400 <= resp.status_code < 500 and resp.status_code not in (401, 429)) else ""
            code_part = f" {code}" if code else ""
            raise DecisionError(f"Decision API {resp.status_code}{code_part}{why}", status=resp.status_code, code=code)

    def ask(
        self,
        *,
        model: str,
        questions: dict[str, Any] | None,
        inputs: list[dict[str, Any]],
        timeout_s: float | None = None,
        retries: int | None = None,
        wait_s: float = 10.0,
        batch: bool = False,
    ) -> dict[str, Any]:
        if not inputs or len(inputs) > ITEMS_PER_REQUEST:
            raise ValueError(f"one request answers 1 to {ITEMS_PER_REQUEST} inputs, got {len(inputs)}")

        def make_entry(item: dict[str, Any]) -> dict[str, Any]:
            entry: dict[str, Any] = {
                "state": item["state"],
                "questions": item.get("questions") if item.get("questions") is not None else questions,
            }
            if item.get("images"):
                entry["images"] = item["images"]
            return entry

        if len(inputs) == 1:
            body: dict[str, Any] = {"model": model, **make_entry(inputs[0])}
        else:
            body = {
                "model": model,
                "states": {str(i + 1): make_entry(item) for i, item in enumerate(inputs)},
            }

        acquire_timeout = None if batch else (timeout_s if timeout_s is not None else self._timeout_s)
        if batch:
            self._batch_slots.acquire()
        try:
            got = self._all_slots.acquire(timeout=acquire_timeout) if acquire_timeout is not None else self._all_slots.acquire()
            if not got:
                raise DecisionError(f"Decision API busy: no request slot came free within {acquire_timeout:.1f}s", status=0, code="busy")
            try:
                started = time.perf_counter()
                data, req_id = self._post("/v1/decisions", body, timeout_s=timeout_s, retries=retries, wait_s=wait_s)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if len(inputs) == 1:
                    answers = [data.get("answers") or {}]
                    spans = [data.get("spans") or {}]
                    thresholds = [data.get("thresholds") or {}]
                else:
                    states_map = data.get("states") or {}
                    answers = [(states_map.get(str(i + 1)) or {}).get("answers") or {} for i in range(len(inputs))]
                    spans = [(states_map.get(str(i + 1)) or {}).get("spans") or {} for i in range(len(inputs))]
                    thresholds = [(states_map.get(str(i + 1)) or {}).get("thresholds") or {} for i in range(len(inputs))]
                return {
                    "answers": answers,
                    "spans": spans,
                    "thresholds": thresholds,
                    "ms": elapsed_ms,
                    "model": data.get("model") or model,
                    "input_tokens": (data.get("usage") or {}).get("input_tokens", 0),
                    "request_id": req_id,
                }
            finally:
                self._all_slots.release()
        finally:
            if batch:
                self._batch_slots.release()

    def ask_all(
        self,
        inputs: list[dict[str, Any]],
        *,
        model: str,
        questions: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        retries: int | None = None,
        wait_s: float = 10.0,
        batch: bool = False,
    ) -> dict[str, Any]:
        if not inputs:
            return {"answers": [], "spans": [], "thresholds": [], "ms": 0.0, "model": model, "input_tokens": 0, "request_id": None}
        slices = request_slices(
            [item["state"] for item in inputs],
            [len(item.get("questions") or questions or {}) for item in inputs],
        )
        started = time.perf_counter()
        if len(slices) == 1:
            res = self.ask(
                model=model,
                questions=questions,
                inputs=inputs,
                timeout_s=timeout_s,
                retries=retries,
                wait_s=wait_s,
                batch=batch,
            )
            return res

        results: list[dict[str, Any] | None] = [None] * len(slices)
        workers = min(len(slices), self._max_concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    self.ask,
                    model=model,
                    questions=questions,
                    inputs=inputs[s : s + c],
                    timeout_s=timeout_s,
                    retries=retries,
                    wait_s=wait_s,
                    batch=batch,
                ): idx
                for idx, (s, c) in enumerate(slices)
            }
            for fut in as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()

        done_results = [r for r in results if r is not None]
        return {
            "answers": [a for r in done_results for a in r["answers"]],
            "spans": [s for r in done_results for s in r["spans"]],
            "thresholds": [t for r in done_results for t in r["thresholds"]],
            "ms": (time.perf_counter() - started) * 1000.0,
            "model": done_results[0]["model"] if done_results else model,
            "input_tokens": sum(r["input_tokens"] for r in done_results),
            "request_id": done_results[0]["request_id"] if done_results else None,
        }

    def models(self, timeout_s: float | None = None) -> list[dict[str, Any]]:
        resp = self._http.get("/v1/systemone/models", headers={"Accept": "application/json"}, timeout=timeout_s or self._timeout_s)
        if resp.status_code != 200:
            raise DecisionError(f"Decision API {resp.status_code} listing models", status=resp.status_code)
        data = resp.json().get("data")
        return data if isinstance(data, list) else []

    def supports_spans(self, model: str, *, mode: str = "auto", span_model: str = "") -> bool:
        if mode == "off":
            return False
        if mode == "on" and model == span_model:
            return True
        now = time.monotonic()
        with self._models_lock:
            if self._span_models is not None and now < self._models_until:
                return model in self._span_models
        try:
            cards = self.models(timeout_s=min(self._timeout_s, 6.0))
            found = {
                str(c["id"])
                for c in cards
                if isinstance(c, dict) and isinstance(c.get("question_types"), list) and "span" in c["question_types"]
            }
            with self._models_lock:
                self._span_models = found
                self._models_until = time.monotonic() + MODELS_FOR_S
                self._models_failed = None
            return model in found
        except Exception as exc:
            with self._models_lock:
                self._span_models = set()
                self._models_until = time.monotonic() + MODELS_RETRY_S
                self._models_failed = str(exc)
            return False
