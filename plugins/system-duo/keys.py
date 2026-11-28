"""Free System Duo API key allocator via SHA-256 Proof of Work (app.vllm-sr.ai)."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import httpx

SYSTEM_DUO_SITE = "https://app.vllm-sr.ai"
CHALLENGE_PATH = "/api/keys/challenge"
CREATE_PATH = "/api/keys"
MAX_DIFFICULTY = 24
_KEY_RE = re.compile(r"^sk-vsr-[0-9A-Za-z]{20,}$")


class KeyError_(Exception):
    def __init__(self, message: str, *, status: int = 0, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


def leading_zero_bits(digest: bytes) -> int:
    bits = 0
    for b in digest:
        if b == 0:
            bits += 8
            continue
        return bits + (8 - b.bit_length())
    return bits


def solve_pow(challenge: str, difficulty: int) -> str:
    """Find decimal nonce such that SHA-256(f'{challenge}:{nonce}') has >= difficulty leading zero bits."""
    prefix = f"{challenge}:".encode("utf-8")
    nonce = 0
    while True:
        digest = hashlib.sha256(prefix + str(nonce).encode("ascii")).digest()
        if leading_zero_bits(digest) >= difficulty:
            return str(nonce)
        nonce += 1


def request_free_key(
    *,
    site: str = SYSTEM_DUO_SITE,
    label: str = "hermes-system-duo",
    timeout_s: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Request a free research/evaluation System Duo API key via PoW."""
    base = site.rstrip("/")
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "hermes-system-duo"}
    with httpx.Client(base_url=base, headers=headers, timeout=timeout_s, transport=transport) as http:
        for attempt in range(2):
            c_resp = http.post(CHALLENGE_PATH, json={})
            if c_resp.status_code >= 400:
                raise KeyError_(f"HTTP {c_resp.status_code} fetching challenge from {base}", status=c_resp.status_code)
            c_data: dict[str, Any] = c_resp.json()
            challenge = c_data.get("challenge")
            difficulty = c_data.get("difficulty")
            if not isinstance(challenge, str) or not isinstance(difficulty, int):
                raise KeyError_(f"unexpected challenge response from {base}")
            if difficulty > MAX_DIFFICULTY:
                raise KeyError_(f"{base} requested difficulty {difficulty} > max {MAX_DIFFICULTY}", code="difficulty_too_high")

            nonce = solve_pow(challenge, difficulty)
            k_resp = http.post(
                CREATE_PATH,
                json={"challenge": challenge, "nonce": nonce, "label": label, "accept_terms": True},
            )
            if k_resp.status_code >= 400:
                code = None
                msg = f"HTTP {k_resp.status_code} creating key"
                try:
                    err = k_resp.json().get("error") or {}
                    if isinstance(err, dict):
                        code = err.get("code")
                        msg = err.get("message") or msg
                except Exception:
                    pass
                if attempt == 0 and code == "challenge_expired":
                    continue
                raise KeyError_(msg, status=k_resp.status_code, code=code)

            api_key = k_resp.json().get("api_key")
            if not isinstance(api_key, str) or not _KEY_RE.match(api_key):
                raise KeyError_(f"no valid api_key returned from {base}")
            return api_key
    raise KeyError_(f"failed to allocate key from {base}")
