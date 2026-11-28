"""Pure-Python PNG/JPEG/WebP dimension reader and PNG box/click-point annotator (zero external deps)."""

from __future__ import annotations

import struct
import zlib
from typing import Any

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def image_size(data: bytes) -> dict[str, Any] | None:
    """Return {'type': 'png'|'jpeg'|'webp', 'width': int, 'height': int} or None."""
    if len(data) < 24:
        return None
    # PNG
    if data[:8] == _PNG_SIG and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return {"type": "png", "width": w, "height": h} if w > 0 and h > 0 else None
    # WebP (VP8 / VP8L / VP8X)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8X":
            w = 1 + int.from_bytes(data[24:27], "little")
            h = 1 + int.from_bytes(data[27:30], "little")
            return {"type": "webp", "width": w, "height": h}
        if chunk == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", data[26:30])
            return {"type": "webp", "width": w & 0x3FFF, "height": h & 0x3FFF}
        if chunk == b"VP8L" and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            return {"type": "webp", "width": (bits & 0x3FFF) + 1, "height": ((bits >> 14) & 0x3FFF) + 1}
    # JPEG
    if data[:2] == b"\xff\xd8":
        i = 2
        n = len(data)
        while i + 9 < n:
            if data[i] != 0xFF:
                break
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if seg_len >= 7:
                    h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                    return {"type": "jpeg", "width": w, "height": h} if w > 0 and h > 0 else None
            i += seg_len
    return None


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def annotate_png(
    data: bytes,
    boxes: list[dict[str, int]],
    points: list[tuple[int, int]] | None = None,
) -> tuple[bytes | None, str | None]:
    """Draw red boxes and optional blue click crosshairs onto an 8-bit non-interlaced RGB/RGBA PNG.

    Returns (annotated_bytes, None) on success or (None, reason) when unsupported.
    """
    if len(data) < 33 or data[:8] != _PNG_SIG or data[12:16] != b"IHDR":
        return None, "not a PNG image"
    w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", data[16:29])
    if bit_depth != 8:
        return None, f"unsupported PNG bit depth ({bit_depth})"
    if interlace != 0:
        return None, "interlaced PNG not supported"
    if color_type not in (2, 6):
        return None, f"unsupported PNG color type ({color_type})"
    bpp = 3 if color_type == 2 else 4

    idat_parts: list[bytes] = []
    trns_payload: bytes | None = None
    pos = 8
    n = len(data)
    while pos + 12 <= n:
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IDAT":
            idat_parts.append(payload)
        elif tag == b"tRNS":
            trns_payload = payload
        elif tag == b"IEND":
            break

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except Exception as exc:
        return None, f"corrupt PNG stream: {exc}"

    stride = w * bpp
    if len(raw) < h * (stride + 1):
        return None, "truncated PNG pixel data"

    pixels = bytearray(h * stride)
    for y in range(h):
        ftype = raw[y * (stride + 1)]
        row_in = raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)]
        row_off = y * stride
        prev_off = (y - 1) * stride
        for x in range(stride):
            val = row_in[x]
            a = pixels[row_off + x - bpp] if x >= bpp else 0
            b = pixels[prev_off + x] if y > 0 else 0
            c = pixels[prev_off + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 1:
                val = (val + a) & 0xFF
            elif ftype == 2:
                val = (val + b) & 0xFF
            elif ftype == 3:
                val = (val + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                val = (val + _paeth(a, b, c)) & 0xFF
            pixels[row_off + x] = val

    def set_px(px: int, py: int, r: int, g: int, b_: int) -> None:
        if 0 <= px < w and 0 <= py < h:
            idx = py * stride + px * bpp
            pixels[idx] = r
            pixels[idx + 1] = g
            pixels[idx + 2] = b_
            if bpp == 4:
                pixels[idx + 3] = 255

    # Red boxes (2px stroke)
    for box in boxes:
        l = max(0, min(w - 1, int(box["left"])))
        t = max(0, min(h - 1, int(box["top"])))
        r = max(0, min(w - 1, int(box["right"])))
        b_ = max(0, min(h - 1, int(box["bottom"])))
        for thick in range(2):
            for x in range(l, r + 1):
                set_px(x, t + thick, 220, 38, 38)
                set_px(x, b_ - thick, 220, 38, 38)
            for y in range(t, b_ + 1):
                set_px(l + thick, y, 220, 38, 38)
                set_px(r - thick, y, 220, 38, 38)

    # Blue click crosshairs
    for cx, cy in points or ():
        for d in range(-6, 7):
            set_px(cx + d, cy, 48, 162, 255)
            set_px(cx + d, cy + 1, 48, 162, 255)
            set_px(cx, cy + d, 48, 162, 255)
            set_px(cx + 1, cy + d, 48, 162, 255)

    # Re-encode with filter type 0
    out_raw = bytearray(h * (stride + 1))
    for y in range(h):
        out_raw[y * (stride + 1)] = 0
        out_raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = pixels[y * stride : (y + 1) * stride]

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    chunks = [_PNG_SIG, _chunk(b"IHDR", ihdr)]
    if trns_payload is not None:
        chunks.append(_chunk(b"tRNS", trns_payload))
    chunks.append(_chunk(b"IDAT", zlib.compress(bytes(out_raw), level=6)))
    chunks.append(_chunk(b"IEND", b""))
    return b"".join(chunks), None
