"""BLAKE2b 기반 128비트 해시와 Kirsch-Mitzenmacher 유도 해시."""

import hashlib

MASK64 = (1 << 64) - 1


def hash128(key: bytes):
    d = hashlib.blake2b(key, digest_size=16).digest()
    h1 = int.from_bytes(d[:8], "little")
    h2 = int.from_bytes(d[8:], "little") | 1
    return h1, h2


def derive(h1: int, h2: int, i: int) -> int:
    return (h1 + i * h2 + i * i) & MASK64


def to_bytes(key) -> bytes:
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    return str(key).encode("utf-8")
