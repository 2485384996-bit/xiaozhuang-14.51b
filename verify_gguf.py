"""Verify the released Mix291 GGUF in one sequential read. Python 3.10+, no dependencies."""
import argparse
import csv
import hashlib
import math
import struct
from collections import Counter
from pathlib import Path

DIGEST = "89f3b3cefa77588c28535ed75bf62a48cfbaff9cc549689aecd102606f1d59c3"
SIZE = 7_297_755_424
PARAMETERS = 14_514_844_288
TYPES = {0: ("F32", 1, 4), 8: ("Q8_0", 32, 34), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 14: ("Q6_K", 256, 210)}
COUNTS = {"F32": 301, "Q8_0": 60, "Q3_K": 101, "Q4_K": 20, "Q6_K": 251}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def inspect_header(f):
    """Parse this release's GGUF v3 layout. Deliberately reject other models."""
    scalar = "BbHhIif?xxQqd"

    def number(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def string():
        n = number("Q")
        require(n <= 1 << 20, "oversized string")
        return f.read(n)

    require(f.read(4) == b"GGUF" and number("I") == 3, "expected GGUF v3")
    nt, nk = number("Q"), number("Q")
    require((nt, nk) == (733, 41), "unexpected table size")
    meta = {}
    for _ in range(nk):
        key, typ = string().decode(), number("I")
        if typ == 8:
            meta[key] = string().decode()
        elif typ == 9:
            element, count = number("I"), number("Q")
            require(count <= 248_320, "bad array")
            if element == 8:
                for _ in range(count):
                    string()
            else:
                require(element == 5, "unexpected non-text array type")
                f.seek(4 * count, 1)
            meta[key] = count
        else:
            meta[key] = number(scalar[typ])
    for key, expected in {
        "general.architecture": "qwen35moe", "qwen35moe.block_count": 40,
        "qwen35moe.expert_count": 96, "qwen35moe.expert_used_count": 8,
        "qwen35moe.embedding_length": 2048, "tokenizer.ggml.tokens": 248320,
    }.items():
        require(meta.get(key) == expected, key)
    table = {}
    for _ in range(nt):
        name, nd = string().decode(), number("I")
        require(1 <= nd <= 4 and name not in table, name)
        dims = [number("Q") for _ in range(nd)]
        dtype, block, width = TYPES[number("I")]
        offset = number("Q")
        n = math.prod(dims)
        require(n > 0 and dims[0] % block == 0, name)
        table[name] = (offset, dtype, n, n // block * width)
    start = (f.tell() + 31) // 32 * 32
    require(start == 11_001_632, "unexpected data offset")
    require(Counter(v[1] for v in table.values()) == COUNTS, "dtype histogram")
    require(sum(v[2] for v in table.values()) == PARAMETERS, "parameter count")
    for i in range(40):
        key = f"blk.{i}.ffn_down_exps.weight"
        require(table[key][1] == ("Q3_K" if i < 20 else "Q4_K"), key)
    return start, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    require(args.model.stat().st_size == SIZE, "wrong file length")
    with Path(__file__).with_name("tensors.csv").open(encoding="utf8", newline="") as fp:
        spec = list(csv.DictReader(fp))
    require(len(spec) == 733, "manifest length")
    with args.model.open("rb") as f:
        start, tensors = inspect_header(f)
        f.seek(0)
        full = hashlib.sha256(f.read(start))
        counts = Counter()
        for row, (name, (offset, dtype, n, length)) in zip(
                spec, sorted(tensors.items(), key=lambda t: t[1][0]), strict=True):
            require(f.tell() == start + offset and
                    [name, dtype, str(n), str(start + offset), str(length)] ==
                    [row[k] for k in ("name", "dtype", "parameters", "offset", "bytes")], name)
            digest = hashlib.sha256()
            left = length
            while left:
                block = f.read(min(left, 4 << 20))
                require(block, "truncated file")
                digest.update(block)
                full.update(block)
                left -= len(block)
            require(digest.hexdigest() == row["sha256"], "tensor mismatch: " + name)
            counts[dtype] += n
        require(f.tell() == SIZE and full.hexdigest() == DIGEST, "whole-file SHA-256 mismatch")
    for dtype in sorted(counts):
        print(f"{dtype:5} {COUNTS[dtype]:3} tensors  {counts[dtype]:15,} parameters")
    print(f"{PARAMETERS:,} parameters, {SIZE * 8 / PARAMETERS:.4f} bits/parameter including header")
    print("Verified SHA-256", DIGEST)


if __name__ == "__main__":
    main()
