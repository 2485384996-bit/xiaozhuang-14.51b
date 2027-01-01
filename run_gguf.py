"""Run the three original, fictional probes through a local llama.cpp server."""
import argparse
import hashlib
import json
import re
from http.client import HTTPConnection
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = json.loads((HERE / "prompt.json").read_bytes())
CASES = json.loads((HERE / "examples.json").read_bytes())


def post(port, uri, data):
    con = HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        con.request("POST", uri, json.dumps(data, ensure_ascii=False).encode(),
                    {"Content-Type": "application/json"})
        reply = con.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"{uri} returned HTTP {reply.status}")
        return json.loads(reply.read())
    finally:
        con.close()


def prepare(scene, encode):
    if set(scene) != {"memory", "scene", "other", "analysis"}:
        raise ValueError("expected four scene fields")
    body = PROMPT["user"].format(**{k: s.strip() for k, s in scene.items()})
    if any(t in body for t in ("<|", "<think>", "</think>", "\0")):
        raise ValueError("reserved marker")
    tokens = encode(body)
    if not tokens or not all(type(t) is int and 0 <= t < 248044 for t in tokens):
        raise ValueError("unexpected content tokens")
    return PROMPT["prefix_ids"] + tokens + PROMPT["suffix_ids"]


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def speech(text):
    if len(re.findall(r"^(?:心理|发言)[ ：:]*$", text.strip(), re.M)) != 2:
        raise ValueError("expected exactly two headings")
    matched = re.fullmatch(r"心理[ ：:]*\n(.+?)\n发言[ ：:]*\n(.+)", text.strip(), re.S)
    if not matched or not all(x.strip() for x in matched.groups()) or "<|" in text:
        raise ValueError("missing or invalid section")
    return matched[2].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", type=int, choices=range(1, len(CASES) + 1))
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--check-only", action="store_true", help="only validate prompt tokenization")
    args = ap.parse_args()
    for i, record in enumerate(CASES, 1):
        if args.case and args.case != i:
            continue
        ids = prepare(record["scene"], lambda s: post(args.port, "/tokenize", {
            "content": s, "add_special": False, "parse_special": False})["tokens"])
        if len(ids) != record["input_tokens"] or token_hash(ids) != record["input_sha256"]:
            raise ValueError("input tokenization differs from the reference")
        print(f"Case {i} | verified {len(ids)} input tokens", flush=True)
        if args.check_only:
            continue
        r = post(args.port, "/completion", {
            "prompt": ids, "temperature": 0, "top_k": 1, "repeat_penalty": 1.0,
            "n_predict": 256, "cache_prompt": False, "stream": False,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        })
        if r.get("truncated") or r.get("stopped_limit") or r.get("stop_type") == "limit":
            raise RuntimeError("incomplete output")
        print(speech(r["content"]))


if __name__ == "__main__":
    main()
